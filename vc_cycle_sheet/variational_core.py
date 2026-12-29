"""Core 2D Variational Bidirectional Cycle-Consistent Sheet Unwrapping & VC3D `.tifxyz` Refinement.

Provides two production pure-geometry engines:
  1. `trace_large_sheet_from_seed` (Mode 1 — `6-15 cm^2` Large-Area Single-Sheet Unwrapping):
     Parameterizes a curved scroll corridor in Umbilicus-Centered Polar-Cylindrical `(Z, R, S)` coordinates,
     evaluates `scrollprize/surface_m7_nnunet` ONLY on the sparse `256^3` blocks intersecting the thin
     cylindrical band (`~15-20x` faster than dense bounding-box inference), and solves our coupled 5-term
     2D Variational + Bidirectional Cycle-Consistent (`A -> B -> A`) optimization with active tear/void
     abstention (`mask.tif`). Also computes head-to-head `Intensity Baseline` and `1D Greedy Snap` on the
     exact same corridor for quantitative verification.

  2. `snap_and_audit_tifxyz` (Mode 2 — `VC3D` `.tifxyz` Sub-Voxel Label Snapping & Sheet-Switch Detection):
     Loads any existing `.tifxyz` quadmesh, samples CT + `surface_m7_nnunet` along per-vertex normal rays,
     solves 2D smooth coupled sub-voxel normal-offset refinement (`Open Problem #3: Label snapping`), and
     integrates the exact Weingarten curvature-coupled differential form
     `-(n_CT(q) . (d_i p + delta * d_i n_mesh)) / (n_CT(q) . n_mesh)` with grazing-angle regularization
     to separate genuine scroll curvature from inter-wrap sheet-switch seams (`Open Problem #4`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import binary_closing, distance_transform_edt, gaussian_filter, label as cc_label, map_coordinates
import torch
import torch.nn.functional as F

from .tifxyz_io import TifxyzSurface, compute_quadmesh_area_vx2
from .zarr_stream import (
    OpenScrollZarrStreamer,
    SurfaceM7PurePredictor,
    UmbilicusCurve,
    estimate_umbilicus_from_ct,
)


# ---------------------------------------------------------------------------
# Pure-geometry 3D Structure Tensor + `surface_m7` Normal Field
# ---------------------------------------------------------------------------

def _gauss1d(sigma: float, device: torch.device) -> torch.Tensor:
    rad = max(1, int(math.ceil(3.0 * float(sigma))))
    x = torch.arange(-rad, rad + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / max(float(sigma), 1e-3)) ** 2)
    return k / k.sum()


def _blur3d(v: torch.Tensor, sigma: float) -> torch.Tensor:
    k = _gauss1d(sigma, v.device)
    r = len(k) // 2
    for ax in (2, 3, 4):
        sh = [1, 1, 1, 1, 1]
        sh[ax] = len(k)
        pad = [0] * 6
        pad[2 * (4 - ax)] = r
        pad[2 * (4 - ax) + 1] = r
        v = F.conv3d(F.pad(v, pad, mode="replicate"), k.view(sh))
    return v


def _structure_tensor_3d(
    x: torch.Tensor,
    sig_grad: float = 1.0,
    sig_int: float = 4.0,
    ref: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    ref_t = x if ref is None else ref
    v = F.avg_pool3d(_blur3d(x[None, None], sig_grad), 2)
    inside = (F.avg_pool3d((ref_t[None, None] > 0).float(), 2) > 0.99).float()
    inside = -F.max_pool3d(-inside, 5, 1, 2)
    grads = []
    for ax in (2, 3, 4):
        pad = [0] * 6
        pad[2 * (4 - ax)] = 1
        pad[2 * (4 - ax) + 1] = 1
        p = F.pad(v, pad, mode="replicate")
        n = p.shape[ax]
        grads.append((p.narrow(ax, 2, n - 2) - p.narrow(ax, 0, n - 2)) * inside)
    j_terms = [F.avg_pool3d(grads[a] * grads[b], 2) for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    j_blur = [_blur3d(j, sig_int / 4.0)[0, 0] for j in j_terms]
    return torch.stack(
        [
            torch.stack([j_blur[0], j_blur[3], j_blur[4]], dim=-1),
            torch.stack([j_blur[3], j_blur[1], j_blur[5]], dim=-1),
            torch.stack([j_blur[4], j_blur[5], j_blur[2]], dim=-1),
        ],
        dim=-2,
    )


@torch.no_grad()
def compute_pure_geom_normals_and_conf(
    ct_t: torch.Tensor,
    m7_t: Optional[torch.Tensor],
    mix: float = 0.72,
    sig_grad: float = 1.0,
    sig_int: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute `(3, d, h, w)` dominant sheet normal `(n_0, n_1, n_2)` and planarity confidence."""
    if m7_t is not None:
        a_mat = _structure_tensor_3d(ct_t, sig_grad, sig_int)
        b_mat = _structure_tensor_3d(m7_t * 255.0, sig_grad, sig_int, ref=ct_t)
        scale_fn = lambda t: t / t.diagonal(dim1=-2, dim2=-1).sum(-1).flatten()[::7].float().quantile(0.75).clamp_min(1e-6)
        m_mat = (1.0 - mix) * scale_fn(a_mat) + mix * scale_fn(b_mat)
    else:
        m_mat = _structure_tensor_3d(ct_t, sig_grad, sig_int)

    tr = m_mat.diagonal(dim1=-2, dim2=-1).sum(-1)
    m_mat = m_mat / (tr[..., None, None] + 1e-6)
    # Run `3x3` batch eigendecomposition on CPU to avoid cuSOLVER's multi-GB workspace allocation
    ev_c, vec_c = torch.linalg.eigh(m_mat.float().cpu())
    n = vec_c[..., 2].to(ct_t.device)
    ev = ev_c.to(ct_t.device)
    has_pos = (tr > 0).any()
    med_gate = (tr > 0.02 * tr[tr > 0].median()) if has_pos else (tr > 0)
    conf = (ev[..., 2] - ev[..., 1]) * med_gate.float()
    return n.permute(3, 0, 1, 2), conf


def estimate_inter_wrap_spacing_vox(ridge_prob: np.ndarray, default_vox: float = 8.5, sample_step: float = 1.0) -> float:
    """Estimate center-to-center papyrus wrap spacing `d_wrap` (in working voxels) along axis 1."""
    D, H, W = ridge_prob.shape
    min_lag = max(4, int(round(4.5 / sample_step)))
    max_lag = min(H // 2, int(round(22.0 / sample_step)))
    if H < max_lag + 4 or max_lag <= min_lag + 1:
        return default_vox
    zs = np.linspace(D * 0.12, D * 0.88, 10, dtype=np.int32)
    xs = np.linspace(W * 0.12, W * 0.88, 10, dtype=np.int32)
    ac_acc = np.zeros(max_lag + 1, dtype=np.float64)
    cnt = 0
    for zi in zs:
        for xi in xs:
            prof = ridge_prob[zi, :, xi].astype(np.float64)
            if prof.max() < 0.22:
                continue
            p0 = prof - prof.mean()
            denom = float(np.dot(p0, p0))
            if denom < 1e-4:
                continue
            for lag in range(min_lag, max_lag + 1):
                ac_acc[lag] += float(np.dot(p0[:-lag], p0[lag:])) / denom
            cnt += 1
    if cnt < 4:
        return default_vox
    ac_acc /= float(cnt)
    best_lag = None
    best_val = -1e9
    for lag in range(min_lag + 1, max_lag):
        if ac_acc[lag] >= ac_acc[lag - 1] and ac_acc[lag] >= ac_acc[lag + 1] and ac_acc[lag] > best_val:
            best_val = float(ac_acc[lag])
            best_lag = float(lag) * float(sample_step)
    if best_lag is None:
        return default_vox
    return float(np.clip(best_lag, 5.5, 18.0))


# ---------------------------------------------------------------------------
# Band-Sparse 3D Block Cache (`CT` + `surface_m7_nnunet` + 3D Normals)
# ---------------------------------------------------------------------------

class BandSparseM7Field:
    """Evaluates `OpenScrollZarrStreamer` + `SurfaceM7PurePredictor` ONLY on sparse `block_size^3`
    Cartesian tiles (`overlap=48`) that contain query coordinates, then samples trilinearly.
    """

    def __init__(
        self,
        streamer: OpenScrollZarrStreamer,
        m7_predictor: SurfaceM7PurePredictor,
        block_size: int = 256,
        stride: int = 208,
    ) -> None:
        self.streamer = streamer
        self.m7 = m7_predictor
        if getattr(m7_predictor, "dev", torch.device("cpu")).type == "cpu" and int(block_size) > 128:
            self.bs = 128
            self.stride = 104
        else:
            self.bs = int(block_size)
            self.stride = int(stride)
        self.num_blocks_evaluated = 0
        self.num_zarr_chunks_fetched = 0
        self.block_cache: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}

    def sample_points_ct_and_m7(
        self,
        qz: np.ndarray,
        qy: np.ndarray,
        qx: np.ndarray,
        compute_normals: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Sample `(CT, m7_prob[, 3D unit normal (nz, ny, nx)])` at arbitrary float32 `(qz, qy, qx)` arrays."""
        orig_shape = qz.shape
        zf = qz.reshape(-1).astype(np.float32)
        yf = qy.reshape(-1).astype(np.float32)
        xf = qx.reshape(-1).astype(np.float32)
        Z, Y, X = self.streamer.shape

        in_vol = (
            np.isfinite(zf)
            & np.isfinite(yf)
            & np.isfinite(xf)
            & (zf >= 0.0)
            & (zf <= float(Z - 1))
            & (yf >= 0.0)
            & (yf <= float(Y - 1))
            & (xf >= 0.0)
            & (xf <= float(X - 1))
        )
        valid_idx = np.nonzero(in_vol)[0]
        ct_out = np.zeros(zf.shape, dtype=np.float32)
        rp_out = np.zeros(zf.shape, dtype=np.float32)
        n3_out = np.zeros((3, zf.size), dtype=np.float32) if compute_normals else None
        if len(valid_idx) == 0:
            return (
                ct_out.reshape(orig_shape),
                rp_out.reshape(orig_shape),
                n3_out.reshape((3,) + orig_shape) if n3_out is not None else None,
            )

        # Assign each query point to its nearest-interior `stride`-spaced `bs^3` tile so every point
        # stays >= 24 voxels away from tile borders (`zero seam artifacts!`)
        margin = (self.bs - self.stride) // 2  # 24 voxels
        bz_max = max(0, Z - self.bs)
        by_max = max(0, Y - self.bs)
        bx_max = max(0, X - self.bs)

        oz_arr = np.clip(((zf[valid_idx] - margin) // self.stride).astype(np.int64) * self.stride, 0, bz_max)
        oy_arr = np.clip(((yf[valid_idx] - margin) // self.stride).astype(np.int64) * self.stride, 0, by_max)
        ox_arr = np.clip(((xf[valid_idx] - margin) // self.stride).astype(np.int64) * self.stride, 0, bx_max)

        # Pack `(oz, oy, ox)` into a 1D `int64` scalar key (`15x` faster than 2D `np.unique(..., axis=0)`!)
        key64 = (oz_arr << 40) | (oy_arr << 20) | ox_arr
        uniq_k64, inv = np.unique(key64, return_inverse=True)
        uniq_tiles = np.stack(
            [(uniq_k64 >> 40) & 0xFFFFF, (uniq_k64 >> 20) & 0xFFFFF, uniq_k64 & 0xFFFFF],
            axis=-1,
        ).astype(np.int32)

        # Prefetch ALL needed `128^3` Zarr chunks across all sparse tiles in one parallel batch (`48` HTTP workers)!
        kz, ky, kx = self.streamer.chunks
        needed_chunks = set()
        for oz, oy, ox in uniq_tiles:
            z1, y1, x1 = min(Z, int(oz) + self.bs), min(Y, int(oy) + self.bs), min(X, int(ox) + self.bs)
            for cz in range(int(oz) // kz, (z1 - 1) // kz + 1):
                for cy in range(int(oy) // ky, (y1 - 1) // ky + 1):
                    for cx in range(int(ox) // kx, (x1 - 1) // kx + 1):
                        needed_chunks.add((cz, cy, cx))
        chunk_cache = self.streamer.prefetch_chunk_coords(needed_chunks)
        self.num_zarr_chunks_fetched += len(chunk_cache)

        order = np.argsort(inv, kind="quicksort")
        counts = np.bincount(inv, minlength=len(uniq_tiles))
        starts = np.concatenate([[0], np.cumsum(counts)])
        dev = self.m7.dev

        # Process sparse tiles in mini-batches (`predict_blocks_batched` uses GPU batch=4, CPU batch=1)
        is_cpu = dev.type == "cpu"
        batch_span = 2 if is_cpu else 8
        infer_bs = 1 if is_cpu else 4
        for b0 in range(0, len(uniq_tiles), batch_span):
            sub_tiles = uniq_tiles[b0 : b0 + batch_span]
            need_infer_blks: List[np.ndarray] = []
            need_infer_keys: List[Tuple[int, int, int]] = []
            batch_saved: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray]] = {}
            active_meta: List[Tuple[np.ndarray, int, int, int, int, int, int]] = []
            for loc_i, (oz, oy, ox) in enumerate(sub_tiles):
                ti = b0 + loc_i
                pts_sub = valid_idx[order[starts[ti] : starts[ti + 1]]]
                if len(pts_sub) == 0:
                    continue
                oz_i, oy_i, ox_i = int(oz), int(oy), int(ox)
                dz = min(self.bs, Z - oz_i)
                dy = min(self.bs, Y - oy_i)
                dx = min(self.bs, X - ox_i)
                tkey = (oz_i, oy_i, ox_i)
                if tkey in self.block_cache:
                    # Pin hit in `batch_saved` and refresh LRU order so later evictions in this sub-batch never drop it
                    val_cached = self.block_cache.pop(tkey)
                    self.block_cache[tkey] = val_cached
                    batch_saved[tkey] = val_cached
                else:
                    need_infer_blks.append(self.streamer.read_box(oz_i, oz_i + dz, oy_i, oy_i + dy, ox_i, ox_i + dx, chunk_cache=chunk_cache))
                    need_infer_keys.append(tkey)
                active_meta.append((pts_sub, oz_i, oy_i, ox_i, dz, dy, dx))

            if not active_meta:
                continue
            if need_infer_blks:
                inferred_pairs = self.m7.predict_blocks_batched(need_infer_blks, batch_size=infer_bs)
                self.num_blocks_evaluated += len(inferred_pairs)
                max_cache_blks = 16 if is_cpu else 240
                for tkey, (ct_t_new, rp_t_new) in zip(need_infer_keys, inferred_pairs):
                    pair_fp16 = (
                        ct_t_new.detach().cpu().to(torch.float16).numpy(),
                        rp_t_new.detach().cpu().to(torch.float16).numpy(),
                    )
                    batch_saved[tkey] = pair_fp16
                    while len(self.block_cache) >= max_cache_blks:
                        self.block_cache.pop(next(iter(self.block_cache)))
                    self.block_cache[tkey] = pair_fp16

            for pts_sub, oz_i, oy_i, ox_i, dz, dy, dx in active_meta:
                tkey_cur = (oz_i, oy_i, ox_i)
                ct_fp16, rp_fp16 = batch_saved[tkey_cur]
                ct_t = torch.from_numpy(ct_fp16).to(device=dev, dtype=torch.float32)
                rp_t = torch.from_numpy(rp_fp16).to(device=dev, dtype=torch.float32)
                lz = torch.from_numpy(zf[pts_sub] - float(oz_i)).to(dev)
                ly = torch.from_numpy(yf[pts_sub] - float(oy_i)).to(dev)
                lx = torch.from_numpy(xf[pts_sub] - float(ox_i)).to(dev)
                gnz = (2.0 * lz / max(1.0, float(dz - 1)) - 1.0).clamp(-1.0, 1.0)
                gny = (2.0 * ly / max(1.0, float(dy - 1)) - 1.0).clamp(-1.0, 1.0)
                gnx = (2.0 * lx / max(1.0, float(dx - 1)) - 1.0).clamp(-1.0, 1.0)
                grid_pts = torch.stack([gnx, gny, gnz], dim=-1).view(1, 1, 1, -1, 3)

                both_5d = torch.stack([ct_t, rp_t], dim=0)[None]
                sampled_2 = F.grid_sample(both_5d, grid_pts, mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0, 0]
                s_np = sampled_2.cpu().numpy()
                ct_out[pts_sub] = s_np[0]
                rp_out[pts_sub] = s_np[1]

                if n3_out is not None and dz >= 16 and dy >= 16 and dx >= 16:
                    n_low, _ = compute_pure_geom_normals_and_conf(ct_t, rp_t, mix=0.72)
                    n_s = F.grid_sample(n_low[None], grid_pts, mode="bilinear", padding_mode="border", align_corners=False)[0, :, 0, 0]
                    n_s = n_s / torch.linalg.norm(n_s, dim=0, keepdim=True).clamp_min(1e-6)
                    n3_out[:, pts_sub] = n_s.cpu().numpy()

        return (
            ct_out.reshape(orig_shape),
            rp_out.reshape(orig_shape),
            n3_out.reshape((3,) + orig_shape) if n3_out is not None else None,
        )


# ---------------------------------------------------------------------------
# Shared 2D Variational + Bidirectional Cycle-Consistent Sheet Solver on `(Nz, Hr, Ns)`
# ---------------------------------------------------------------------------

def _solve_coupled_2d_slab(
    ct_slab: np.ndarray,           # (Nz, Hr, Ns) float32
    rp_slab: np.ndarray,           # (Nz, Hr, Ns) float32
    seed_zrs: Tuple[int, float, int],
    d_wrap: float,
    step_z_vox: float,
    step_s_vox: float,
    device: torch.device,
    opt_steps: int = 90,
    lr: float = 0.12,
    boundary_margin: float = 4.5,
    cycle_tol_wrap_frac: float = 0.32,
    compute_reverse: bool = True,
) -> Dict[str, Any]:
    """Run Intensity Baseline, 1D Row-Wise Greedy Snap, and 2D Variational Cycle-Consistent Solver on `(Nz, Hr, Ns)`."""
    if device.type == "mps":
        # PyTorch Metal MPS currently lacks `aten::grid_sampler_3d_backward`; run the lightweight 2D sheet optimizer on CPU
        # while 3D `surface_m7` nnU-Net inference runs natively on Metal MPS.
        device = torch.device("cpu")
    Nz, Hr, Ns = rp_slab.shape
    zs, rs, ss = seed_zrs

    # 1. Compute 3D tangent slopes `(du/d(iz), du/d(is))` directly in slab grid coordinates
    ct_t = torch.from_numpy(ct_slab.astype(np.float32)).to(device)
    rp_t = torch.from_numpy(rp_slab.astype(np.float32)).to(device)
    n3_s, conf_s = compute_pure_geom_normals_and_conf(ct_t, rp_t, mix=0.74)
    sg = torch.where(n3_s[1] < 0.0, -1.0, 1.0)
    nr = (n3_s[1] * sg).clamp_min(0.28)
    gate = (conf_s > 0.012).float()
    max_sl_z = 0.95 * float(step_z_vox)
    max_sl_s = 0.95 * float(step_s_vox)
    # Note: derivatives on `(iz, ir, is)` already measure slope per grid index!
    sz_s = (-n3_s[0] * sg / nr).clamp(-max_sl_z, max_sl_z) * gate
    ss_s = (-n3_s[2] * sg / nr).clamp(-max_sl_s, max_sl_s) * gate

    sz_vol = F.interpolate(sz_s[None, None], size=(Nz, Hr, Ns), mode="trilinear", align_corners=False)[0, 0].cpu().numpy()
    ss_vol = F.interpolate(ss_s[None, None], size=(Nz, Hr, Ns), mode="trilinear", align_corners=False)[0, 0].cpu().numpy()

    # 2. Method A: Intensity / Unconstrained Local Argmax + Gaussian Smooth Baseline
    r_win_lo = max(4, int(round(rs - 1.8 * d_wrap)))
    r_win_hi = min(Hr - 4, int(round(rs + 1.8 * d_wrap)))
    ct_sm = gaussian_filter(ct_slab[:, r_win_lo:r_win_hi, :], sigma=(1.2, 0.8, 1.2))
    u_base = (r_win_lo + np.argmax(ct_sm, axis=1)).astype(np.float32)
    u_base = gaussian_filter(u_base, sigma=2.0).astype(np.float32)

    # 3. Method B: 1D Row-Wise Greedy Ridge Tracker (classic uncoupled row-by-row propagation from `ss`)
    u_greedy = np.full((Nz, Ns), float(rs), dtype=np.float32)
    search_rad_g = max(3, int(round(0.65 * d_wrap)))
    z_idx = np.arange(Nz, dtype=np.int32)
    # Uncoupled Z initialization (`constant rs` snapped independently per Z!)
    for zi in range(Nz):
        r0 = int(np.clip(round(rs), search_rad_g, Hr - 1 - search_rad_g))
        seg = rp_slab[zi, r0 - search_rad_g : r0 + search_rad_g + 1, ss]
        u_greedy[zi, ss] = float(r0 - search_rad_g + int(np.argmax(seg)))
    for s_dir in (range(ss + 1, Ns), range(ss - 1, -1, -1)):
        step_dir = 1 if (len(s_dir) > 0 and s_dir[0] > ss) else -1
        for si in s_dir:
            prev_u = np.clip(np.round(u_greedy[:, si - step_dir]).astype(np.int32), search_rad_g, Hr - 1 - search_rad_g)
            best_u = prev_u.astype(np.float32)
            best_v = np.full(Nz, -1.0, dtype=np.float32)
            for du in range(-search_rad_g, search_rad_g + 1):
                cand = prev_u + du
                vals = rp_slab[z_idx, cand, si] - 0.015 * float(du * du)
                take = vals > best_v
                best_v[take] = vals[take]
                best_u[take] = cand[take].astype(np.float32)
            u_greedy[:, si] = best_u

    # 3b. Method B2: 2D Wavefront Local Patch Growth (`GrowPatch`-style outward ring propagation from `(zs, rs, ss)`)
    u_growpatch = np.full((Nz, Ns), float(rs), dtype=np.float32)
    valid_growpatch = np.zeros((Nz, Ns), dtype=bool)
    valid_growpatch[zs, ss] = True
    search_rad_gp = max(2, int(round(0.46 * d_wrap)))
    zz_all, ss_all = np.meshgrid(np.arange(Nz, dtype=np.int32), np.arange(Ns, dtype=np.int32), indexing="ij")
    ring_dist = np.maximum(np.abs(zz_all - zs), np.abs(ss_all - ss))
    max_ring = int(ring_dist.max())
    for rd in range(1, max_ring + 1):
        pts_r, pts_c = np.nonzero(ring_dist == rd)
        if len(pts_r) == 0:
            continue
        # Vectorized neighbor extrapolation from already-placed inner ring `(rd - 1)`
        u_sum = np.zeros(len(pts_r), dtype=np.float32)
        w_cnt = np.zeros(len(pts_r), dtype=np.float32)
        for dr_n, dc_n in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr = np.clip(pts_r + dr_n, 0, Nz - 1)
            nc = np.clip(pts_c + dc_n, 0, Ns - 1)
            ok_n = valid_growpatch[nr, nc] & ((nr != pts_r) | (nc != pts_c))
            if not np.any(ok_n):
                continue
            un_v = u_growpatch[nr, nc]
            # Extrapolate one step further using second-ring inner neighbor `(nr + dr_n, nc + dc_n)` when valid
            nr2 = np.clip(nr + dr_n, 0, Nz - 1)
            nc2 = np.clip(nc + dc_n, 0, Ns - 1)
            ok_n2 = ok_n & valid_growpatch[nr2, nc2] & ((nr2 != nr) | (nc2 != nc))
            pred_n = np.where(ok_n2, 2.0 * un_v - u_growpatch[nr2, nc2], un_v)
            pred_n = np.clip(pred_n, un_v - 0.35 * d_wrap, un_v + 0.35 * d_wrap)
            wt = 1.0 if (dr_n == 0 or dc_n == 0) else 0.7071
            u_sum += np.where(ok_n, wt * pred_n, 0.0)
            w_cnt += np.where(ok_n, wt, 0.0)
        has_parent = w_cnt > 0.1
        if not np.any(has_parent):
            continue
        u_pred_gp = np.where(has_parent, u_sum / np.maximum(w_cnt, 1e-6), float(rs))
        ub_gp = np.clip(np.round(u_pred_gp).astype(np.int32), search_rad_gp, Hr - 1 - search_rad_gp)
        best_u_gp = np.clip(u_pred_gp, 1.0, float(Hr - 2))
        best_v_gp = np.full(len(pts_r), -1.0, dtype=np.float32)
        best_rp_gp = np.zeros(len(pts_r), dtype=np.float32)
        for du in range(-search_rad_gp, search_rad_gp + 1):
            cand = ub_gp + du
            rp_v = rp_slab[pts_r, cand, pts_c]
            dist_p = cand.astype(np.float32) - u_pred_gp
            score_v = rp_v - 0.028 * (dist_p * dist_p)
            take = score_v > best_v_gp
            best_v_gp[take] = score_v[take]
            best_u_gp[take] = cand[take].astype(np.float32)
            best_rp_gp[take] = rp_v[take]
        # Sub-voxel parabolic peak refinement for GrowPatch
        ui_pk = np.clip(best_u_gp.astype(np.int32), 1, Hr - 2)
        pm_v = rp_slab[pts_r, ui_pk - 1, pts_c]
        p0_v = rp_slab[pts_r, ui_pk, pts_c]
        pp_v = rp_slab[pts_r, ui_pk + 1, pts_c]
        den_v = pm_v - 2.0 * p0_v + pp_v
        sub_off = np.where(den_v < -1e-5, np.clip(0.5 * (pm_v - pp_v) / np.minimum(den_v, -1e-5), -0.45, 0.45), 0.0)
        best_u_gp = np.clip(best_u_gp + sub_off, 1.0, float(Hr - 2))
        keep_gp = has_parent & (best_rp_gp >= 0.08) & (ct_slab[pts_r, ui_pk, pts_c] >= 8.0)
        u_growpatch[pts_r, pts_c] = best_u_gp
        valid_growpatch[pts_r, pts_c] = keep_gp

    # 4. Method C (Ours): 2D Geodesic Coupled Init + 5-Term Variational Energy + Bidirectional Cycle Gate
    fg_band = (ct_slab.max(axis=1) >= 10.0) & (rp_slab.max(axis=1) >= 0.05)
    if not bool(fg_band.any()):
        fg_band = np.ones((Nz, Ns), dtype=bool)
    soft_lo = 2.0
    soft_hi = max(soft_lo + 1.0, float(Hr) - 3.0)

    def _geodesic_2d_core(
        seed_pt: Tuple[int, float, int],
        rp_v: np.ndarray,
        sz_v: np.ndarray,
        ss_v: np.ndarray,
        fg_b: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        n0, _, n2 = rp_v.shape
        z0, u0, s0 = seed_pt
        z_i = np.arange(n0, dtype=np.int32)
        snap_rad = max(1, min(4, int(round(0.32 * d_wrap))))
        sig_snap = max(0.95, 0.24 * d_wrap)
        u_init = np.full((n0, n2), float(u0), dtype=np.float32)
        u_init[z0, s0] = float(np.clip(u0, soft_lo, soft_hi))

        def _refine_pt(zi: int, si: int, u_pred: float) -> float:
            up_c = float(np.clip(u_pred, soft_lo, soft_hi))
            ub = int(np.clip(round(up_c), snap_rad, Hr - 1 - snap_rad))
            num, den = 0.0, 0.0
            for du in range(-snap_rad, snap_rad + 1):
                uu = ub + du
                dist = float(uu) - up_c
                if abs(dist) > 0.36 * d_wrap:
                    continue
                rv = float(rp_v[zi, uu, si])
                w = math.exp(-0.5 * (dist / sig_snap) ** 2) * (rv * rv)
                num += w * float(uu)
                den += w
            u_ref = (0.50 * up_c + 0.50 * (num / den)) if den > 0.020 else up_c
            return float(np.clip(u_ref, soft_lo, soft_hi))

        for zi in range(z0 + 1, n0):
            up = float(u_init[zi - 1, s0])
            ui = int(np.clip(round(up), 0, Hr - 1))
            step_z = float(sz_v[zi - 1, ui, s0]) if fg_b[zi, s0] else 0.0
            u_init[zi, s0] = _refine_pt(zi, s0, up + step_z)
        for zi in range(z0 - 1, -1, -1):
            up = float(u_init[zi + 1, s0])
            ui = int(np.clip(round(up), 0, Hr - 1))
            step_z = float(sz_v[zi + 1, ui, s0]) if fg_b[zi, s0] else 0.0
            u_init[zi, s0] = _refine_pt(zi, s0, up - step_z)

        u_init[:, s0] = np.clip(gaussian_filter(u_init[:, s0], sigma=1.4), soft_lo, soft_hi)
        u_init[z0, s0] = float(np.clip(u0, soft_lo, soft_hi))

        def _sweep_s(s_range) -> None:
            ds_sign = 1 if (len(s_range) > 0 and s_range[0] > s0) else -1
            for si in s_range:
                sp = si - ds_sign
                up_s = u_init[:, sp]
                ui_s = np.clip(np.round(up_s).astype(np.int32), 0, Hr - 1)
                fg_c = fg_b[:, si]
                pred_s = np.clip(up_s + np.where(fg_c, float(ds_sign) * ss_v[z_i, ui_s, sp], 0.0), soft_lo, soft_hi)
                u_col = pred_s.copy()
                hr_max = Hr - 1
                for zi in range(1, n0):
                    if fg_c[zi - 1] and fg_c[zi]:
                        up_v = float(u_col[zi - 1])
                        uiz = 0 if up_v <= 0.0 else (hr_max if up_v >= float(hr_max) else int(round(up_v)))
                        vn = 0.72 * float(u_col[zi]) + 0.28 * (up_v + float(sz_v[zi - 1, uiz, si]))
                        u_col[zi] = soft_lo if vn < soft_lo else (soft_hi if vn > soft_hi else vn)
                for zi in range(n0 - 2, -1, -1):
                    if fg_c[zi + 1] and fg_c[zi]:
                        up_v = float(u_col[zi + 1])
                        uiz = 0 if up_v <= 0.0 else (hr_max if up_v >= float(hr_max) else int(round(up_v)))
                        vn = 0.78 * float(u_col[zi]) + 0.22 * (up_v - float(sz_v[zi + 1, uiz, si]))
                        u_col[zi] = soft_lo if vn < soft_lo else (soft_hi if vn > soft_hi else vn)

                ub = np.clip(np.round(u_col).astype(np.int32), snap_rad, Hr - 1 - snap_rad)
                num = np.zeros(n0, dtype=np.float32)
                den = np.zeros(n0, dtype=np.float32)
                for du in range(-snap_rad, snap_rad + 1):
                    uu = ub + du
                    dist = uu.astype(np.float32) - u_col
                    gate_d = (np.abs(dist) <= 0.36 * d_wrap).astype(np.float32)
                    rv = rp_v[z_i, uu, si]
                    w = np.exp(-0.5 * (dist / sig_snap) ** 2) * (rv * rv) * gate_d
                    num += w * uu.astype(np.float32)
                    den += w
                has_r = (den > 0.020) & fg_c
                u_next = u_col.copy()
                u_next[has_r] = 0.48 * u_col[has_r] + 0.52 * (num[has_r] / den[has_r])
                u_next = np.clip(gaussian_filter(u_next, sigma=1.15), soft_lo, soft_hi)
                u_init[:, si] = u_next

        _sweep_s(range(s0 + 1, n2))
        _sweep_s(range(s0 - 1, -1, -1))
        ok_m = fg_b & (u_init > soft_lo + 0.25) & (u_init < soft_hi - 0.25)
        ok_m[z0, s0] = True
        return u_init, ok_m

    def _geodesic_2d_init(seed_pt: Tuple[int, float, int]) -> Tuple[np.ndarray, np.ndarray]:
        return _geodesic_2d_core(seed_pt, rp_slab, sz_vol, ss_vol, fg_band)

    rp_slab_T = np.transpose(rp_slab, (2, 1, 0))
    sz_vol_T = np.transpose(ss_vol, (2, 1, 0))
    ss_vol_T = np.transpose(sz_vol, (2, 1, 0))
    fg_band_T = fg_band.T

    def _geodesic_bwd_best(seed_pt: Tuple[int, float, int]) -> Tuple[np.ndarray, np.ndarray]:
        zb_p, ub_p, sb_p = seed_pt
        ug_z, ok_z = _geodesic_2d_core((zb_p, ub_p, sb_p), rp_slab, sz_vol, ss_vol, fg_band)
        ug_s_t, ok_s_t = _geodesic_2d_core((sb_p, ub_p, zb_p), rp_slab_T, sz_vol_T, ss_vol_T, fg_band_T)
        ug_s, ok_s = ug_s_t.T.copy(), ok_s_t.T.copy()
        if abs(float(ug_s[zs, ss]) - float(rs)) < abs(float(ug_z[zs, ss]) - float(rs)):
            return ug_s, ok_s
        return ug_z, ok_z

    def _optimize_2d(
        u_geod: np.ndarray,
        ok_m: np.ndarray,
        steps: int,
        gp_mask: Optional[np.ndarray] = None,
        gp_target: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        rp_5d = rp_t[None, None]
        sz_5d = torch.from_numpy(sz_vol).to(device)[None, None]
        ss_5d = torch.from_numpy(ss_vol).to(device)[None, None]
        u_anch = torch.from_numpy(u_geod.astype(np.float32)).to(device)
        w_dom = torch.from_numpy(ok_m.astype(np.float32)).to(device)
        if float(w_dom.mean().item()) < 0.999:
            w_sm = gaussian_filter(ok_m.astype(np.float32), sigma=1.5)
            w_dom = torch.from_numpy(np.maximum(ok_m.astype(np.float32), 0.15 * w_sm)).to(device)
        w_gp_t = torch.from_numpy(gp_mask.astype(np.float32)).to(device) if gp_mask is not None else None
        u_gp_t = torch.from_numpy(gp_target.astype(np.float32)).to(device) if gp_target is not None else None

        u_var = u_anch.clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([u_var], lr=lr)
        zz = torch.linspace(-1.0, 1.0, Nz, device=device)[:, None].expand(Nz, Ns)
        xx = torch.linspace(-1.0, 1.0, Ns, device=device)[None, :].expand(Nz, Ns)
        with torch.no_grad():
            dz0 = (u_anch[1:, :] - u_anch[:-1, :]) / float(step_z_vox)
            ds0 = (u_anch[:, 1:] - u_anch[:, :-1]) / float(step_s_vox)
            g0 = torch.sqrt(1.0 + F.pad(dz0, (0, 0, 0, 1)) ** 2 + F.pad(ds0, (0, 1, 0, 0)) ** 2).detach()

        with torch.enable_grad():
            for _ in range(steps):
                opt.zero_grad()
                un = 2.0 * u_var / max(1.0, float(Hr - 1)) - 1.0
                grid = torch.stack([xx, un, zz], dim=-1)[None, None]
                r_val = F.grid_sample(rp_5d, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]
                sz_at = F.grid_sample(sz_5d, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]
                ss_at = F.grid_sample(ss_5d, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]

                e_ridge = -1.65 * (w_dom * r_val).mean()
                du_dz = u_var[1:, :] - u_var[:-1, :]
                du_ds = u_var[:, 1:] - u_var[:, :-1]
                wz = 0.5 * (w_dom[1:, :] + w_dom[:-1, :])
                ws = 0.5 * (w_dom[:, 1:] + w_dom[:, :-1])
                e_norm = 1.20 * (
                    (wz * ((du_dz - 0.5 * (sz_at[1:, :] + sz_at[:-1, :])) / float(step_z_vox)) ** 2).mean()
                    + (ws * ((du_ds - 0.5 * (ss_at[:, 1:] + ss_at[:, :-1])) / float(step_s_vox)) ** 2).mean()
                )
                d2_zz = u_var[2:, :] - 2.0 * u_var[1:-1, :] + u_var[:-2, :]
                d2_ss = u_var[:, 2:] - 2.0 * u_var[:, 1:-1] + u_var[:, :-2]
                d2_zs = u_var[1:, 1:] - u_var[1:, :-1] - u_var[:-1, 1:] + u_var[:-1, :-1]
                e_bend = 0.85 * ((d2_zz ** 2).mean() + (d2_ss ** 2).mean() + 2.0 * (d2_zs ** 2).mean()) + 4.0 * (
                    (wz * F.relu(torch.abs(du_dz) / float(step_z_vox) - 0.72) ** 2).mean()
                    + (ws * F.relu(torch.abs(du_ds) / float(step_s_vox) - 0.85) ** 2).mean()
                )
                g_cur = torch.sqrt(
                    1.0
                    + F.pad(du_dz / float(step_z_vox), (0, 0, 0, 1)) ** 2
                    + F.pad(du_ds / float(step_s_vox), (0, 1, 0, 0)) ** 2
                )
                e_metric = 0.15 * (w_dom * (g_cur - g0) ** 2).mean()
                wrap_dev = torch.abs(u_var - u_anch) / max(4.0, float(d_wrap))
                e_coll = 3.20 * (w_dom * F.relu(wrap_dev - 0.38) ** 2).mean()
                if w_gp_t is not None and u_gp_t is not None:
                    w_gp_sum = torch.clamp(w_gp_t.sum(), min=16.0)
                    e_gp = (
                        1.25
                        * (w_gp_t * ((u_var - u_gp_t) / max(3.5, 0.32 * float(d_wrap))) ** 2).sum()
                        / w_gp_sum
                    )
                else:
                    e_gp = 0.0

                loss = e_ridge + e_norm + e_bend + e_metric + e_coll + e_gp
                loss.backward()
                opt.step()
                with torch.no_grad():
                    u_var.clamp_(0.0, float(Hr - 1))
        return u_var.detach().cpu().numpy().astype(np.float32)

    # Multi-Stride Slope-Guided Wavefront Skeleton (`gp_core`, v3.2):
    # Extract the slope-consistent seed component from `u_growpatch` (leaving `GrowPatch-Py` arrays
    # 100% untouched!) and bridge narrow micro-cracks (`strides L in 1, 4, 11, 22` solver pixels)
    # using midpoint 3D `surface_m7` normal slopes `(sz_vol, ss_vol)` within `|du| <= 0.33 * d_wrap`.
    ui_gp_all = np.clip(np.round(u_growpatch).astype(np.int32), 0, Hr - 1)
    rp_gp_all = rp_slab[np.arange(Nz)[:, None], ui_gp_all, np.arange(Ns)[None, :]]
    sz_gp_all = sz_vol[np.arange(Nz)[:, None], ui_gp_all, np.arange(Ns)[None, :]]
    ss_gp_all = ss_vol[np.arange(Nz)[:, None], ui_gp_all, np.arange(Ns)[None, :]]
    gp_cand = valid_growpatch & fg_band & (rp_gp_all >= 0.16)
    bad_jump = np.zeros((Nz, Ns), dtype=bool)
    duz_gp = u_growpatch[1:, :] - u_growpatch[:-1, :]
    dus_gp = u_growpatch[:, 1:] - u_growpatch[:, :-1]
    res_dz_gp = np.abs(duz_gp - 0.5 * (sz_gp_all[1:, :] + sz_gp_all[:-1, :]))
    res_ds_gp = np.abs(dus_gp - 0.5 * (ss_gp_all[:, 1:] + ss_gp_all[:, :-1]))
    jz_gp = ((np.abs(duz_gp) > 0.46 * d_wrap) | (res_dz_gp > 0.38 * d_wrap)) & gp_cand[1:, :] & gp_cand[:-1, :]
    js_gp = ((np.abs(dus_gp) > 0.46 * d_wrap) | (res_ds_gp > 0.38 * d_wrap)) & gp_cand[:, 1:] & gp_cand[:, :-1]
    bad_jump[1:, :] |= jz_gp
    bad_jump[:-1, :] |= jz_gp
    bad_jump[:, 1:] |= js_gp
    bad_jump[:, :-1] |= js_gp
    gp_clean = gp_cand & (~bad_jump)
    gp_clean[zs, ss] = True
    lbl_gp, n_gp_cc = cc_label(gp_clean)
    gp_core = ((lbl_gp == int(lbl_gp[zs, ss])) & gp_clean) if (n_gp_cc > 0 and lbl_gp[zs, ss] > 0) else gp_clean.copy()
    u_gp_anchor = u_growpatch.copy()
    u_gp_anchor[zs, ss] = float(np.clip(rs, soft_lo, soft_hi))

    rad_bridge = max(2, min(5, int(round(0.32 * d_wrap))))
    dirs_8 = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    for rd in range(1, max_ring + 1):
        pts_r_all, pts_c_all = np.nonzero(ring_dist == rd)
        if len(pts_r_all) == 0:
            continue
        need_m = (~gp_core[pts_r_all, pts_c_all]) & fg_band[pts_r_all, pts_c_all]
        if not bool(need_m.any()):
            continue
        pr = pts_r_all[need_m]
        pc = pts_c_all[need_m]
        u_sum_b = np.zeros(len(pr), dtype=np.float32)
        w_cnt_b = np.zeros(len(pr), dtype=np.float32)
        has_l1 = np.zeros(len(pr), dtype=bool)
        for L_st in (1, 4, 11, 22):
            if L_st > 1 and bool(has_l1.all()):
                break
            w_scale = 1.0 / (1.0 + 0.20 * float(L_st - 1))
            for dr_n, dc_n in dirs_8:
                nr = pr + L_st * dr_n
                nc = pc + L_st * dc_n
                in_b = (nr >= 0) & (nr < Nz) & (nc >= 0) & (nc < Ns)
                if not bool(in_b.any()):
                    continue
                nr_c = np.clip(nr, 0, Nz - 1)
                nc_c = np.clip(nc, 0, Ns - 1)
                ok_p = in_b & gp_core[nr_c, nc_c]
                if L_st > 1:
                    ok_p = ok_p & (~has_l1)
                if not bool(ok_p.any()):
                    continue
                idx_p = np.nonzero(ok_p)[0]
                nr_v, nc_v = nr_c[idx_p], nc_c[idx_p]
                pr_v, pc_v = pr[idx_p], pc[idx_p]
                un_v = u_gp_anchor[nr_v, nc_v]
                ui_p = np.clip(np.round(un_v).astype(np.int32), 0, Hr - 1)
                sz_p = sz_vol[nr_v, ui_p, nc_v]
                ss_p = ss_vol[nr_v, ui_p, nc_v]
                mr_v = (nr_v + pr_v) // 2
                mc_v = (nc_v + pc_v) // 2
                um_i = np.clip(
                    np.round(un_v - 0.5 * float(L_st) * (float(dr_n) * sz_p + float(dc_n) * ss_p)).astype(np.int32),
                    0,
                    Hr - 1,
                )
                sz_m = 0.5 * (sz_p + sz_vol[mr_v, um_i, mc_v])
                ss_m = 0.5 * (ss_p + ss_vol[mr_v, um_i, mc_v])
                pred_v = un_v - float(L_st) * (float(dr_n) * sz_m + float(dc_n) * ss_m)
                wt = w_scale * (1.0 if (dr_n == 0 or dc_n == 0) else 0.7071)
                u_sum_b[idx_p] += wt * pred_v
                w_cnt_b[idx_p] += wt
                if L_st == 1:
                    has_l1[idx_p] = True
        has_par_b = w_cnt_b > 0.05
        if not bool(has_par_b.any()):
            continue
        ia = np.nonzero(has_par_b)[0]
        pr_a, pc_a = pr[ia], pc[ia]
        up_a = u_sum_b[ia] / np.maximum(w_cnt_b[ia], 1e-6)
        ub_a = np.clip(np.round(up_a).astype(np.int32), rad_bridge, Hr - 1 - rad_bridge)
        best_sc = np.full(len(ia), -1e6, dtype=np.float32)
        best_u = np.clip(up_a, soft_lo, soft_hi).astype(np.float32)
        best_r = np.zeros(len(ia), dtype=np.float32)
        for du_i in range(-rad_bridge, rad_bridge + 1):
            cand_u = ub_a + du_i
            dp = cand_u.astype(np.float32) - up_a
            rv = rp_slab[pr_a, cand_u, pc_a]
            sc = rv - 0.038 * (dp * dp)
            tk = (np.abs(dp) <= 0.33 * d_wrap) & (sc > best_sc)
            best_sc[tk] = sc[tk]
            best_u[tk] = cand_u[tk].astype(np.float32)
            best_r[tk] = rv[tk]
        min_rp_req = np.where(has_l1[ia], 0.20, 0.25)
        acc = (best_r >= min_rp_req) & (ct_slab[pr_a, np.clip(np.round(best_u).astype(np.int32), 0, Hr - 1), pc_a] >= 8.0)
        if not bool(acc.any()):
            continue
        pr_k, pc_k, uk = pr_a[acc], pc_a[acc], best_u[acc]
        ok_nb = np.ones(len(pr_k), dtype=bool)
        for dr_c, dc_c in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr_k = np.clip(pr_k + dr_c, 0, Nz - 1)
            nc_k = np.clip(pc_k + dc_c, 0, Ns - 1)
            same_pt = (nr_k == pr_k) & (nc_k == pc_k)
            has_nb = (~same_pt) & gp_core[nr_k, nc_k]
            ok_nb &= (~has_nb) | (np.abs(uk - u_gp_anchor[nr_k, nc_k]) <= 0.35 * d_wrap)
        pr_ok, pc_ok = pr_k[ok_nb], pc_k[ok_nb]
        u_gp_anchor[pr_ok, pc_ok] = np.clip(uk[ok_nb], soft_lo, soft_hi)
        gp_core[pr_ok, pc_ok] = True

    zz_f, ss_f = np.meshgrid(np.arange(Nz, dtype=np.float32), np.arange(Ns, dtype=np.float32), indexing="ij")
    rad_norm = np.hypot(
        (zz_f - float(zs)) / max(1.0, 0.5 * float(Nz)),
        (ss_f - float(ss)) / max(1.0, 0.5 * float(Ns)),
    )

    has_gp_skel = int(gp_core.sum()) >= 32
    if has_gp_skel:
        dist_gp, idx_gp = distance_transform_edt(~gp_core, return_indices=True)
        pull_scale = max(80.0, 0.22 * float(max(Nz, Ns)))
        w_pull_full = np.exp(-0.5 * (dist_gp / pull_scale) ** 2).astype(np.float32)
        seed_free_ramp = np.clip((rad_norm - 0.16) / 0.12, 0.0, 1.0).astype(np.float32)
    else:
        dist_gp = np.zeros((Nz, Ns), dtype=np.float32)

    def _pull_to_wavefront(u_raw_in: np.ndarray, exclude_seed_zone: bool = False) -> np.ndarray:
        if not has_gp_skel:
            return u_raw_in
        du_near = (u_gp_anchor - u_raw_in)[idx_gp[0], idx_gp[1]]
        du_sm = gaussian_filter(du_near.astype(np.float32), sigma=6.0)
        wp = w_pull_full * seed_free_ramp if exclude_seed_zone else w_pull_full
        return np.clip(u_raw_in + wp * du_sm, soft_lo, soft_hi).astype(np.float32)

    u_geod_raw, ok_fwd = _geodesic_2d_init(seed_zrs)
    if has_gp_skel:
        u_geod_fwd = _pull_to_wavefront(u_geod_raw, exclude_seed_zone=False)
        u_geod_fwd[zs, ss] = float(np.clip(rs, soft_lo, soft_hi))
        u_fwd = _optimize_2d(u_geod_fwd, ok_fwd, opt_steps, gp_mask=(gp_core & ok_fwd), gp_target=u_gp_anchor)
    else:
        u_geod_fwd = u_geod_raw
        u_fwd = _optimize_2d(u_geod_fwd, ok_fwd, opt_steps)

    # Certified Multi-Ring (`A -> B_m -> A`) Bidirectional Cycle Verification (v3.2):
    if compute_reverse:
        ui_all = np.clip(np.round(u_fwd).astype(np.int32), 0, Hr - 1)
        rq_all = rp_slab[np.arange(Nz)[:, None], ui_all, np.arange(Ns)[None, :]]

        lbl_ok, n_ok_cc = cc_label(ok_fwd)
        main_ok = ((lbl_ok == int(lbl_ok[zs, ss])) & ok_fwd) if (n_ok_cc > 0 and lbl_ok[zs, ss] > 0) else ok_fwd
        anchor_hor = max(240.0, 0.28 * float(max(Nz, Ns)))
        pref_ok = (main_ok & (dist_gp <= anchor_hor)) if has_gp_skel else main_ok
        gp_bwd_base = (gp_core & (rad_norm >= 0.24)) if has_gp_skel else None

        quad_masks = [
            (zz_f <= float(zs)) & (ss_f <= float(ss)),
            (zz_f <= float(zs)) & (ss_f > float(ss)),
            (zz_f > float(zs)) & (ss_f <= float(ss)),
            (zz_f > float(zs)) & (ss_f > float(ss)),
        ]
        cert_maps: List[np.ndarray] = []
        cert_anchors: List[Tuple[int, int, float]] = []
        all_maps: List[np.ndarray] = []
        all_ret: List[float] = []

        for r_lo, r_hi, need_more in ((0.26, 0.54, True), (0.54, 0.88, True), (0.10, 0.26, False)):
            if (not need_more) and len(cert_maps) >= 2:
                continue
            for qm in quad_masks:
                cand = pref_ok & qm & (rad_norm >= r_lo) & (rad_norm < r_hi) & (rq_all > 0.24)
                if int(cand.sum()) < 12:
                    cand = main_ok & qm & (rad_norm >= r_lo) & (rad_norm < r_hi) & (rq_all > 0.24)
                if int(cand.sum()) < 12:
                    cand = main_ok & qm & (rad_norm >= r_lo) & (rad_norm < r_hi)
                if int(cand.sum()) < 12:
                    continue
                score_q = (rq_all + 0.20 * rad_norm) * cand.astype(np.float32)
                idx_b = int(np.argmax(score_q))
                zb, sb = [int(v) for v in np.unravel_index(idx_b, score_q.shape)]
                ub = float(u_fwd[zb, sb])
                ug_b_raw, ok_b = _geodesic_bwd_best((zb, ub, sb))
                ug_b = _pull_to_wavefront(ug_b_raw, exclude_seed_zone=True)
                ug_b[zb, sb] = float(np.clip(ub, soft_lo, soft_hi))
                ub_opt = _optimize_2d(
                    ug_b,
                    ok_b,
                    max(32, opt_steps // 2),
                    gp_mask=(gp_bwd_base & ok_b) if gp_bwd_base is not None else None,
                    gp_target=u_gp_anchor if gp_bwd_base is not None else None,
                )
                ret_e = abs(float(ub_opt[zs, ss]) - float(rs))
                all_maps.append(ub_opt)
                all_ret.append(ret_e)
                if ret_e <= 0.45 * d_wrap:
                    cert_maps.append(ub_opt)
                    cert_anchors.append((zb, sb, ret_e))

        # Cardinal-axis crosshair anchors (`zb == zs` or `sb == ss`) avoid crossing off-axis fold tears
        if len(cert_maps) < 2:
            for dz_f, ds_f in ((0.0, -0.32), (0.0, 0.32), (-0.32, 0.0), (0.32, 0.0), (0.0, -0.18), (0.0, 0.18)):
                zb_c = int(np.clip(round(float(zs) + dz_f * 0.5 * float(Nz)), 2, Nz - 3))
                sb_c = int(np.clip(round(float(ss) + ds_f * 0.5 * float(Ns)), 2, Ns - 3))
                # Snap to highest-ridge valid pixel in a 9x9 window around `(zb_c, sb_c)`
                w_z0, w_z1 = max(0, zb_c - 4), min(Nz, zb_c + 5)
                w_s0, w_s1 = max(0, sb_c - 4), min(Ns, sb_c + 5)
                sub_c = main_ok[w_z0:w_z1, w_s0:w_s1]
                if not bool(sub_c.any()):
                    continue
                sc_c = rq_all[w_z0:w_z1, w_s0:w_s1] * sub_c.astype(np.float32)
                iz_l, is_l = np.unravel_index(int(np.argmax(sc_c)), sc_c.shape)
                zb, sb = w_z0 + int(iz_l), w_s0 + int(is_l)
                ub = float(u_fwd[zb, sb])
                ug_b_raw, ok_b = _geodesic_bwd_best((zb, ub, sb))
                ug_b = _pull_to_wavefront(ug_b_raw, exclude_seed_zone=True)
                ug_b[zb, sb] = float(np.clip(ub, soft_lo, soft_hi))
                ub_opt = _optimize_2d(
                    ug_b,
                    ok_b,
                    max(32, opt_steps // 2),
                    gp_mask=(gp_bwd_base & ok_b) if gp_bwd_base is not None else None,
                    gp_target=u_gp_anchor if gp_bwd_base is not None else None,
                )
                ret_e = abs(float(ub_opt[zs, ss]) - float(rs))
                all_maps.append(ub_opt)
                all_ret.append(ret_e)
                if ret_e <= 0.45 * d_wrap:
                    cert_maps.append(ub_opt)
                    cert_anchors.append((zb, sb, ret_e))
                if len(cert_maps) >= 3:
                    break

        if cert_maps:
            sig_z = max(8.0, 0.38 * float(Nz))
            sig_s = max(8.0, 0.38 * float(Ns))
            w_sum = np.zeros((Nz, Ns), dtype=np.float32)
            u_sum = np.zeros((Nz, Ns), dtype=np.float32)
            for ub_m, (zb, sb, ret_e) in zip(cert_maps, cert_anchors):
                d2 = ((zz_f - float(zb)) / sig_z) ** 2 + ((ss_f - float(sb)) / sig_s) ** 2
                qual = float(np.exp(-0.5 * (ret_e / max(1.0, 0.22 * d_wrap)) ** 2))
                wm = (np.exp(-0.5 * d2) * max(0.15, qual) + 0.05).astype(np.float32)
                u_sum += wm * ub_m
                w_sum += wm
            u_bwd = (u_sum / np.maximum(w_sum, 1e-6)).astype(np.float32)
            seed_ret_err = float(np.median([x[2] for x in cert_anchors]))
            cert_stack = np.stack(cert_maps, axis=0)
            min_cert_err = np.min(np.abs(u_fwd[None, :, :] - cert_stack), axis=0).astype(np.float32)
            cons_err = np.abs(u_fwd - u_bwd).astype(np.float32)
            cycle_err = (0.55 * min_cert_err + 0.45 * cons_err).astype(np.float32)
        elif all_maps:
            best_i = int(np.argmin(all_ret))
            u_bwd = all_maps[best_i].astype(np.float32)
            seed_ret_err = float(all_ret[best_i])
            if seed_ret_err <= 0.70 * d_wrap:
                cycle_err = np.abs(u_fwd - u_bwd).astype(np.float32)
            else:
                # Recenter uncertified global offset around seed and penalize weak-ridge distal drift
                u_bwd_rc = u_bwd - float(u_bwd[zs, ss] - float(rs))
                cycle_err = (0.45 * np.abs(u_fwd - u_bwd_rc) + np.where(rq_all < 0.24, 0.35 * d_wrap, 0.0)).astype(np.float32)
        else:
            u_bwd = u_fwd.copy()
            seed_ret_err = 0.0
            cycle_err = np.zeros_like(u_fwd, dtype=np.float32)
    else:
        u_bwd = u_fwd.copy()
        seed_ret_err = 0.0
        cycle_err = np.zeros_like(u_fwd, dtype=np.float32)

    def _eval_sheet(u_map: np.ndarray, valid_m: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        u_tc = torch.from_numpy(u_map.astype(np.float32)).to(device)
        zz = torch.linspace(-1.0, 1.0, Nz, device=device)[:, None].expand(Nz, Ns)
        xx = torch.linspace(-1.0, 1.0, Ns, device=device)[None, :].expand(Nz, Ns)
        ct_5d = ct_t[None, None]
        rp_5d = rp_t[None, None]
        acc_ct = torch.zeros((Nz, Ns), device=device, dtype=torch.float32)
        for du in (-1.0, 0.0, 1.0):
            un = 2.0 * (u_tc + du) / max(1.0, float(Hr - 1)) - 1.0
            g = torch.stack([xx, un, zz], dim=-1)[None, None]
            acc_ct += F.grid_sample(ct_5d, g, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0, 0] / 3.0
        un0 = 2.0 * u_tc / max(1.0, float(Hr - 1)) - 1.0
        g0 = torch.stack([xx, un0, zz], dim=-1)[None, None]
        r_sheet = F.grid_sample(rp_5d, g0, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0, 0]
        fib = acc_ct.cpu().numpy().astype(np.float32)
        rlk = r_sheet.cpu().numpy().astype(np.float32)

        vm = valid_m if valid_m is not None else (fib >= 8.0)
        vz_e = vm[1:, :] & vm[:-1, :]
        vs_e = vm[:, 1:] & vm[:, :-1]
        du_z = np.abs(u_map[1:, :] - u_map[:-1, :])
        du_s = np.abs(u_map[:, 1:] - u_map[:, :-1])
        wj_z = int(((du_z > 0.50 * d_wrap) & vz_e).sum())
        wj_s = int(((du_s > 0.50 * d_wrap) & vs_e).sum())
        steep_z = int((((du_z / float(step_z_vox)) > 1.0) & vz_e).sum())
        steep_s = int((((du_s / float(step_s_vox)) > 1.0) & vs_e).sum())
        clamped = int((((u_map <= 4.05) | (u_map >= Hr - 5.05)) & vm).sum())
        mv = vm if int(vm.sum()) > 16 else np.ones_like(vm, dtype=bool)
        # High-frequency fiber sharpness (Laplacian energy normalized by local intensity)
        lap_f = np.abs(gaussian_filter(fib, sigma=0.8) - gaussian_filter(fib, sigma=3.0))
        sharp = float(lap_f[mv].mean())
        info = {
            "valid_area_frac": round(float(vm.mean()), 4),
            "mean_sheet_ridge_lock": round(float(rlk[mv].mean()), 4),
            "fiber_highfreq_contrast": round(sharp, 4),
            "wrap_jump_edges": wj_z + wj_s,
            "steep_edges_gt45deg": steep_z + steep_s,
            "clamped_vertices": clamped,
        }
        return fib, rlk, info

    # Active valid domain masks (`valid_var` strictly `<= valid_nocycle`):
    fib_tmp, rlk_tmp, _ = _eval_sheet(u_fwd)
    margin_eff = min(float(boundary_margin), 2.5)
    rlk_macro = gaussian_filter(rlk_tmp, sigma=2.5)
    valid_nocycle_raw = (
        fg_band
        & (u_fwd >= margin_eff)
        & (u_fwd <= (Hr - 1.0 - margin_eff))
        & (fib_tmp >= 6.0)
        & ((rlk_tmp >= 0.12) | (rlk_macro >= 0.17))
    )
    valid_nocycle_raw[zs, ss] = True
    lbl_nc, n_cc_nc = cc_label(binary_closing(valid_nocycle_raw, iterations=2) & fg_band)
    valid_nocycle = ((lbl_nc == int(lbl_nc[zs, ss])) & valid_nocycle_raw) if (n_cc_nc > 0 and lbl_nc[zs, ss] > 0) else valid_nocycle_raw

    cycle_gate_vox = (cycle_tol_wrap_frac + 0.16) * d_wrap
    tight_contact_gate = (cycle_tol_wrap_frac + 0.02) * d_wrap
    cycle_ok = (cycle_err <= cycle_gate_vox) & ((rlk_tmp >= 0.22) | (cycle_err <= tight_contact_gate))
    # Wavefront-Trust Geodesic Horizon (`v3.2`): prevent open-loop drift across fused multi-wrap folds
    # far beyond the slope-guided wavefront skeleton while allowing full-corridor PDE tear-bridging (`~2.4-3.4 mm`)
    if (Nz * Ns >= 40000) and has_gp_skel:
        gp_cov = float(gp_core.mean())
        hor_frac = 0.28 if gp_cov >= 0.08 else 0.36
        base_hor = max(240.0, hor_frac * float(max(Nz, Ns)))
        ext_hor = 1.38 * base_hor
        horizon_ok = (dist_gp <= base_hor) | ((dist_gp <= ext_hor) & (cycle_err <= 0.18 * d_wrap) & (rlk_tmp >= 0.28))
    else:
        horizon_ok = np.ones((Nz, Ns), dtype=bool)
    valid_raw = valid_nocycle & cycle_ok & horizon_ok
    valid_raw[zs, ss] = True
    valid_bridged = binary_closing(valid_raw, iterations=2) & valid_nocycle
    # Enforce strict zero wrap-jump adjacency (`|du| <= 0.48 * d_wrap`) across all active edges
    bad_je = np.zeros((Nz, Ns), dtype=bool)
    je_z = (np.abs(u_fwd[1:, :] - u_fwd[:-1, :]) > 0.48 * d_wrap) & valid_bridged[1:, :] & valid_bridged[:-1, :]
    je_s = (np.abs(u_fwd[:, 1:] - u_fwd[:, :-1]) > 0.48 * d_wrap) & valid_bridged[:, 1:] & valid_bridged[:, :-1]
    bad_je[1:, :] |= je_z
    bad_je[:-1, :] |= je_z
    bad_je[:, 1:] |= je_s
    bad_je[:, :-1] |= je_s
    bad_je[zs, ss] = False
    valid_bridged = valid_bridged & (~bad_je)
    valid_raw = valid_raw & (~bad_je)
    valid_raw[zs, ss] = True
    lbl, n_cc = cc_label(valid_bridged)
    if n_cc > 0 and lbl[zs, ss] > 0:
        valid_var = (lbl == int(lbl[zs, ss])) & valid_raw
    else:
        valid_var = valid_raw

    fib_base, rlk_base, m_base = _eval_sheet(u_base)
    fib_greedy, rlk_greedy, m_greedy = _eval_sheet(u_greedy)
    fib_gp, rlk_gp, m_gp = _eval_sheet(u_growpatch, valid_m=valid_growpatch)
    _, _, m_nocycle = _eval_sheet(u_fwd, valid_m=valid_nocycle)
    fib_var, rlk_var, m_var = _eval_sheet(u_fwd, valid_m=valid_var)

    mv = valid_var if int(valid_var.sum()) > 16 else np.ones_like(valid_var, dtype=bool)
    m_var.update({
        "d_wrap_vox": round(float(d_wrap), 3),
        "abstained_area_frac": round(float(max(0.0, float(fg_band.mean()) - float(valid_var.mean()))), 4),
        "cycle_pass_rate_quarter_wrap": round(float((cycle_err[mv] <= 0.25 * d_wrap).mean()), 4),
        "cycle_err_median_vox": round(float(np.median(cycle_err[mv])), 3),
        "cycle_err_p95_vox": round(float(np.percentile(cycle_err[mv], 95.0)), 3),
        "seed_return_err_vox": round(float(seed_ret_err), 3),
    })

    return {
        "u_base": u_base,
        "fib_base": fib_base,
        "rlk_base": rlk_base,
        "metrics_base": m_base,
        "u_greedy": u_greedy,
        "fib_greedy": fib_greedy,
        "rlk_greedy": rlk_greedy,
        "metrics_greedy": m_greedy,
        "u_growpatch": u_growpatch,
        "valid_growpatch": valid_growpatch,
        "fib_growpatch": fib_gp,
        "rlk_growpatch": rlk_gp,
        "metrics_growpatch": m_gp,
        "valid_nocycle": valid_nocycle,
        "metrics_var_nocycle": m_nocycle,
        "u_var": u_fwd,
        "u_bwd": u_bwd,
        "cycle_err": cycle_err,
        "valid_var": valid_var,
        "fib_var": fib_var,
        "rlk_var": rlk_var,
        "metrics_var": m_var,
    }


def _trace_streamline_ribbon_guide(
    streamer: OpenScrollZarrStreamer,
    umbilicus: UmbilicusCurve,
    zs_w: float,
    ys_w: float,
    xs_w: float,
    z_coords_w: np.ndarray,
    s_offsets_w: np.ndarray,
    is_seed: int,
    step_tan_w: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a C^inf-smooth Streamline-Guided Intrinsic Ribbon `(gamma_y, gamma_x, ny_xy, nx_xy)` of shape `(Nz, Ns)`.

    Unlike a rigid circle `r = const` (which exits compressed 2:1 elliptical scrolls such as PHercParis4
    within a few millimeters), this integrates the macroscopic 2D CT structure-tensor wrap tangent `t_xy`
    along arc `s` and 3D axial wrap tilt along `z`, keeping the target papyrus sheet centered inside a
    compact `Hr = 64`-voxel normal band across `45-55 mm x 20-26 mm` (`8-14 cm^2`)!
    """
    Z_lim, Y_lim, X_lim = streamer.shape
    Nz = len(z_coords_w)
    Ns = len(s_offsets_w)

    # Use coarse OME-Zarr pyramid sibling (`+2` or `+3` levels) if available for sub-second macroscopic tangent field
    pyr_s = streamer
    ps = (1.0, 1.0, 1.0)
    if max(Y_lim, X_lim) > 1024:
        cur_src = streamer.remote_url if streamer.is_remote_primary else (str(streamer.local_dir) if streamer.local_dir else "")
        parts = cur_src.rstrip("/").rsplit("/", 1)
        if len(parts) == 2 and parts[1].isdigit():
            base_zarr, cur_lv = parts[0], int(parts[1])
            for cand_lv in (cur_lv + 2, cur_lv + 1):
                try:
                    cand_src = f"{base_zarr}/{cand_lv}"
                    cand_s3 = f"{streamer.remote_url.rsplit('/', 1)[0]}/{cand_lv}" if streamer.remote_url else None
                    cand_cache = (streamer.cache_dir.parent / f"{streamer.cache_dir.name}_lv{cand_lv}") if streamer.cache_dir else None
                    cs = OpenScrollZarrStreamer(
                        cand_src,
                        s3_fallback_url=cand_s3,
                        cache_dir=cand_cache,
                        max_workers=streamer.max_workers,
                    )
                    if max(cs.shape[1], cs.shape[2]) >= 192:
                        pyr_s = cs
                        ps = (
                            float(Z_lim) / float(cs.shape[0]),
                            float(Y_lim) / float(cs.shape[1]),
                            float(X_lim) / float(cs.shape[2]),
                        )
                        break
                except Exception:
                    continue

    # 1. Track seed spine `(y_sp(z), x_sp(z))` across `Kz = 7` axial knots using 3D CT structure tensor
    Kz = min(7, max(3, Nz // 24 + 2))
    z_knots = np.linspace(float(z_coords_w[0]), float(z_coords_w[-1]), Kz, dtype=np.float64)
    k_seed = int(np.argmin(np.abs(z_knots - float(zs_w))))
    y_sp = np.full(Kz, float(ys_w), dtype=np.float64)
    x_sp = np.full(Kz, float(xs_w), dtype=np.float64)

    def _local_axial_drift(z_mid: float, ym: float, xm: float) -> Tuple[float, float]:
        zp = int(np.clip(round(z_mid / ps[0]), 4, pyr_s.shape[0] - 5))
        yp = int(np.clip(round(ym / ps[1]), 16, pyr_s.shape[1] - 17))
        xp = int(np.clip(round(xm / ps[2]), 16, pyr_s.shape[2] - 17))
        hw = min(24, pyr_s.shape[1] // 4, pyr_s.shape[2] // 4)
        hz = min(8, pyr_s.shape[0] // 4)
        sub = gaussian_filter(
            pyr_s.read_box(max(0, zp - hz), min(pyr_s.shape[0], zp + hz), max(0, yp - hw), min(pyr_s.shape[1], yp + hw), max(0, xp - hw), min(pyr_s.shape[2], xp + hw)).astype(np.float32),
            sigma=1.5,
        )
        if sub.size < 64 or float((sub > 12).mean()) < 0.2:
            return 0.0, 0.0
        gz, gy, gx = np.gradient(sub)
        # Convert gradient to working-voxel units
        gz /= ps[0]
        gy /= ps[1]
        gx /= ps[2]
        J = np.array([
            [np.mean(gz * gz), np.mean(gz * gy), np.mean(gz * gx)],
            [np.mean(gz * gy), np.mean(gy * gy), np.mean(gy * gx)],
            [np.mean(gz * gx), np.mean(gy * gx), np.mean(gx * gx)],
        ], dtype=np.float64)
        _, vecs = np.linalg.eigh(J)
        nz, ny, nx = vecs[:, 2]
        denom = ny * ny + nx * nx
        if denom < 0.08:
            return 0.0, 0.0
        return float(np.clip(-nz * ny / denom, -0.55, 0.55)), float(np.clip(-nz * nx / denom, -0.55, 0.55))

    for k in range(k_seed + 1, Kz):
        dz_w = z_knots[k] - z_knots[k - 1]
        dy_z, dx_z = _local_axial_drift(0.5 * (z_knots[k] + z_knots[k - 1]), y_sp[k - 1], x_sp[k - 1])
        y_sp[k] = np.clip(y_sp[k - 1] + dy_z * dz_w, 8.0, float(Y_lim - 9))
        x_sp[k] = np.clip(x_sp[k - 1] + dx_z * dz_w, 8.0, float(X_lim - 9))
    for k in range(k_seed - 1, -1, -1):
        dz_w = z_knots[k] - z_knots[k + 1]
        dy_z, dx_z = _local_axial_drift(0.5 * (z_knots[k] + z_knots[k + 1]), y_sp[k + 1], x_sp[k + 1])
        y_sp[k] = np.clip(y_sp[k + 1] + dy_z * dz_w, 8.0, float(Y_lim - 9))
        x_sp[k] = np.clip(x_sp[k + 1] + dx_z * dz_w, 8.0, float(X_lim - 9))

    # 2. At each axial knot `z_knots[k]`, integrate RK2 2D wrap-tangent streamline along `s`
    half_arc_w = float(np.max(np.abs(s_offsets_w))) + 64.0
    gam_y_k = np.zeros((Kz, Ns), dtype=np.float64)
    gam_x_k = np.zeros((Kz, Ns), dtype=np.float64)

    for k in range(Kz):
        zk = float(z_knots[k])
        yc_k_arr, xc_k_arr = umbilicus.eval_yx(zk)
        yc_k, xc_k = float(yc_k_arr), float(xc_k_arr)

        # Read local XY window on `pyr_s` covering `y_sp[k] +- half_arc_w`, `x_sp[k] +- half_arc_w`
        wy0 = max(0, int(math.floor((y_sp[k] - half_arc_w) / ps[1])))
        wy1 = min(pyr_s.shape[1], int(math.ceil((y_sp[k] + half_arc_w) / ps[1])))
        wx0 = max(0, int(math.floor((x_sp[k] - half_arc_w) / ps[2])))
        wx1 = min(pyr_s.shape[2], int(math.ceil((x_sp[k] + half_arc_w) / ps[2])))
        zp_k = int(np.clip(round(zk / ps[0]), 0, pyr_s.shape[0] - 1))
        slab = pyr_s.read_box(zp_k, min(pyr_s.shape[0], zp_k + 2), wy0, wy1, wx0, wx1).astype(np.float32).mean(axis=0)

        # Downsample further if `pyr_s == streamer` (`ps == 1`) so structure tensor runs on `< 400 x 400` in `< 10 ms`!
        ds = 4 if max(slab.shape) > 512 else 1
        sl_sub = gaussian_filter(slab[::ds, ::ds], sigma=max(1.0, 2.5 / (ps[1] * ds)))
        gy, gx = np.gradient(sl_sub)
        sig_int = max(2.2, 14.0 / (ps[1] * ds))
        j_yy = gaussian_filter(gy * gy, sigma=sig_int)
        j_xx = gaussian_filter(gx * gx, sigma=sig_int)
        j_yx = gaussian_filter(gy * gx, sigma=sig_int)

        # Closed-form 2x2 minor eigenvector (macroscopic wrap tangent perpendicular to dominant gradient!)
        diff = j_yy - j_xx
        rad = np.hypot(diff, 2.0 * j_yx)
        # Dominant normal angle `0.5 * atan2(2 * j_yx, j_yy - j_xx)` -> tangent is `(-nx, ny)`
        ang_n = 0.5 * np.arctan2(2.0 * j_yx, diff)
        ny_g = np.cos(ang_n)
        nx_g = np.sin(ang_n)
        ty_g = nx_g
        tx_g = -ny_g

        # Orient tangent consistently counterclockwise around umbilicus `(yc_k, xc_k)` & blend in empty air
        hh, ww = sl_sub.shape
        yy_g = (wy0 + (np.arange(hh, dtype=np.float64) + 0.5) * ds) * ps[1]
        xx_g = (wx0 + (np.arange(ww, dtype=np.float64) + 0.5) * ds) * ps[2]
        dy_u = yy_g[:, None] - yc_k
        dx_u = xx_g[None, :] - xc_k
        ru = np.maximum(np.hypot(dy_u, dx_u), 16.0)
        circ_ty = dx_u / ru
        circ_tx = -dy_u / ru

        dot_ccw = ty_g * circ_ty + tx_g * circ_tx
        sgn_ccw = np.where(dot_ccw < 0.0, -1.0, 1.0)
        ty_g *= sgn_ccw
        tx_g *= sgn_ccw

        fg_w = np.clip((sl_sub - 14.0) / 24.0, 0.0, 1.0) * np.clip(rad / (np.percentile(rad, 65.0) + 1e-5), 0.0, 1.0)
        ty_mix = fg_w * ty_g + (1.0 - fg_w) * circ_ty
        tx_mix = fg_w * tx_g + (1.0 - fg_w) * circ_tx
        tn = np.maximum(np.hypot(ty_mix, tx_mix), 1e-6)
        ty_mix = gaussian_filter(ty_mix / tn, sigma=1.5)
        tx_mix = gaussian_filter(tx_mix / tn, sigma=1.5)
        tn2 = np.maximum(np.hypot(ty_mix, tx_mix), 1e-6)
        ty_mix /= tn2
        tx_mix /= tn2

        def _vel(yv: float, xv: float) -> Tuple[float, float]:
            ly = (yv / ps[1] - wy0) / ds - 0.5
            lx = (xv / ps[2] - wx0) / ds - 0.5
            if 0.0 <= ly <= hh - 1.001 and 0.0 <= lx <= ww - 1.001:
                iy, ix = int(ly), int(lx)
                fy, fx = ly - iy, lx - ix
                vy = (1 - fy) * ((1 - fx) * ty_mix[iy, ix] + fx * ty_mix[iy, ix + 1]) + fy * ((1 - fx) * ty_mix[iy + 1, ix] + fx * ty_mix[iy + 1, ix + 1])
                vx = (1 - fy) * ((1 - fx) * tx_mix[iy, ix] + fx * tx_mix[iy, ix + 1]) + fy * ((1 - fx) * tx_mix[iy + 1, ix] + fx * tx_mix[iy + 1, ix + 1])
                nrm = max(math.hypot(vy, vx), 1e-6)
                return vy / nrm, vx / nrm
            rr = max(math.hypot(yv - yc_k, xv - xc_k), 16.0)
            return (xv - xc_k) / rr, -(yv - yc_k) / rr

        gam_y_k[k, is_seed] = y_sp[k]
        gam_x_k[k, is_seed] = x_sp[k]
        for si in range(is_seed + 1, Ns):
            yc_p, xc_p = gam_y_k[k, si - 1], gam_x_k[k, si - 1]
            vy1, vx1 = _vel(yc_p, xc_p)
            vy2, vx2 = _vel(yc_p + 0.5 * step_tan_w * vy1, xc_p + 0.5 * step_tan_w * vx1)
            gam_y_k[k, si] = yc_p + step_tan_w * vy2
            gam_x_k[k, si] = xc_p + step_tan_w * vx2
        for si in range(is_seed - 1, -1, -1):
            yc_p, xc_p = gam_y_k[k, si + 1], gam_x_k[k, si + 1]
            vy1, vx1 = _vel(yc_p, xc_p)
            vy2, vx2 = _vel(yc_p - 0.5 * step_tan_w * vy1, xc_p - 0.5 * step_tan_w * vx1)
            gam_y_k[k, si] = yc_p - step_tan_w * vy2
            gam_x_k[k, si] = xc_p - step_tan_w * vx2

    # Interpolate `(Kz, Ns)` smoothly onto `(Nz, Ns)` and apply gentle C^inf ribbon smoothing
    gam_y = np.empty((Nz, Ns), dtype=np.float32)
    gam_x = np.empty((Nz, Ns), dtype=np.float32)
    for si in range(Ns):
        gam_y[:, si] = np.interp(z_coords_w, z_knots, gam_y_k[:, si])
        gam_x[:, si] = np.interp(z_coords_w, z_knots, gam_x_k[:, si])
    gam_y = gaussian_filter(gam_y, sigma=(2.0, 4.0)).astype(np.float32)
    gam_x = gaussian_filter(gam_x, sigma=(2.0, 4.0)).astype(np.float32)
    # Pin exact seed at `(iz_seed, is_seed)` so ribbon center passes strictly through `(ys_w, xs_w)`
    iz_s = int(np.argmin(np.abs(z_coords_w - float(zs_w))))
    gam_y += float(ys_w) - float(gam_y[iz_s, is_seed])
    gam_x += float(xs_w) - float(gam_x[iz_s, is_seed])

    dgy = np.gradient(gam_y, axis=1)
    dgx = np.gradient(gam_x, axis=1)
    dn = np.maximum(np.hypot(dgy, dgx), 1e-6)
    # Outward unit normal in XY (`perpendicular to tangent (dgy, dgx)`)
    ny_xy = (-dgx / dn).astype(np.float32)
    nx_xy = (dgy / dn).astype(np.float32)
    yc_all, xc_all = umbilicus.eval_yx(z_coords_w)
    dot_out = float(((gam_y - yc_all[:, None]) * ny_xy + (gam_x - xc_all[:, None]) * nx_xy).mean())
    if dot_out < 0.0:
        ny_xy = -ny_xy
        nx_xy = -nx_xy
    return gam_y, gam_x, ny_xy, nx_xy

@dataclass
class LargeSheetTraceConfig:
    arc_mm: float = 44.0                 # Physical arc width (e.g., 44 mm = 4.4 cm)
    axial_mm: float = 22.0               # Physical axial Z height (e.g., 22 mm = 2.2 cm -> 9.68 cm^2!)
    radial_band_vox: int = 96            # Radial band thickness in working Zarr voxels (~0.92 mm)
    coord_divisor: float = 4.0           # Working Zarr voxel / output `.tifxyz` voxel ratio (4.0 for L2 -> L0)
    output_voxel_size_um: float = 2.4    # Voxel size of output `.tifxyz` coordinate frame (e.g., 2.4 um L0)
    tifxyz_step_out_vx: float = 20.0     # VC3D quadmesh pitch in output voxels (20 -> scale=[0.05, 0.05])
    opt_steps: int = 90
    lr: float = 0.12


@dataclass
class LargeSheetTraceResult:
    x_out: np.ndarray                    # (H_tif, W_tif) float32 in output `.tifxyz` coordinates
    y_out: np.ndarray
    z_out: np.ndarray
    valid_out: np.ndarray                # (H_tif, W_tif) bool
    cycle_err_out: np.ndarray            # (H_tif, W_tif) float32 (in working voxels)
    ridge_lock_out: np.ndarray           # (H_tif, W_tif) float32
    fiber_var: np.ndarray                # (Nz, Ns) float32 unwrapped CT papyrus fiber (2D Variational)
    fiber_greedy: np.ndarray             # (Nz, Ns) float32 unwrapped CT (1D Greedy)
    fiber_base: np.ndarray               # (Nz, Ns) float32 unwrapped CT (Intensity Baseline)
    valid_solver: np.ndarray             # (Nz, Ns) bool
    cycle_err_solver: np.ndarray         # (Nz, Ns) float32
    ct_mid_xy: np.ndarray                # (Hr, Ns) float32 mid-Z polar XY cross-section
    rp_mid_xy: np.ndarray                # (Hr, Ns) float32 mid-Z surface_m7 cross-section
    ct_mid_zr: np.ndarray                # (Nz, Hr) float32 mid-S axial ZR cross-section
    u_traces_mid_xy: Dict[str, np.ndarray]
    u_traces_mid_zr: Dict[str, np.ndarray]
    metrics_comparison: Dict[str, Any]
    fiber_growpatch: Optional[np.ndarray] = None
    valid_growpatch: Optional[np.ndarray] = None
    seed_zrs_solver: Optional[Tuple[int, float, int]] = None
    ablation_sheets_work: Optional[Dict[str, Dict[str, np.ndarray]]] = None


def auto_pick_cylindrical_seed(
    streamer: OpenScrollZarrStreamer,
    m7_predictor: SurfaceM7PurePredictor,
    umbilicus: UmbilicusCurve,
    z_center_w: int,
    preferred_theta_deg: float = 35.0,
    preferred_radius_frac: float = 0.58,
) -> Tuple[int, float, float]:
    """Automatically locate a crisp single-wrap papyrus crest `(z_seed_w, y_seed_w, x_seed_w)` along a radial ray."""
    Z, Y, X = streamer.shape
    zc = int(np.clip(z_center_w, 64, Z - 65))
    yc, xc = umbilicus.eval_yx(float(zc))
    yc_f, xc_f = float(yc), float(xc)

    # Probe 4 candidate angles around `preferred_theta_deg` to pick the highest-contrast layered papyrus sector
    best_seed: Optional[Tuple[int, float, float]] = None
    best_score = -1e9
    min_yx = float(min(Y, X))
    max_r_vol = 0.42 * min_yx
    min_r_vol = min(140.0, 0.24 * min_yx)
    xy_margin = min(96.0, 0.14 * min_yx)
    box_hw = min(64, max(16, int(min(Z, Y, X) // 4)))

    for d_ang in (0.0, 55.0, -55.0, 120.0, -120.0, 180.0):
        th = math.radians(preferred_theta_deg + d_ang)
        r_probe = float(np.clip(preferred_radius_frac * max_r_vol, min_r_vol, max_r_vol))
        yp = yc_f + r_probe * math.sin(th)
        xp = xc_f + r_probe * math.cos(th)
        if not (xy_margin <= yp <= Y - 1.0 - xy_margin and xy_margin <= xp <= X - 1.0 - xy_margin):
            continue
        oz = int(np.clip(zc - box_hw, 0, max(0, Z - 2 * box_hw)))
        oy = int(np.clip(round(yp) - box_hw, 0, max(0, Y - 2 * box_hw)))
        ox = int(np.clip(round(xp) - box_hw, 0, max(0, X - 2 * box_hw)))
        ct_b = streamer.read_box(oz, oz + 2 * box_hw, oy, oy + 2 * box_hw, ox, ox + 2 * box_hw)
        if float((ct_b > 18).mean()) < 0.25:
            continue
        rp_b = m7_predictor.predict_block(ct_b)
        q0, q1 = box_hw - box_hw // 4, box_hw + box_hw // 4
        sub = rp_b[q0:q1, q0:q1, q0:q1]
        crest = float(sub.max())
        density = float((sub > 0.30).mean())
        score = crest + 1.5 * density
        if score > best_score and crest > 0.22:
            best_score = score
            iz, iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
            best_seed = (oz + q0 + int(iz), float(oy + q0 + int(iy)), float(ox + q0 + int(ix)))

    if best_seed is not None:
        return best_seed
    # Fallback geometric center
    th = math.radians(preferred_theta_deg)
    r_fb = min(220.0, 0.30 * min_yx)
    return (zc, yc_f + r_fb * math.sin(th), xc_f + r_fb * math.cos(th))


def trace_large_sheet_from_seed(
    streamer: OpenScrollZarrStreamer,
    m7_predictor: SurfaceM7PurePredictor,
    cfg: LargeSheetTraceConfig,
    device: torch.device,
    umbilicus: Optional[UmbilicusCurve] = None,
    seed_zyx_out: Optional[Tuple[float, float, float]] = None,
    auto_z_center_work: Optional[int] = None,
    preferred_theta_deg: float = 35.0,
) -> LargeSheetTraceResult:
    """Unwrap a continuous `6-15 cm^2` single papyrus sheet in Polar-Cylindrical `(Z, R, S)` coordinates."""
    t0 = time.time()
    work_vox_um = float(cfg.output_voxel_size_um) * float(cfg.coord_divisor)
    Z_lim, Y_lim, X_lim = streamer.shape

    if seed_zyx_out is not None:
        zs_w = int(np.clip(round(float(seed_zyx_out[0]) / cfg.coord_divisor), 16, Z_lim - 17))
        ys_w = float(seed_zyx_out[1]) / cfg.coord_divisor
        xs_w = float(seed_zyx_out[2]) / cfg.coord_divisor
    else:
        zc_est = int(auto_z_center_work) if auto_z_center_work is not None else (Z_lim // 2)
        if umbilicus is None:
            half_z_est = int(round((cfg.axial_mm * 1000.0 / work_vox_um) * 0.5))
            umbilicus = estimate_umbilicus_from_ct(
                streamer, z_lo=max(8, zc_est - half_z_est), z_hi=min(Z_lim - 9, zc_est + half_z_est)
            )
        zs_w, ys_w, xs_w = auto_pick_cylindrical_seed(
            streamer, m7_predictor, umbilicus, z_center_w=zc_est, preferred_theta_deg=preferred_theta_deg
        )

    if umbilicus is None:
        half_z_est = int(round((cfg.axial_mm * 1000.0 / work_vox_um) * 0.5))
        umbilicus = estimate_umbilicus_from_ct(
            streamer, z_lo=max(8, zs_w - half_z_est), z_hi=min(Z_lim - 9, zs_w + half_z_est)
        )

    yc0_arr, xc0_arr = umbilicus.eval_yx(float(zs_w))
    yc0, xc0 = float(yc0_arr), float(xc0_arr)
    r0 = max(min(80.0, 0.18 * float(min(Y_lim, X_lim))), math.hypot(ys_w - yc0, xs_w - xc0))

    # Solve at `2x` finer tangential grid (`step_tan_w = tif_step_w / 2`, e.g., 2.5 work vox) with FULL
    # `1.0`-voxel radial normal resolution (`Hr = 64`) inside the Streamline-Guided Intrinsic Ribbon Frame!
    tif_step_w = float(cfg.tifxyz_step_out_vx) / float(cfg.coord_divisor)
    subsample_to_tif = 2 if tif_step_w >= 4.0 else 1
    step_tan_w = max(1.0, tif_step_w / float(subsample_to_tif))

    axial_span_w = (float(cfg.axial_mm) * 1000.0) / work_vox_um
    arc_span_w = (float(cfg.arc_mm) * 1000.0) / work_vox_um

    half_nz = max(16, int(round(0.5 * axial_span_w / step_tan_w)))
    half_ns = max(24, int(round(0.5 * arc_span_w / step_tan_w)))

    z_start_w = max(4.0, float(zs_w) - half_nz * step_tan_w)
    z_end_w = min(float(Z_lim - 5), float(zs_w) + half_nz * step_tan_w)
    Nz = max(16, int(round((z_end_w - z_start_w) / step_tan_w)) + 1)
    Ns = 2 * half_ns + 1
    Hr = min(int(cfg.radial_band_vox), 64) if int(cfg.radial_band_vox) >= 64 else int(cfg.radial_band_vox)

    z_coords_w = z_start_w + np.arange(Nz, dtype=np.float32) * float(step_tan_w)
    iz_seed = int(np.argmin(np.abs(z_coords_w - float(zs_w))))
    is_seed = half_ns
    u_seed_nom = 0.5 * float(Hr - 1)
    s_offsets_w = (np.arange(Ns, dtype=np.float32) - float(is_seed)) * float(step_tan_w)

    gam_y, gam_x, ny_xy, nx_xy = _trace_streamline_ribbon_guide(
        streamer=streamer,
        umbilicus=umbilicus,
        zs_w=float(zs_w),
        ys_w=float(ys_w),
        xs_w=float(xs_w),
        z_coords_w=z_coords_w,
        s_offsets_w=s_offsets_w,
        is_seed=is_seed,
        step_tan_w=step_tan_w,
    )
    u_offsets = np.arange(Hr, dtype=np.float32) - float(u_seed_nom)         # (Hr,)
    field = BandSparseM7Field(streamer=streamer, m7_predictor=m7_predictor, block_size=256, stride=208)
    yc_all_z, xc_all_z = umbilicus.eval_yx(z_coords_w)

    # 2-Pass Coarse-to-Fine `surface_m7` Predictor-Corrector Ribbon Re-Centering (`+-138` work-vox capture!)
    # Reuses cached `256^3` M7 blocks in `field.block_cache` (`0` duplicate M7 forward passes!).
    if min(Y_lim, X_lim) >= 256 and max(Nz, Ns) >= 360:
        for hr_c, u_step_c, kz_t, ks_t in ((144, 1.20, 97, 177), (96, 1.00, 129, 241)):
            iz_c = np.unique(np.append(np.linspace(0, Nz - 1, min(Nz, kz_t)).round().astype(np.int32), iz_seed))
            is_c = np.unique(np.append(np.linspace(0, Ns - 1, min(Ns, ks_t)).round().astype(np.int32), is_seed))
            kz0 = int(np.searchsorted(iz_c, iz_seed))
            ks0 = int(np.searchsorted(is_c, is_seed))
            u_c_nom = 0.5 * float(hr_c - 1)
            u_c_off = (np.arange(hr_c, dtype=np.float32) - u_c_nom) * float(u_step_c)

            gy_sub = gam_y[np.ix_(iz_c, is_c)]
            gx_sub = gam_x[np.ix_(iz_c, is_c)]
            ny_sub = ny_xy[np.ix_(iz_c, is_c)]
            nx_sub = nx_xy[np.ix_(iz_c, is_c)]
            qz_c = np.broadcast_to(z_coords_w[iz_c][:, None, None], (len(iz_c), hr_c, len(is_c)))
            qy_c = gy_sub[:, None, :] + u_c_off[None, :, None] * ny_sub[:, None, :]
            qx_c = gx_sub[:, None, :] + u_c_off[None, :, None] * nx_sub[:, None, :]

            ct_c, rp_c, _ = field.sample_points_ct_and_m7(qz_c, qy_c, qx_c, compute_normals=False)
            dw_w = estimate_inter_wrap_spacing_vox(rp_c, default_vox=8.5, sample_step=float(u_step_c))
            dw_idx = max(4.0, float(dw_w) / float(u_step_c))

            sr_c = max(2, int(round(0.45 * dw_idx)))
            ui0 = int(round(u_c_nom))
            prof_c = rp_c[kz0, max(1, ui0 - sr_c) : min(hr_c - 1, ui0 + sr_c + 1), ks0]
            u0_c = float(max(1, ui0 - sr_c) + int(np.argmax(prof_c)))

            dz_step_idx = max(1.0, float(np.median(np.diff(z_coords_w[iz_c]))) / float(u_step_c))
            ds_step_idx = max(1.0, float(np.median(np.diff(s_offsets_w[is_c]))) / float(u_step_c))
            sol_c = _solve_coupled_2d_slab(
                ct_slab=ct_c,
                rp_slab=rp_c,
                seed_zrs=(kz0, u0_c, ks0),
                d_wrap=dw_idx,
                step_z_vox=dz_step_idx,
                step_s_vox=ds_step_idx,
                device=device,
                opt_steps=45,
                lr=0.12,
                compute_reverse=False,
            )
            du_c_w = gaussian_filter((sol_c["u_var"] - u_c_nom) * float(u_step_c), sigma=(1.2, 1.8))
            # 2D separable linear interpolation from `(iz_c, is_c)` back onto `(Nz, Ns)`
            tmp_z = np.empty((Nz, len(is_c)), dtype=np.float32)
            z_all_i = np.arange(Nz, dtype=np.float64)
            s_all_i = np.arange(Ns, dtype=np.float64)
            for j in range(len(is_c)):
                tmp_z[:, j] = np.interp(z_all_i, iz_c.astype(np.float64), du_c_w[:, j])
            du_full = np.empty((Nz, Ns), dtype=np.float32)
            for i in range(Nz):
                du_full[i, :] = np.interp(s_all_i, is_c.astype(np.float64), tmp_z[i, :])
            du_full = gaussian_filter(du_full, sigma=(2.0, 3.0)).astype(np.float32)

            gam_y = (gam_y + du_full * ny_xy).astype(np.float32)
            gam_x = (gam_x + du_full * nx_xy).astype(np.float32)
            dgy = np.gradient(gam_y, axis=1)
            dgx = np.gradient(gam_x, axis=1)
            dn = np.maximum(np.hypot(dgy, dgx), 1e-6)
            ny_xy = (-dgx / dn).astype(np.float32)
            nx_xy = (dgy / dn).astype(np.float32)
            if float(((gam_y - yc_all_z[:, None]) * ny_xy + (gam_x - xc_all_z[:, None]) * nx_xy).mean()) < 0.0:
                ny_xy = -ny_xy
                nx_xy = -nx_xy

    # Build `(Nz, Hr, Ns)` query coordinates along the M7-Recentered Intrinsic Sheet Ribbon
    qz = np.broadcast_to(z_coords_w[:, None, None], (Nz, Hr, Ns))
    qy = gam_y[:, None, :] + u_offsets[None, :, None] * ny_xy[:, None, :]
    qx = gam_x[:, None, :] + u_offsets[None, :, None] * nx_xy[:, None, :]

    ct_slab, rp_slab, _ = field.sample_points_ct_and_m7(qz, qy, qx, compute_normals=False)
    t_m7 = time.time() - t0

    d_wrap = estimate_inter_wrap_spacing_vox(rp_slab, default_vox=8.5, sample_step=1.0)

    # Sub-voxel refine radial seed `u_seed` within `+-0.45 * d_wrap` around `u_seed_nom`
    sr_seed = max(2, int(round(0.45 * d_wrap)))
    u0_i = int(round(u_seed_nom))
    prof_seed = rp_slab[iz_seed, max(1, u0_i - sr_seed) : min(Hr - 1, u0_i + sr_seed + 1), is_seed]
    u_peak = max(1, u0_i - sr_seed) + int(np.argmax(prof_seed))
    u_seed = float(u_peak)
    if 1 <= u_peak < Hr - 1:
        pm, p0, pp = float(rp_slab[iz_seed, u_peak - 1, is_seed]), float(rp_slab[iz_seed, u_peak, is_seed]), float(rp_slab[iz_seed, u_peak + 1, is_seed])
        den = pm - 2.0 * p0 + pp
        if den < -1e-5:
            u_seed += float(np.clip(0.5 * (pm - pp) / den, -0.45, 0.45))

    t_s0 = time.time()
    solved = _solve_coupled_2d_slab(
        ct_slab=ct_slab,
        rp_slab=rp_slab,
        seed_zrs=(iz_seed, u_seed, is_seed),
        d_wrap=d_wrap,
        step_z_vox=step_tan_w,
        step_s_vox=step_tan_w,
        device=device,
        opt_steps=cfg.opt_steps,
        lr=cfg.lr,
    )
    t_solve = time.time() - t_s0

    # Map `(iz, u_var[iz, is], is)` back to 3D `(X, Y, Z)` in OUTPUT `.tifxyz` coordinate frame (`* coord_divisor`)!
    u_sub = solved["u_var"][::subsample_to_tif, ::subsample_to_tif]
    v_sub = solved["valid_var"][::subsample_to_tif, ::subsample_to_tif]
    cyc_sub = solved["cycle_err"][::subsample_to_tif, ::subsample_to_tif]
    rlk_sub = solved["rlk_var"][::subsample_to_tif, ::subsample_to_tif]

    z_sub_w = z_coords_w[::subsample_to_tif][:, None]
    gy_sub = gam_y[::subsample_to_tif, ::subsample_to_tif]
    gx_sub = gam_x[::subsample_to_tif, ::subsample_to_tif]
    ny_sub = ny_xy[::subsample_to_tif, ::subsample_to_tif]
    nx_sub = nx_xy[::subsample_to_tif, ::subsample_to_tif]
    du_sub = u_sub - float(u_seed_nom)

    y_sub_w = gy_sub + du_sub * ny_sub
    x_sub_w = gx_sub + du_sub * nx_sub
    z_grid_w = np.broadcast_to(z_sub_w, u_sub.shape)

    in_zarr_box = (
        (x_sub_w >= 1.0)
        & (x_sub_w <= float(X_lim - 2))
        & (y_sub_w >= 1.0)
        & (y_sub_w <= float(Y_lim - 2))
        & (z_grid_w > 0.5)
        & (z_grid_w <= float(Z_lim - 2))
    )
    valid_out = v_sub & in_zarr_box

    cdiv = float(cfg.coord_divisor)
    x_out = (x_sub_w * cdiv).astype(np.float32)
    y_out = (y_sub_w * cdiv).astype(np.float32)
    z_out = (z_grid_w * cdiv).astype(np.float32)

    area_vx2 = compute_quadmesh_area_vx2(x_out, y_out, z_out, valid_out)
    area_cm2 = area_vx2 * ((float(cfg.output_voxel_size_um) * 1e-3) ** 2) / 100.0

    du_b = solved["u_base"][::subsample_to_tif, ::subsample_to_tif] - float(u_seed_nom)
    area_box_cm2 = compute_quadmesh_area_vx2(
        (gx_sub + du_b * nx_sub) * cdiv,
        (gy_sub + du_b * ny_sub) * cdiv,
        z_out,
        in_zarr_box,
    ) * ((float(cfg.output_voxel_size_um) * 1e-3) ** 2) / 100.0

    umb_src_clean = (
        umbilicus.source
        if (umbilicus.source.startswith("auto_") or umbilicus.source.startswith("s3://") or umbilicus.source.startswith("http"))
        else umbilicus.source.rsplit("/", 1)[-1]
    )
    metrics_comp = {
        "corridor_nominal_cm2": round(float(cfg.arc_mm * cfg.axial_mm) / 100.0, 3),
        "corridor_box_cm2": round(float(area_box_cm2), 3),
        "unwrapped_valid_area_cm2": round(float(area_cm2), 3),
        "solver_grid_shape": [int(Nz), int(Hr), int(Ns)],
        "tifxyz_grid_shape": [int(x_out.shape[0]), int(x_out.shape[1])],
        "tifxyz_scale": [round(1.0 / float(cfg.tifxyz_step_out_vx), 6), round(1.0 / float(cfg.tifxyz_step_out_vx), 6)],
        "sparse_m7_blocks_evaluated": int(field.num_blocks_evaluated),
        "zarr_chunks_fetched": int(field.num_zarr_chunks_fetched),
        "umbilicus_source": umb_src_clean,
        "seed_zyx_work": [int(zs_w), round(float(ys_w), 2), round(float(xs_w), 2)],
        "seed_radius_mm": round(float(r0 * work_vox_um * 1e-3), 3),
        "wall_m7_sec": round(float(t_m7), 2),
        "wall_solver_sec": round(float(t_solve), 2),
        "wall_total_sec": round(float(time.time() - t0), 2),
        "intensity_baseline": solved["metrics_base"],
        "greedy_1d_snap": solved["metrics_greedy"],
        "wavefront_growpatch_py": solved["metrics_growpatch"],
        "wavefront_growpatch": solved["metrics_growpatch"],
        "variational_2d_nocycle": solved["metrics_var_nocycle"],
        "variational_2d_cycle": solved["metrics_var"],
    }

    def _lift_method_work_zyx(u_full: np.ndarray, val_full: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
        us = u_full[::subsample_to_tif, ::subsample_to_tif]
        dus = us - float(u_seed_nom)
        yw = (gy_sub + dus * ny_sub).astype(np.float32)
        xw = (gx_sub + dus * nx_sub).astype(np.float32)
        zw = z_grid_w.astype(np.float32)
        ib = (xw >= 1.0) & (xw <= float(X_lim - 2)) & (yw >= 1.0) & (yw <= float(Y_lim - 2)) & (zw > 0.5) & (zw <= float(Z_lim - 2))
        if val_full is not None:
            vm_s = val_full[::subsample_to_tif, ::subsample_to_tif] & ib
        else:
            vm_s = (solved["fib_base"][::subsample_to_tif, ::subsample_to_tif] >= 8.0) & ib
        return {"z_w": zw, "y_w": yw, "x_w": xw, "valid": vm_s}

    ablation_3d = {
        "intensity_baseline": _lift_method_work_zyx(solved["u_base"], None),
        "greedy_1d_snap": _lift_method_work_zyx(solved["u_greedy"], None),
        "wavefront_growpatch_py": _lift_method_work_zyx(solved["u_growpatch"], solved["valid_growpatch"]),
        "variational_2d_nocycle": _lift_method_work_zyx(solved["u_var"], solved["valid_nocycle"]),
        "variational_2d_cycle": _lift_method_work_zyx(solved["u_var"], solved["valid_var"]),
    }

    return LargeSheetTraceResult(
        x_out=x_out,
        y_out=y_out,
        z_out=z_out,
        valid_out=valid_out,
        cycle_err_out=cyc_sub,
        ridge_lock_out=rlk_sub,
        fiber_var=solved["fib_var"],
        fiber_greedy=solved["fib_greedy"],
        fiber_base=solved["fib_base"],
        valid_solver=solved["valid_var"],
        cycle_err_solver=solved["cycle_err"],
        ct_mid_xy=ct_slab[iz_seed],
        rp_mid_xy=rp_slab[iz_seed],
        ct_mid_zr=ct_slab[:, :, is_seed],
        u_traces_mid_xy={
            "baseline": solved["u_base"][iz_seed],
            "greedy_1d": solved["u_greedy"][iz_seed],
            "growpatch": solved["u_growpatch"][iz_seed],
            "growpatch_valid": solved["valid_growpatch"][iz_seed],
            "variational_2d": solved["u_var"][iz_seed],
            "variational_bwd": solved["u_bwd"][iz_seed],
            "bwd_cycle": solved["u_bwd"][iz_seed],
            "valid": solved["valid_var"][iz_seed],
        },
        u_traces_mid_zr={
            "baseline": solved["u_base"][:, is_seed],
            "greedy_1d": solved["u_greedy"][:, is_seed],
            "growpatch": solved["u_growpatch"][:, is_seed],
            "growpatch_valid": solved["valid_growpatch"][:, is_seed],
            "variational_2d": solved["u_var"][:, is_seed],
            "variational_bwd": solved["u_bwd"][:, is_seed],
            "bwd_cycle": solved["u_bwd"][:, is_seed],
            "valid": solved["valid_var"][:, is_seed],
        },
        metrics_comparison=metrics_comp,
        fiber_growpatch=solved["fib_growpatch"],
        valid_growpatch=solved["valid_growpatch"],
        seed_zrs_solver=(int(iz_seed), float(u_seed), int(is_seed)),
        ablation_sheets_work=ablation_3d,
    )


# ---------------------------------------------------------------------------
# Mode 2: VC3D `.tifxyz` Sub-Voxel Label Snapping & Sheet-Switch Seam Audit
# ---------------------------------------------------------------------------

@dataclass
class TifxyzSnapAuditConfig:
    coord_divisor: float = 4.0           # Working Zarr voxel / `.tifxyz` coordinate ratio (4.0 for L2 -> L0)
    output_voxel_size_um: float = 2.4
    ray_half_span_work_vox: float = 13.0 # Normal search half-width in working voxels (+-13 L2 = +-52 L0 = +-125 um)
    ray_step_work_vox: float = 0.5       # Sub-voxel ray sampling step (`53` samples along normal)
    max_snap_wrap_frac: float = 0.44     # Single-sheet trust region for label snapping (`<= 0.44 * d_wrap`)
    opt_steps: int = 80
    lr: float = 0.08
    roi_max_rows: int = 960              # Default window cap (~10-15 cm^2 at step=20 L0 vox); set 0 for full mesh
    roi_max_cols: int = 1280
    use_weingarten_curvature: bool = True  # Include exact `delta * d_i(n_mesh)` Weingarten second-fundamental-form term


@dataclass
class TifxyzSnapAuditResult:
    in_surface_crop: TifxyzSurface
    x_snapped: np.ndarray
    y_snapped: np.ndarray
    z_snapped: np.ndarray
    valid_snapped: np.ndarray
    delta_snap_work_vox: np.ndarray      # (R, C) float32 normal displacement applied (in working voxels)
    delta_free_sheet_vox: np.ndarray     # (R, C) float32 unconstrained geodesic true-sheet trace
    switch_seam_score: np.ndarray        # (R, C) float32 sheet-switch anomaly score (`> 0.55` = switched/seam)
    ridge_before: np.ndarray
    ridge_after: np.ndarray
    fiber_before: np.ndarray
    fiber_after: np.ndarray
    ct_ray_mid_row: np.ndarray           # (K_ray, C) float32 normal cross-section along central row
    rp_ray_mid_row: np.ndarray           # (K_ray, C) float32 surface_m7 cross-section along central row
    ray_offsets_work_vox: np.ndarray     # (K_ray,) float32
    metrics: Dict[str, Any]


def _fill_invalid_nearest(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if np.all(valid) or not np.any(valid):
        return arr.copy()
    _, idx = distance_transform_edt(~valid, return_indices=True)
    return arr[idx[0], idx[1]]


def compute_smooth_quadmesh_normals(
    xw: np.ndarray,
    yw: np.ndarray,
    zw: np.ndarray,
    valid: np.ndarray,
    smooth_sigma: float = 1.6,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth consistently oriented unit normals `n_zyx(3, R, C)` and tangent vectors `tr_zyx, tc_zyx`."""
    xf = gaussian_filter(_fill_invalid_nearest(xw, valid), sigma=smooth_sigma)
    yf = gaussian_filter(_fill_invalid_nearest(yw, valid), sigma=smooth_sigma)
    zf = gaussian_filter(_fill_invalid_nearest(zw, valid), sigma=smooth_sigma)
    pts = np.stack([zf, yf, xf], axis=0).astype(np.float32)  # (3, R, C) in (Z, Y, X) order!

    tr = np.gradient(pts, axis=1)  # d p / d r
    tc = np.gradient(pts, axis=2)  # d p / d c
    # Cross product in (Z, Y, X)
    nz = tr[1] * tc[2] - tr[2] * tc[1]
    ny = tr[2] * tc[0] - tr[0] * tc[2]
    nx = tr[0] * tc[1] - tr[1] * tc[0]
    n_zyx = np.stack([nz, ny, nx], axis=0)
    norm = np.linalg.norm(n_zyx, axis=0, keepdims=True)
    n_zyx = n_zyx / np.maximum(norm, 1e-6)

    # Orient outward relative to mesh centroid in XY so `n` never flips across segments
    if np.any(valid):
        cy_m = float(yf[valid].mean())
        cx_m = float(xf[valid].mean())
        dot_out = float(((yf[valid] - cy_m) * n_zyx[1, valid] + (xf[valid] - cx_m) * n_zyx[2, valid]).mean())
        if dot_out < 0.0:
            n_zyx = -n_zyx
    return n_zyx.astype(np.float32), tr.astype(np.float32), tc.astype(np.float32)


def crop_tifxyz_high_density_roi(surf: TifxyzSurface, max_rows: int, max_cols: int) -> Tuple[TifxyzSurface, Tuple[int, int, int, int]]:
    """Select the densest valid `(r0:r1, c0:c1)` window of `surf` when `max_rows/max_cols > 0`."""
    H, W = surf.shape
    if (max_rows <= 0 or H <= max_rows) and (max_cols <= 0 or W <= max_cols):
        return surf, (0, H, 0, W)
    rh = min(H, max_rows) if max_rows > 0 else H
    cw = min(W, max_cols) if max_cols > 0 else W

    # Integral-image box sum to find the `(rh, cw)` window with maximum valid vertices
    ii = np.pad(surf.valid_mask.astype(np.int64), ((1, 0), (1, 0)), mode="constant").cumsum(0).cumsum(1)
    r_cands = np.linspace(0, H - rh, min(25, H - rh + 1), dtype=np.int32)
    c_cands = np.linspace(0, W - cw, min(25, W - cw + 1), dtype=np.int32)
    best_sum = -1
    r0_b, c0_b = 0, 0
    for r0 in r_cands:
        for c0 in c_cands:
            s = int(ii[r0 + rh, c0 + cw] - ii[r0, c0 + cw] - ii[r0 + rh, c0] + ii[r0, c0])
            if s > best_sum:
                best_sum = s
                r0_b, c0_b = int(r0), int(c0)

    r1_b, c1_b = r0_b + rh, c0_b + cw
    sub_extra = {k: v[r0_b:r1_b, c0_b:c1_b].copy() for k, v in surf.extra_channels.items()}
    sub_meta = dict(surf.meta)
    sub_meta["cropped_uv_bbox"] = [r0_b, r1_b, c0_b, c1_b]
    return (
        TifxyzSurface(
            x=surf.x[r0_b:r1_b, c0_b:c1_b].copy(),
            y=surf.y[r0_b:r1_b, c0_b:c1_b].copy(),
            z=surf.z[r0_b:r1_b, c0_b:c1_b].copy(),
            valid_mask=surf.valid_mask[r0_b:r1_b, c0_b:c1_b].copy(),
            meta=sub_meta,
            extra_channels=sub_extra,
        ),
        (r0_b, r1_b, c0_b, c1_b),
    )


def snap_and_audit_tifxyz(
    surf_in: TifxyzSurface,
    streamer: OpenScrollZarrStreamer,
    m7_predictor: SurfaceM7PurePredictor,
    cfg: TifxyzSnapAuditConfig,
    device: torch.device,
) -> TifxyzSnapAuditResult:
    """Refine an existing VC3D `.tifxyz` surface to sub-voxel `surface_m7` crests and audit sheet-switch seams."""
    if device.type == "mps":
        # PyTorch Metal MPS currently lacks `aten::grid_sampler_3d_backward`; run the lightweight 2D snap optimizer on CPU
        # while 3D `surface_m7` nnU-Net inference runs natively on Metal MPS.
        device = torch.device("cpu")
    t0 = time.time()
    surf, uv_box = crop_tifxyz_high_density_roi(surf_in, cfg.roi_max_rows, cfg.roi_max_cols)
    R, C = surf.shape
    cdiv = float(cfg.coord_divisor)
    Z_lim, Y_lim, X_lim = streamer.shape

    xw = surf.x / cdiv
    yw = surf.y / cdiv
    zw = surf.z / cdiv
    in_vol = (
        surf.valid_mask
        & (xw >= 2.0)
        & (xw <= float(X_lim - 3))
        & (yw >= 2.0)
        & (yw <= float(Y_lim - 3))
        & (zw >= 2.0)
        & (zw <= float(Z_lim - 3))
    )
    if int(in_vol.sum()) < 64:
        raise ValueError("Input .tifxyz has fewer than 64 valid vertices inside the target OME-Zarr volume.")

    n_zyx, tr_zyx, tc_zyx = compute_smooth_quadmesh_normals(xw, yw, zw, in_vol)

    # Normal ray offsets `d in [-span, +span]` in working voxels
    n_steps_half = max(6, int(round(cfg.ray_half_span_work_vox / cfg.ray_step_work_vox)))
    ray_d = (np.arange(-n_steps_half, n_steps_half + 1, dtype=np.float32) * float(cfg.ray_step_work_vox))
    K = len(ray_d)
    k_zero = n_steps_half

    # Build `(R, K, C)` query points ONLY for valid vertices (invalid vertices stay at centroid to avoid extra blocks)
    zc_f = float(zw[in_vol].mean())
    yc_f = float(yw[in_vol].mean())
    xc_f = float(xw[in_vol].mean())
    zw_safe = np.where(in_vol, zw, zc_f).astype(np.float32)
    yw_safe = np.where(in_vol, yw, yc_f).astype(np.float32)
    xw_safe = np.where(in_vol, xw, xc_f).astype(np.float32)

    qz = zw_safe[:, None, :] + ray_d[None, :, None] * n_zyx[0, :, None, :]
    qy = yw_safe[:, None, :] + ray_d[None, :, None] * n_zyx[1, :, None, :]
    qx = xw_safe[:, None, :] + ray_d[None, :, None] * n_zyx[2, :, None, :]

    field = BandSparseM7Field(streamer=streamer, m7_predictor=m7_predictor, block_size=256, stride=208)
    ct_ray, rp_ray, n3_zyx = field.sample_points_ct_and_m7(qz, qy, qx, compute_normals=True)

    d_wrap = estimate_inter_wrap_spacing_vox(rp_ray, default_vox=8.5, sample_step=cfg.ray_step_work_vox)

    # Exact Weingarten curvature-coupled slope estimation on `q(r, k, c) = p(r, c) + delta_k * n_mesh(r, c)`:
    #   d_i delta = - [n_CT(q) . (d_i p + delta_k * d_i n_mesh)] / [n_CT(q) . n_mesh]
    step_c_w, step_r_w = [v / cdiv for v in surf.step_col_row_vx]
    max_cov_r = max(4.5, 1.65 * float(step_r_w))
    max_cov_c = max(4.5, 1.65 * float(step_c_w))

    dn_dr_zyx = np.gradient(n_zyx, axis=1).astype(np.float32)
    dn_dc_zyx = np.gradient(n_zyx, axis=2).astype(np.float32)
    w_curv = 1.0 if bool(cfg.use_weingarten_curvature) else 0.0

    if n3_zyx is not None and np.any(np.abs(n3_zyx) > 1e-5):
        dq_dr = tr_zyx[:, :, None, :] + (w_curv * ray_d[None, None, :, None]) * dn_dr_zyx[:, :, None, :]
        dq_dc = tc_zyx[:, :, None, :] + (w_curv * ray_d[None, None, :, None]) * dn_dc_zyx[:, :, None, :]
        dot_nn = (n3_zyx * n_zyx[:, :, None, :]).sum(axis=0)  # (R, K, C), invariant under n_CT -> -n_CT
        abs_cos = np.abs(dot_nn)
        denom = np.where(dot_nn >= 0.0, np.maximum(dot_nn, 0.28), np.minimum(dot_nn, -0.28))
        # Smooth grazing-angle attenuation when `|n_CT . n_mesh|` approaches 0
        w_grazing = np.clip((abs_cos - 0.18) / 0.24, 0.0, 1.0).astype(np.float32)
        fg_k = ((ct_ray > 10.0) | (rp_ray > 0.06)).astype(np.float32)
        num_r = (n3_zyx * dq_dr).sum(axis=0)
        num_c = (n3_zyx * dq_dc).sum(axis=0)
        sr_cov = (np.clip(-num_r / denom, -max_cov_r, max_cov_r) * w_grazing * fg_k).astype(np.float32)
        sc_cov = (np.clip(-num_c / denom, -max_cov_c, max_cov_c) * w_grazing * fg_k).astype(np.float32)
    else:
        ct_ray_t = torch.from_numpy(ct_ray.astype(np.float32)).to(device)
        rp_ray_t = torch.from_numpy(rp_ray.astype(np.float32)).to(device)
        n3_rkc, conf_rkc = compute_pure_geom_normals_and_conf(ct_ray_t, rp_ray_t, mix=0.74)
        sg_k = torch.where(n3_rkc[1] < 0.0, -1.0, 1.0)
        nk = (n3_rkc[1] * sg_k).clamp_min(0.28)
        gate_k = (conf_rkc > 0.012).float()
        sr_low = (-n3_rkc[0] * sg_k / nk * float(cfg.ray_step_work_vox)).clamp(-max_cov_r, max_cov_r) * gate_k
        sc_low = (-n3_rkc[2] * sg_k / nk * float(cfg.ray_step_work_vox)).clamp(-max_cov_c, max_cov_c) * gate_k
        sr_cov = F.interpolate(sr_low[None, None], size=(R, K, C), mode="trilinear", align_corners=False)[0, 0].cpu().numpy().astype(np.float32)
        sc_cov = F.interpolate(sc_low[None, None], size=(R, K, C), mode="trilinear", align_corners=False)[0, 0].cpu().numpy().astype(np.float32)

    # Normalized per-column raw X-ray CT papyrus material response (`[p12, p98]` -> `[0, 1]`, 100% M7-independent!)
    ct_lo = np.percentile(ct_ray, 12.0, axis=1, keepdims=True)
    ct_hi = np.maximum(ct_lo + 8.0, np.percentile(ct_ray, 98.0, axis=1, keepdims=True))
    ct_norm_ray = np.clip((gaussian_filter(ct_ray, sigma=(0.4, 0.8, 0.4)) - ct_lo) / (ct_hi - ct_lo), 0.0, 1.0).astype(np.float32)

    # Initial single-wrap crest estimate `delta_init` within `|d| <= max_snap_wrap_frac * d_wrap`
    max_snap_d = float(cfg.max_snap_wrap_frac) * float(d_wrap)
    in_trust = (np.abs(ray_d) <= max_snap_d)[None, :, None].astype(np.float32)
    gauss_prior = np.exp(-0.5 * (ray_d / (0.32 * d_wrap)) ** 2)[None, :, None].astype(np.float32)
    joint_crest = (0.88 * rp_ray + 0.12 * ct_norm_ray) * np.clip((ct_norm_ray - 0.08) / 0.18, 0.35, 1.0)
    w_crest = (joint_crest ** 2) * gauss_prior * in_trust
    w_sum = w_crest.sum(axis=1)
    delta_init = np.where(w_sum > 0.02, (w_crest * ray_d[None, :, None]).sum(axis=1) / np.maximum(w_sum, 1e-6), 0.0).astype(np.float32)
    delta_init = np.where(in_vol, delta_init, 0.0)

    # Community Local Baselines on the exact same normal-ray slab (`0` extra Zarr reads):
    #   1) `delta_local_m7` (`kit snap` / `tifxyz_snap` per-vertex local M7 peak snap without 2D Weingarten coupling)
    #   2) `delta_local_ct` (`lasagna-offset-ct-snap` style pure-CT local ridge snap + spatial smoothing within paper)
    from scipy.ndimage import median_filter
    m7_masked = np.where(in_trust > 0.5, rp_ray - 0.015 * ((ray_d[None, :, None] / max(1.0, 0.35 * d_wrap)) ** 2), -1e6)
    k_m7 = np.argmax(m7_masked, axis=1)
    rr_i, cc_i = np.meshgrid(np.arange(R, dtype=np.int32), np.arange(C, dtype=np.int32), indexing="ij")
    km_c = np.clip(k_m7, 1, K - 2)
    pm_m7 = rp_ray[rr_i, km_c - 1, cc_i]
    p0_m7 = rp_ray[rr_i, km_c, cc_i]
    pp_m7 = rp_ray[rr_i, km_c + 1, cc_i]
    den_m7 = pm_m7 - 2.0 * p0_m7 + pp_m7
    sub_m7 = np.where(den_m7 < -1e-5, np.clip(0.5 * (pm_m7 - pp_m7) / np.minimum(den_m7, -1e-5), -0.45, 0.45), 0.0)
    delta_local_m7 = np.where(in_vol & (p0_m7 > 0.05), (k_m7.astype(np.float32) + sub_m7 - float(k_zero)) * float(cfg.ray_step_work_vox), 0.0).astype(np.float32)

    ct_sm_ray = gaussian_filter(ct_ray, sigma=(0.5, 1.0, 0.5))
    ct_masked = np.where(in_trust > 0.5, ct_sm_ray - 2.5 * ((ray_d[None, :, None] / max(1.0, 0.35 * d_wrap)) ** 2), -1e6)
    k_ct = np.argmax(ct_masked, axis=1)
    delta_ct_raw = (k_ct.astype(np.float32) - float(k_zero)) * float(cfg.ray_step_work_vox)
    # `lasagna` `--smooth-within-paper`: smooth toward 5x5 spatial median, clamped to <= 4 output voxels
    med_ct = median_filter(delta_ct_raw, size=5)
    max_lasagna_move = max(1.0, 4.0 / max(1.0, cdiv))
    delta_local_ct = np.where(
        in_vol & (ct_sm_ray[rr_i, k_ct, cc_i] > 14.0),
        delta_ct_raw + np.clip(med_ct - delta_ct_raw, -max_lasagna_move, max_lasagna_move),
        0.0,
    ).astype(np.float32)

    # Confidence-weighted Recto-Preserving On-Lamina Anchor + Crease-Adaptive Bending Weights (`v3.2`):
    rp_peak_trust = np.maximum((rp_ray * in_trust).max(axis=1), 0.12)
    rel_m7_0 = rp_ray[:, k_zero, :] / rp_peak_trust
    w_on_lamina = (
        np.clip((rel_m7_0 - 0.64) / 0.22, 0.0, 1.0)
        * np.clip((ct_norm_ray[:, k_zero, :] - 0.22) / 0.20, 0.0, 1.0)
    ).astype(np.float32)
    delta_init_shrunk = (delta_init * (1.0 - 0.80 * w_on_lamina)).astype(np.float32)

    # Attenuate 2nd-order bending stiffness along sharp input mesh creases so folds are not rounded
    curv_mesh = np.sqrt((dn_dr_zyx ** 2 + dn_dc_zyx ** 2).sum(axis=0)).astype(np.float32)
    w_crease = (1.0 / (1.0 + (curv_mesh / 0.045) ** 2)).astype(np.float32)
    w_crease_t = torch.from_numpy(w_crease).to(device)

    # Optimize 2D smooth coupled sub-voxel `delta_snap(R, C)` on GPU (joint M7 + raw CT papyrus crest + air-gap guard)
    rp_5d = torch.from_numpy(rp_ray).to(device)[None, None]     # (1, 1, R, K, C)
    ct_n_5d = torch.from_numpy(ct_norm_ray).to(device)[None, None]
    sr_5d = torch.from_numpy(sr_cov).to(device)[None, None]
    sc_5d = torch.from_numpy(sc_cov).to(device)[None, None]
    w_dom = torch.from_numpy(in_vol.astype(np.float32)).to(device)
    w_on_t = torch.from_numpy(w_on_lamina).to(device)
    d_anch = torch.from_numpy(delta_init_shrunk).to(device)
    d_var = d_anch.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([d_var], lr=cfg.lr)

    rr_g = torch.linspace(-1.0, 1.0, R, device=device)[:, None].expand(R, C)
    cc_g = torch.linspace(-1.0, 1.0, C, device=device)[None, :].expand(R, C)
    span_d = float(ray_d[-1])

    with torch.enable_grad():
        for _ in range(cfg.opt_steps):
            opt.zero_grad()
            dn = torch.clamp(d_var / max(span_d, 1e-4), -1.0, 1.0)
            grid = torch.stack([cc_g, dn, rr_g], dim=-1)[None, None]
            r_at = F.grid_sample(rp_5d, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]
            ct_at = F.grid_sample(ct_n_5d, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]
            sr_at = F.grid_sample(sr_5d, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]
            sc_at = F.grid_sample(sc_5d, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, 0]

            e_ridge = (
                -1.75 * (w_dom * r_at).mean()
                - 0.25 * (w_dom * ct_at).mean()
                + 0.35 * (w_dom * F.relu(0.16 - ct_at) ** 2).mean()
            )
            dd_dr = d_var[1:, :] - d_var[:-1, :]
            dd_dc = d_var[:, 1:] - d_var[:, :-1]
            wr = 0.5 * (w_dom[1:, :] + w_dom[:-1, :])
            wc = 0.5 * (w_dom[:, 1:] + w_dom[:, :-1])
            e_cov = 0.90 * (
                (wr * ((dd_dr - 0.5 * (sr_at[1:, :] + sr_at[:-1, :])) / max(1.0, float(step_r_w))) ** 2).mean()
                + (wc * ((dd_dc - 0.5 * (sc_at[:, 1:] + sc_at[:, :-1])) / max(1.0, float(step_c_w))) ** 2).mean()
            )
            d2_rr = d_var[2:, :] - 2.0 * d_var[1:-1, :] + d_var[:-2, :]
            d2_cc = d_var[:, 2:] - 2.0 * d_var[:, 1:-1] + d_var[:, :-2]
            d2_rc = d_var[1:, 1:] - d_var[1:, :-1] - d_var[:-1, 1:] + d_var[:-1, :-1]
            e_bend = 0.65 * (
                (w_crease_t[1:-1, :] * (d2_rr ** 2)).mean()
                + (w_crease_t[:, 1:-1] * (d2_cc ** 2)).mean()
                + 2.0 * (0.5 * (w_crease_t[1:, 1:] + w_crease_t[:-1, :-1]) * (d2_rc ** 2)).mean()
            )
            e_trust = 3.50 * (w_dom * F.relu(torch.abs(d_var) - max_snap_d) ** 2).mean()
            e_on_lamina = 1.05 * (w_dom * w_on_t * (d_var ** 2)).mean()

            loss = e_ridge + e_cov + e_bend + e_trust + e_on_lamina
            loss.backward()
            opt.step()
            with torch.no_grad():
                d_var.clamp_(-span_d, span_d)

    delta_snap = (d_var.detach().cpu().numpy() * in_vol.astype(np.float32)).astype(np.float32)

    # Sheet-Switch Seam Audit (`Open Problem #4`):
    #   Integrate covariant true-sheet displacement `d_free` from central reference vertex `(r_ref, c_ref)`
    #   across the entire `(R, C)` mesh in ray-index units `u_k = (delta + span_d) / ray_step`!
    rc_valid = np.argwhere(in_vol)
    dist_center = (rc_valid[:, 0] - R // 2) ** 2 + (rc_valid[:, 1] - C // 2) ** 2
    r_ref, c_ref = [int(v) for v in rc_valid[int(np.argmin(dist_center))]]
    u_ref = float(k_zero) + float(delta_snap[r_ref, c_ref]) / float(cfg.ray_step_work_vox)

    # Sweep 2D covariant slopes `(sr_cov / ray_step, sc_cov / ray_step)` from `(r_ref, c_ref)` WITHOUT the `max_snap_d` clamp!
    u_free = np.full((R, C), u_ref, dtype=np.float32)
    d_wrap_idx = d_wrap / float(cfg.ray_step_work_vox)
    sr_idx = sr_cov / float(cfg.ray_step_work_vox)
    sc_idx = sc_cov / float(cfg.ray_step_work_vox)
    snap_r_i = max(1, int(round(0.28 * d_wrap_idx)))
    r_idx_all = np.arange(R, dtype=np.int32)

    for ri in range(r_ref + 1, R):
        uk = int(np.clip(round(float(u_free[ri - 1, c_ref])), 0, K - 1))
        u_free[ri, c_ref] = np.clip(float(u_free[ri - 1, c_ref]) + float(sr_idx[ri - 1, uk, c_ref]), 0.0, float(K - 1))
    for ri in range(r_ref - 1, -1, -1):
        uk = int(np.clip(round(float(u_free[ri + 1, c_ref])), 0, K - 1))
        u_free[ri, c_ref] = np.clip(float(u_free[ri + 1, c_ref]) - float(sr_idx[ri + 1, uk, c_ref]), 0.0, float(K - 1))

    for c_range in (range(c_ref + 1, C), range(c_ref - 1, -1, -1)):
        dc_sgn = 1 if (len(c_range) > 0 and c_range[0] > c_ref) else -1
        for ci in c_range:
            cp = ci - dc_sgn
            up_c = u_free[:, cp]
            uk_c = np.clip(np.round(up_c).astype(np.int32), 0, K - 1)
            pred_c = np.clip(up_c + float(dc_sgn) * sc_idx[r_idx_all, uk_c, cp], 0.0, float(K - 1))
            # Local narrow ridge lock on the continuously tracked sheet
            ub = np.clip(np.round(pred_c).astype(np.int32), snap_r_i, K - 1 - snap_r_i)
            num = np.zeros(R, dtype=np.float32)
            den = np.zeros(R, dtype=np.float32)
            for du in range(-snap_r_i, snap_r_i + 1):
                uu = ub + du
                rv = rp_ray[r_idx_all, uu, ci]
                w = np.exp(-0.5 * (float(du) / max(1.0, 0.20 * d_wrap_idx)) ** 2) * (rv * rv)
                num += w * uu.astype(np.float32)
                den += w
            u_col = np.where(den > 0.025, 0.60 * pred_c + 0.40 * (num / np.maximum(den, 1e-6)), pred_c)
            u_free[:, ci] = np.clip(gaussian_filter(u_col, sigma=1.1), 0.0, float(K - 1))

    delta_free = ((u_free - float(k_zero)) * float(cfg.ray_step_work_vox)).astype(np.float32)

    # Combine (1) sheet-divergence `|delta_free - delta_snap| / d_wrap` and
    # (2) local covariant tangent-violation `(|n_CT . tr| + |n_CT . tc|) / d_wrap` evaluated on the input mesh!
    cov_viol = (np.abs(sr_cov[:, k_zero, :]) + np.abs(sc_cov[:, k_zero, :])) / max(4.0, float(d_wrap))
    sheet_div = np.abs(delta_free - delta_snap) / max(4.0, float(d_wrap))
    grad_div = np.hypot(np.gradient(delta_free - delta_snap, axis=0), np.gradient(delta_free - delta_snap, axis=1)) / max(4.0, float(d_wrap))
    seam_score = np.clip(0.55 * sheet_div + 0.85 * cov_viol + 1.10 * grad_div, 0.0, 2.5).astype(np.float32) * in_vol.astype(np.float32)

    # Sample Before (`d = 0`) vs After (`d = delta_snap`) `surface_m7` ridge lock and `+-0.5` work-vox CT fiber render!
    ct_5d = torch.from_numpy(ct_ray).to(device)[None, None]

    def _sample_at_delta(d_map: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dt = torch.from_numpy(d_map.astype(np.float32)).to(device)
        dn0 = torch.clamp(dt / max(span_d, 1e-4), -1.0, 1.0)
        g0 = torch.stack([cc_g, dn0, rr_g], dim=-1)[None, None]
        rlk = F.grid_sample(rp_5d, g0, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0, 0]
        fib_acc = torch.zeros((R, C), device=device, dtype=torch.float32)
        for dd in (-0.5, 0.0, 0.5):
            dni = torch.clamp((dt + dd) / max(span_d, 1e-4), -1.0, 1.0)
            gi = torch.stack([cc_g, dni, rr_g], dim=-1)[None, None]
            fib_acc += F.grid_sample(ct_5d, gi, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0, 0] / 3.0
        return rlk.cpu().numpy().astype(np.float32), fib_acc.cpu().numpy().astype(np.float32)

    ridge_before, fiber_before = _sample_at_delta(np.zeros((R, C), dtype=np.float32))
    ridge_local_ct, fiber_local_ct = _sample_at_delta(delta_local_ct)
    ridge_local_m7, fiber_local_m7 = _sample_at_delta(delta_local_m7)
    ridge_after, fiber_after = _sample_at_delta(delta_snap)

    # Update `.tifxyz` coordinates in output coordinate space
    x_new_w = xw + delta_snap * n_zyx[2]
    y_new_w = yw + delta_snap * n_zyx[1]
    z_new_w = zw + delta_snap * n_zyx[0]
    valid_snapped = (
        in_vol
        & (x_new_w >= 0.5)
        & (x_new_w <= float(X_lim - 1.5))
        & (y_new_w >= 0.5)
        & (y_new_w <= float(Y_lim - 1.5))
        & (z_new_w > 0.5)
        & (z_new_w <= float(Z_lim - 1.5))
    )
    x_snapped = np.where(valid_snapped, x_new_w * cdiv, -1.0).astype(np.float32)
    y_snapped = np.where(valid_snapped, y_new_w * cdiv, -1.0).astype(np.float32)
    z_snapped = np.where(valid_snapped, z_new_w * cdiv, -1.0).astype(np.float32)

    area_vx2 = compute_quadmesh_area_vx2(x_snapped, y_snapped, z_snapped, valid_snapped)
    area_cm2 = area_vx2 * ((float(cfg.output_voxel_size_um) * 1e-3) ** 2) / 100.0

    rb_mean = float(ridge_before[valid_snapped].mean())
    ra_mean = float(ridge_after[valid_snapped].mean())
    ct_bef_mean = float(fiber_before[valid_snapped].mean())
    ct_aft_mean = float(fiber_after[valid_snapped].mean())

    def _fiber_sharpness(fib_2d: np.ndarray) -> float:
        lap = np.abs(gaussian_filter(fib_2d, sigma=0.8) - gaussian_filter(fib_2d, sigma=3.0))
        return float(lap[valid_snapped].mean())

    def _normal_roughness(d_2d: np.ndarray) -> float:
        d2r = d_2d[2:, 1:-1] - 2.0 * d_2d[1:-1, 1:-1] + d_2d[:-2, 1:-1]
        d2c = d_2d[1:-1, 2:] - 2.0 * d_2d[1:-1, 1:-1] + d_2d[1:-1, :-2]
        m_in = valid_snapped[1:-1, 1:-1]
        if not np.any(m_in):
            return 0.0
        return float(np.sqrt(np.mean((d2r[m_in] ** 2) + (d2c[m_in] ** 2))))

    # Zebra moire / air-gap dropout fraction: vertices where input mesh dipped off the bright papyrus lamina (`ridge < 0.35`)
    off_lamina_bef = float((ridge_before[valid_snapped] < 0.35).mean())
    off_lamina_ct = float((ridge_local_ct[valid_snapped] < 0.35).mean())
    off_lamina_m7 = float((ridge_local_m7[valid_snapped] < 0.35).mean())
    off_lamina_aft = float((ridge_after[valid_snapped] < 0.35).mean())
    off_lamina_red_pct = 100.0 * (off_lamina_bef - off_lamina_aft) / max(off_lamina_bef, 1e-4)
    work_um = float(cfg.output_voxel_size_um) * cdiv

    metrics = {
        "roi_uv_bbox": list(uv_box),
        "mesh_shape": [int(R), int(C)],
        "valid_area_cm2": round(float(area_cm2), 3),
        "d_wrap_work_vox": round(float(d_wrap), 3),
        "use_weingarten_curvature": bool(cfg.use_weingarten_curvature),
        "mean_ridge_lock_before": round(rb_mean, 4),
        "mean_ridge_lock_local_ct_snap": round(float(ridge_local_ct[valid_snapped].mean()), 4),
        "mean_ridge_lock_local_m7_snap": round(float(ridge_local_m7[valid_snapped].mean()), 4),
        "mean_ridge_lock_after": round(ra_mean, 4),
        "ridge_lock_gain": round(ra_mean - rb_mean, 4),
        "mean_papyrus_ct_before": round(ct_bef_mean, 2),
        "mean_papyrus_ct_local_ct_snap": round(float(fiber_local_ct[valid_snapped].mean()), 2),
        "mean_papyrus_ct_local_m7_snap": round(float(fiber_local_m7[valid_snapped].mean()), 2),
        "mean_papyrus_ct_after": round(ct_aft_mean, 2),
        "fiber_sharpness_before": round(_fiber_sharpness(fiber_before), 3),
        "fiber_sharpness_local_ct_snap": round(_fiber_sharpness(fiber_local_ct), 3),
        "fiber_sharpness_local_m7_snap": round(_fiber_sharpness(fiber_local_m7), 3),
        "fiber_sharpness_after": round(_fiber_sharpness(fiber_after), 3),
        "normal_roughness_local_ct_vox": round(_normal_roughness(delta_local_ct), 4),
        "normal_roughness_local_m7_vox": round(_normal_roughness(delta_local_m7), 4),
        "normal_roughness_ours_vox": round(_normal_roughness(delta_snap), 4),
        "off_lamina_moire_frac_before": round(off_lamina_bef, 4),
        "off_lamina_moire_frac_local_ct_snap": round(off_lamina_ct, 4),
        "off_lamina_moire_frac_local_m7_snap": round(off_lamina_m7, 4),
        "off_lamina_moire_frac_after": round(off_lamina_aft, 4),
        "off_lamina_reduction_pct": round(off_lamina_red_pct, 2),
        "mean_abs_snap_work_vox": round(float(np.abs(delta_snap[valid_snapped]).mean()), 3),
        "mean_abs_snap_um": round(float(np.abs(delta_snap[valid_snapped]).mean() * work_um), 2),
        "p95_abs_snap_um": round(float(np.percentile(np.abs(delta_snap[valid_snapped]), 95.0) * work_um), 2),
        "flagged_switch_vertex_frac": round(float((seam_score[valid_snapped] >= 0.55).mean()), 4),
        "sparse_m7_blocks_evaluated": int(field.num_blocks_evaluated),
        "zarr_chunks_fetched": int(field.num_zarr_chunks_fetched),
        "wall_total_sec": round(float(time.time() - t0), 2),
    }

    surf.extra_channels["delta_local_ct_work_vox"] = delta_local_ct
    surf.extra_channels["delta_local_m7_work_vox"] = delta_local_m7
    surf.extra_channels["fiber_local_ct"] = fiber_local_ct
    surf.extra_channels["fiber_local_m7"] = fiber_local_m7

    r_mid = int(r_ref)
    return TifxyzSnapAuditResult(
        in_surface_crop=surf,
        x_snapped=x_snapped,
        y_snapped=y_snapped,
        z_snapped=z_snapped,
        valid_snapped=valid_snapped,
        delta_snap_work_vox=delta_snap,
        delta_free_sheet_vox=delta_free,
        switch_seam_score=seam_score,
        ridge_before=ridge_before,
        ridge_after=ridge_after,
        fiber_before=fiber_before,
        fiber_after=fiber_after,
        ct_ray_mid_row=ct_ray[r_mid],
        rp_ray_mid_row=rp_ray[r_mid],
        ray_offsets_work_vox=ray_d,
        metrics=metrics,
    )
