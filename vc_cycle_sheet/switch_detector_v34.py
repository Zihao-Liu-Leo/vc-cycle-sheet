"""V3.4 Adaptive-`d_wrap` Continuous-Score Sheet-Switch Detector (`vc-cycle-sheet detect-switches`).

Unifies the SwitchBench-natural V3.4 detector directly into the `vc_cycle_sheet` Python package
and `vc-cycle-sheet detect-switches` CLI subcommand:
  1. Spatially adaptive inter-wrap spacing field `d_wrap(r, c)` (`eliminating false wrap-index
     crossings on multi-turn patches where radial wrap period varies across turns`).
  2. Dimensionless normalized multi-frequency Gabor phase integration `W_tilde(r, c)` in local
     wrap units with plaquette curl regularization.
  3. Inter-lamina trough drop verification + intra-sheet sharp-crease (`kink`) decoupling.
  4. Calibrated continuous confidence score `[0, 1]` export (`{"patch_id": [[x, y, z], ...]}`
     compatible out-of-the-box with `python -m tools.switchbench_kit score` plus full scored
     candidate metadata).

Supports either:
  - Direct streaming from a precomputed `surface-m7` OME-Zarr (`--surface-zarr`), OR
  - On-the-fly `scrollprize/surface_m7_nnunet` (or `'analytic'`) prediction on any raw CT OME-Zarr (`--zarr`).
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, label, map_coordinates
from scipy.sparse.linalg import splu
import torch

from .tifxyz_io import TifxyzSurface, read_vc3d_tifxyz
from .v34_core import estimate_adaptive_dwrap_field
from .variational_core import BandSparseM7Field
from .zarr_stream import OpenScrollZarrStreamer, SurfaceM7PurePredictor

SB_REACH = 48
SB_OFFSETS = np.arange(-SB_REACH, SB_REACH + 1, dtype=np.float32)
SB_NEAR = 30
SB_NEAR_OFFSETS = np.arange(-SB_NEAR, SB_NEAR + 1, dtype=np.float32)
SB_PERIODS = np.array([9.5, 12.0, 14.5, 18.0, 22.5, 28.0], dtype=np.float32)

SWITCH_OPERATING_THRESHOLDS = {
    "ultra-low-fa": 0.9023,
    "matched-fa": 0.8648,
    "balanced": 0.5829,
    "high-recall": 0.3500,
}


def _upsample_valid_quadmesh(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    vm: np.ndarray,
    sub: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    Hc, Wc = x.shape
    Hf, Wf = (Hc - 1) * sub + 1, (Wc - 1) * sub + 1
    xf = np.zeros((Hf, Wf), dtype=np.float32)
    yf = np.zeros((Hf, Wf), dtype=np.float32)
    zf = np.zeros((Hf, Wf), dtype=np.float32)
    vmf = np.zeros((Hf, Wf), dtype=bool)
    xf[::sub, ::sub] = np.where(vm, x, 0.0)
    yf[::sub, ::sub] = np.where(vm, y, 0.0)
    zf[::sub, ::sub] = np.where(vm, z, 0.0)
    vmf[::sub, ::sub] = vm

    cell_ok = vm[:-1, :-1] & vm[1:, :-1] & vm[:-1, 1:] & vm[1:, 1:]
    x00, x10, x01, x11 = x[:-1, :-1], x[1:, :-1], x[:-1, 1:], x[1:, 1:]
    y00, y10, y01, y11 = y[:-1, :-1], y[1:, :-1], y[:-1, 1:], y[1:, 1:]
    z00, z10, z01, z11 = z[:-1, :-1], z[1:, :-1], z[:-1, 1:], z[1:, 1:]
    mx = np.maximum(np.maximum(np.abs(x10 - x00), np.abs(x01 - x00)), np.abs(x11 - x00))
    my = np.maximum(np.maximum(np.abs(y10 - y00), np.abs(y01 - y00)), np.abs(y11 - y00))
    mz = np.maximum(np.maximum(np.abs(z10 - z00), np.abs(z01 - z00)), np.abs(z11 - z00))
    cell_ok &= (mx * mx + my * my + mz * mz) <= (60.0 ** 2)

    for di in range(sub + 1):
        u = float(di) / float(sub)
        for dj in range(sub + 1):
            if di == 0 and dj == 0:
                continue
            v = float(dj) / float(sub)
            w00, w10, w01, w11 = (1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v
            sl_r = slice(di, di + (Hc - 1) * sub, sub)
            sl_c = slice(dj, dj + (Wc - 1) * sub, sub)
            xf[sl_r, sl_c] = np.where(cell_ok, w00 * x00 + w10 * x10 + w01 * x01 + w11 * x11, xf[sl_r, sl_c])
            yf[sl_r, sl_c] = np.where(cell_ok, w00 * y00 + w10 * y10 + w01 * y01 + w11 * y11, yf[sl_r, sl_c])
            zf[sl_r, sl_c] = np.where(cell_ok, w00 * z00 + w10 * z10 + w01 * z01 + w11 * z11, zf[sl_r, sl_c])
            vmf[sl_r, sl_c] |= cell_ok
    return xf, yf, zf, vmf


def _smooth_grid_masked(arr: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    m_f = mask.astype(np.float32)
    den = np.maximum(gaussian_filter(m_f, sigma=sigma, mode="nearest"), 1e-6)
    if arr.ndim == 2:
        return gaussian_filter(np.where(mask, arr, 0.0).astype(np.float32), sigma=sigma, mode="nearest") / den
    out = np.zeros_like(arr, dtype=np.float32)
    for k in range(arr.shape[0]):
        out[k] = gaussian_filter(np.where(mask, arr[k], 0.0).astype(np.float32), sigma=sigma, mode="nearest") / den
    return out


def _compute_smooth_normals_zyx(
    xf: np.ndarray,
    yf: np.ndarray,
    zf: np.ndarray,
    vmf: np.ndarray,
    sigma_steps: float = 1.0,
) -> np.ndarray:
    P = np.stack([zf, yf, xf], axis=0).astype(np.float32)
    Hf, Wf = xf.shape
    tr = np.zeros_like(P)
    tc = np.zeros_like(P)
    mr = np.zeros((Hf, Wf), dtype=bool)
    mc = np.zeros((Hf, Wf), dtype=bool)

    ok_r = vmf[2:, :] & vmf[:-2, :]
    tr[:, 1:-1, :] = np.where(ok_r[None], 0.5 * (P[:, 2:, :] - P[:, :-2, :]), 0.0)
    mr[1:-1, :] = ok_r
    ok_r1 = vmf[1:, :] & vmf[:-1, :]
    for r_src, r_dst in ((0, 0), (-1, -1)):
        use = ok_r1[r_src] & (~mr[r_dst])
        tr[:, r_dst, :] = np.where(use[None], (P[:, 1:, :][:, r_src, :] - P[:, :-1, :][:, r_src, :]), tr[:, r_dst, :])
        mr[r_dst, :] |= use

    ok_c = vmf[:, 2:] & vmf[:, :-2]
    tc[:, :, 1:-1] = np.where(ok_c[None], 0.5 * (P[:, :, 2:] - P[:, :, :-2]), 0.0)
    mc[:, 1:-1] = ok_c
    ok_c1 = vmf[:, 1:] & vmf[:, :-1]
    for c_src, c_dst in ((0, 0), (-1, -1)):
        use = ok_c1[:, c_src] & (~mc[:, c_dst])
        tc[:, :, c_dst] = np.where(use[None], (P[:, :, 1:][:, :, c_src] - P[:, :, :-1][:, :, c_src]), tc[:, :, c_dst])
        mc[:, c_dst] |= use

    tr = _smooth_grid_masked(tr, mr & vmf, sigma=sigma_steps)
    tc = _smooth_grid_masked(tc, mc & vmf, sigma=sigma_steps)
    cr = np.cross(tr.transpose(1, 2, 0), tc.transpose(1, 2, 0)).transpose(2, 0, 1)
    cr = _smooth_grid_masked(cr, vmf, sigma=sigma_steps)
    nrm = np.sqrt((cr * cr).sum(axis=0, keepdims=True)).clip(min=1e-6)
    return (cr / nrm).astype(np.float32)


def _grid_links(mask: np.ndarray, span: int) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.full(mask.shape, -1, dtype=np.int32)
    idx[mask] = np.arange(int(mask.sum()), dtype=np.int32)
    a_list, b_list = [], []
    if mask.shape[0] > span:
        u, v = idx[:-span, :], idx[span:, :]
        ok = (u >= 0) & (v >= 0)
        a_list.append(u[ok])
        b_list.append(v[ok])
    if mask.shape[1] > span:
        u, v = idx[:, :-span], idx[:, span:]
        ok = (u >= 0) & (v >= 0)
        a_list.append(u[ok])
        b_list.append(v[ok])
    if not a_list:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32)
    return np.concatenate(a_list), np.concatenate(b_list)


def _gabor_waves(
    profiles_01: np.ndarray,
    near_offsets: np.ndarray,
    periods: np.ndarray,
    device: torch.device,
    window: float = 11.5,
) -> np.ndarray:
    w = np.exp(-0.5 * (near_offsets / window) ** 2).astype(np.float32)
    basis = np.exp(2j * np.pi * near_offsets[:, None] / periods[None, :])
    basis = (basis - np.average(basis, weights=w, axis=0)) * w[:, None]
    basis = (basis / np.sqrt((w * w).sum())).astype(np.complex64)
    if device.type == "cuda" and len(profiles_01) >= 512:
        with torch.no_grad():
            pt = torch.from_numpy(profiles_01.astype(np.float32)).to(device)
            br = torch.from_numpy(basis.real.astype(np.float32)).to(device)
            bi = torch.from_numpy(basis.imag.astype(np.float32)).to(device)
            return ((pt @ br).cpu().numpy() + 1j * (pt @ bi).cpu().numpy()).astype(np.complex64)
    return (profiles_01.astype(np.float32) @ basis).astype(np.complex64)


def _gabor_steps(
    wave: np.ndarray,
    a: np.ndarray,
    b: np.ndarray,
    periods: np.ndarray,
    max_step: float = 7.5,
    every: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    shifts = np.arange(-max_step, max_step + 0.25 * every, every, dtype=np.float32)
    turn = np.exp(-2j * np.pi * shifts[None, :] / periods[:, None]).astype(np.complex64)
    cross = wave[b] * wave[a].conj()
    energy = np.maximum(np.abs(wave[a]) ** 2, np.abs(wave[b]) ** 2).sum(axis=1) + 1e-7
    match = (cross @ turn).real
    best = match.argmax(axis=1)
    row = np.arange(len(a))
    top = match[row, best]
    inner = np.clip(best, 1, len(shifts) - 2)
    left, mid, right = match[row, inner - 1], match[row, inner], match[row, inner + 1]
    bend = left - 2.0 * mid + right
    fine = np.where((bend < 0.0) & (inner == best), 0.5 * (left - right) / np.where(bend < 0.0, bend, 1.0), 0.0)
    sig = 1.0 - np.exp(-np.minimum(10.0, np.abs(cross).sum(axis=1)))
    step = shifts[best] + every * np.clip(fine, -0.5, 0.5)
    coh = np.clip(np.maximum(top, 0.0) / energy, 0.0, 1.0)
    return step.astype(np.float32), coh.astype(np.float32), sig.astype(np.float32)


def _sample_shifted_profiles(rows_01: np.ndarray, slip: np.ndarray, offsets: np.ndarray, reach: int) -> np.ndarray:
    at = np.clip(offsets[None, :] + slip[:, None] + float(reach), 0.0, float(2 * reach) - 1e-3)
    lo = at.astype(np.int32)
    fr = (at - lo).astype(np.float32)
    idx = np.arange(len(rows_01))[:, None]
    return rows_01[idx, lo] * (1.0 - fr) + rows_01[idx, lo + 1] * fr


def _irls_integrate(
    a: np.ndarray,
    b: np.ndarray,
    step: np.ndarray,
    weight: np.ndarray,
    fixed_w: np.ndarray,
    tol: float = 0.35,
    rounds: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    n_nodes = len(fixed_w)
    if len(a) == 0:
        return np.zeros(n_nodes, dtype=np.float32), np.zeros(0, dtype=np.float32)
    links = np.arange(len(a), dtype=np.int32)
    diff = sparse.csr_matrix(
        (np.tile([-1.0, 1.0], len(a)), (np.repeat(links, 2), np.stack([a, b], axis=-1).ravel())),
        shape=(len(a), n_nodes),
    )
    trust = np.maximum(weight.astype(np.float64), 1e-7)
    val = np.zeros(n_nodes, dtype=np.float64)
    err = np.zeros(len(a), dtype=np.float64)
    for _ in range(rounds):
        w_mat = diff.T @ sparse.diags(trust)
        sys_mat = (w_mat @ diff + sparse.diags(1e-6 + 2.0 * fixed_w.astype(np.float64))).tocsc()
        val = splu(sys_mat, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0, options=dict(SymmetricMode=True)).solve(
            w_mat @ step.astype(np.float64)
        )
        err = step.astype(np.float64) - (val[b] - val[a])
        trust = weight.astype(np.float64) / np.sqrt(1.0 + (err / tol) ** 2)
    return val.astype(np.float32), np.abs(err).astype(np.float32)


def _plaquette_curl_penalty(mask: np.ndarray, a: np.ndarray, b: np.ndarray, step: np.ndarray) -> np.ndarray:
    R, C = mask.shape
    dr_grid = np.zeros((R, C), dtype=np.float32)
    dc_grid = np.zeros((R, C), dtype=np.float32)
    rr, cc = np.nonzero(mask)
    ra, ca, rb, cb = rr[a], cc[a], rr[b], cc[b]
    v1 = (rb == ra + 1) & (cb == ca)
    h1 = (rb == ra) & (cb == ca + 1)
    dr_grid[ra[v1], ca[v1]] = step[v1]
    dc_grid[ra[h1], ca[h1]] = step[h1]
    valid_q = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
    curl_q = np.where(valid_q, np.abs(dr_grid[:-1, :-1] + dc_grid[1:, :-1] - dc_grid[:-1, :-1] - dr_grid[:-1, 1:]), 0.0)
    node_curl = np.zeros((R, C), dtype=np.float32)
    cnt_q = np.zeros((R, C), dtype=np.float32)
    for dr, dc in ((0, 0), (1, 0), (0, 1), (1, 1)):
        node_curl[dr : R - 1 + dr, dc : C - 1 + dc] += curl_q
        cnt_q[dr : R - 1 + dr, dc : C - 1 + dc] += valid_q.astype(np.float32)
    nc_flat = (node_curl / np.maximum(cnt_q, 1.0))[mask]
    return np.exp(-(((0.5 * (nc_flat[a] + nc_flat[b])) / 1.75) ** 2)).astype(np.float32)


def _dedup_xyz_with_scores(
    pts_xyz: np.ndarray,
    scores: np.ndarray,
    meta_list: List[Dict[str, Any]],
    radius_vox: float,
) -> List[Dict[str, Any]]:
    if len(pts_xyz) == 0:
        return []
    order = np.argsort(-scores)
    kept_pts: List[np.ndarray] = []
    kept_items: List[Dict[str, Any]] = []
    r2 = float(radius_vox) ** 2
    for idx in order:
        p = pts_xyz[idx]
        if all(float(np.sum((p - q) ** 2)) > r2 for q in kept_pts):
            kept_pts.append(p)
            item = dict(meta_list[idx])
            item["xyz"] = [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)]
            item["score"] = round(float(scores[idx]), 5)
            kept_items.append(item)
    return kept_items


def _sample_rays_from_surface_zarr(
    surface_streamer: OpenScrollZarrStreamer,
    pts_zyx: np.ndarray,
    nrm_zyx: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    """Chunk-sparse trilinear ray sampler on a precomputed `surface-m7` OME-Zarr (`0..255` -> `[0, 1]`)."""
    N = len(pts_zyx)
    K = len(offsets)
    out = np.zeros((N, K), dtype=np.float32)
    if N == 0:
        return out
    kz, ky, kx = surface_streamer.chunks
    Z_lim, Y_lim, X_lim = surface_streamer.shape
    # Group points into coarse spatial blocks (`256^3`) so memory stays small even on giant patches
    blk = 256
    bz = np.clip((pts_zyx[:, 0] // blk).astype(np.int32), 0, max(0, Z_lim // blk))
    by = np.clip((pts_zyx[:, 1] // blk).astype(np.int32), 0, max(0, Y_lim // blk))
    bx = np.clip((pts_zyx[:, 2] // blk).astype(np.int32), 0, max(0, X_lim // blk))
    keys = bz * 1_000_000 + by * 1_000 + bx
    chunk_cache: Dict[Tuple[int, int, int], np.ndarray] = {}
    reach = float(np.max(np.abs(offsets))) + 3.0

    for uk in np.unique(keys):
        sel = np.where(keys == uk)[0]
        p_sub = pts_zyx[sel]
        n_sub = nrm_zyx[sel]
        z0 = max(0, int(math.floor(float(p_sub[:, 0].min()) - reach)))
        z1 = min(Z_lim, int(math.ceil(float(p_sub[:, 0].max()) + reach)) + 1)
        y0 = max(0, int(math.floor(float(p_sub[:, 1].min()) - reach)))
        y1 = min(Y_lim, int(math.ceil(float(p_sub[:, 1].max()) + reach)) + 1)
        x0 = max(0, int(math.floor(float(p_sub[:, 2].min()) - reach)))
        x1 = min(X_lim, int(math.ceil(float(p_sub[:, 2].max()) + reach)) + 1)
        if z1 <= z0 + 1 or y1 <= y0 + 1 or x1 <= x0 + 1:
            continue
        sub_vol = surface_streamer.read_box(z0, z1, y0, y1, x0, x1, chunk_cache=chunk_cache).astype(np.float32)
        if surface_streamer.dtype == np.uint8 or float(sub_vol.max()) > 1.5:
            sub_vol *= 1.0 / 255.0
        q = p_sub[:, None, :] + n_sub[:, None, :] * offsets[None, :, None]
        coords = np.stack(
            [
                (q[..., 0] - float(z0)).ravel(),
                (q[..., 1] - float(y0)).ravel(),
                (q[..., 2] - float(x0)).ravel(),
            ],
            axis=0,
        )
        vals = map_coordinates(sub_vol, coords, order=1, mode="nearest")
        out[sel] = np.clip(vals.reshape(len(sel), K), 0.0, 1.0)
    return out


def detect_switches_tifxyz_v34(
    surf_or_dir: TifxyzSurface | str | Path,
    *,
    surface_streamer: Optional[OpenScrollZarrStreamer] = None,
    ct_streamer: Optional[OpenScrollZarrStreamer] = None,
    m7_predictor: Optional[SurfaceM7PurePredictor] = None,
    coord_divisor: float = 1.0,
    threshold: float = SWITCH_OPERATING_THRESHOLDS["matched-fa"],
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    """Detect abrupt and gradual sheet-switch transitions on a VC3D `.tifxyz` surface using V3.4.

    Coordinates in `surf_or_dir` are divided by `coord_divisor` to enter the Zarr working frame
    (`coord_divisor=1.0` when `.tifxyz` is already in L2 Zarr frame as in `SwitchBench-natural`,
    or `coord_divisor=4.0` when `.tifxyz` is in L0 2.4 um frame and Zarr is L2 9.6 um).
    Returned `xyz` alarm coordinates are always in the input `.tifxyz` coordinate frame!
    """
    t0 = time.time()
    surf = read_vc3d_tifxyz(surf_or_dir) if isinstance(surf_or_dir, (str, Path)) else surf_or_dir
    cdiv = float(coord_divisor)
    x = (surf.x / cdiv).astype(np.float32)
    y = (surf.y / cdiv).astype(np.float32)
    z = (surf.z / cdiv).astype(np.float32)
    vm = surf.valid_mask.copy()

    ref_streamer = surface_streamer if surface_streamer is not None else ct_streamer
    if ref_streamer is None:
        raise ValueError("Provide either `surface_streamer` (precomputed surface-m7 Zarr) or `ct_streamer` + `m7_predictor`.")
    Z_lim, Y_lim, X_lim = ref_streamer.shape
    vm &= (
        np.isfinite(x)
        & np.isfinite(y)
        & np.isfinite(z)
        & (x >= 3.0)
        & (x <= float(X_lim - 4))
        & (y >= 3.0)
        & (y <= float(Y_lim - 4))
        & (z >= 3.0)
        & (z <= float(Z_lim - 4))
    )

    Hc, Wc = x.shape
    n_valid_c = int(vm.sum())
    if n_valid_c < 16 or Hc < 3 or Wc < 3:
        return {
            "patch_id": surf.segment_uuid,
            "threshold": float(threshold),
            "alarms_xyz": [],
            "candidates": [],
            "valid_coarse_verts": n_valid_c,
            "d_wrap_global_work_vox": 14.5,
            "wall_sec": 0.0,
        }

    sub = 1 if n_valid_c > 75000 else (2 if n_valid_c > 18000 else 4)
    if sub == 1:
        xf, yf, zf, vmf = x.copy(), y.copy(), z.copy(), vm.copy()
    else:
        xf, yf, zf, vmf = _upsample_valid_quadmesh(x, y, z, vm, sub=sub)
    n_valid_f = int(vmf.sum())
    if n_valid_f < 48:
        return {
            "patch_id": surf.segment_uuid,
            "threshold": float(threshold),
            "alarms_xyz": [],
            "candidates": [],
            "valid_coarse_verts": n_valid_c,
            "d_wrap_global_work_vox": 14.5,
            "wall_sec": 0.0,
        }

    nf_zyx = _compute_smooth_normals_zyx(xf, yf, zf, vmf, sigma_steps=1.0)
    nf_wide = _compute_smooth_normals_zyx(xf, yf, zf, vmf, sigma_steps=4.0)
    cos_bend = np.clip((nf_zyx * nf_wide).sum(axis=0), -1.0, 1.0)
    kink_grid = np.sqrt(np.maximum(0.0, 1.0 - cos_bend * cos_bend)).astype(np.float32)

    pts_zyx = np.stack([zf[vmf], yf[vmf], xf[vmf]], axis=1).astype(np.float32)
    nrm_zyx = nf_zyx[:, vmf].T.astype(np.float32)

    if surface_streamer is not None:
        rows_01 = _sample_rays_from_surface_zarr(surface_streamer, pts_zyx, nrm_zyx, SB_OFFSETS)
    else:
        if m7_predictor is None:
            raise ValueError("`m7_predictor` is required when `surface_streamer` is not provided.")
        band = BandSparseM7Field(streamer=ct_streamer, m7_predictor=m7_predictor, block_size=256, stride=208)  # type: ignore[arg-type]
        q_all = pts_zyx[:, None, :] + nrm_zyx[:, None, :] * SB_OFFSETS[None, :, None]
        _, m7_s, _ = band.sample_points_ct_and_m7(
            q_all[..., 0],
            q_all[..., 1],
            q_all[..., 2],
            compute_normals=False,
        )
        rows_01 = np.clip(m7_s.reshape(n_valid_f, len(SB_OFFSETS)), 0.0, 1.0).astype(np.float32)

    dwrap_f_grid, d_wrap_global = estimate_adaptive_dwrap_field(
        rows_01,
        vmf,
        lag_min=7,
        lag_max=24,
        default_vox=14.5,
        smooth_sigma_grid=float(max(6, 18 * sub)),
    )

    k0 = SB_REACH
    p_trace_f = rows_01[:, k0 - 1 : k0 + 2].max(axis=1)

    comp_lbl, n_comp = label(vmf)
    W_tilde_grid = np.full(vmf.shape, np.nan, dtype=np.float32)
    ag_f_grid = np.zeros(vmf.shape, dtype=np.float32)
    mf_f_grid = np.zeros(vmf.shape, dtype=np.float32)
    ptr_f_grid = np.zeros(vmf.shape, dtype=np.float32)
    pset_f_grid = np.zeros(vmf.shape, dtype=np.float32)
    ptr_f_grid[vmf] = p_trace_f

    f_map = np.full(vmf.shape, -1, dtype=np.int32)
    f_map[vmf] = np.arange(n_valid_f, dtype=np.int32)

    pass_sched = (
        ((1,), 0.0, 9.0),
        ((1, 2), 1.0, 8.5),
        ((1, 2, 3), 1.0, 8.0),
        ((1, 2), 0.8, 7.0),
        ((1,), 0.0, 6.0),
    )

    for cid in range(1, n_comp + 1):
        cm = comp_lbl == cid
        nc_pts = int(cm.sum())
        if nc_pts < 32:
            continue
        g_idx = f_map[cm]
        c_rows = rows_01[g_idx]
        c_ptr = p_trace_f[g_idx]
        c_dw = dwrap_f_grid[cm]

        dt_edge = distance_transform_edt(cm)[cm]
        seed_local = int(np.argmax(c_ptr * np.minimum(dt_edge, 10.0)))
        rr_c, cc_c = np.nonzero(cm)
        sr, sc_i = int(rr_c[seed_local]), int(cc_c[seed_local])
        pin_w = np.exp(-0.5 * ((rr_c - sr) ** 2 + (cc_c - sc_i) ** 2) / ((2.5 * sub) ** 2)).astype(np.float32)

        slip_c = np.zeros(nc_pts, dtype=np.float32)
        a_last = b_last = np.zeros(0, dtype=np.int32)
        mt_last = err_last = np.zeros(0, dtype=np.float32)
        for spans, sig_sm, max_st in pass_sched:
            prof_cur = _sample_shifted_profiles(c_rows, slip_c, SB_NEAR_OFFSETS, SB_REACH)
            if sig_sm > 0.0:
                buf = np.zeros((SB_NEAR * 2 + 1,) + cm.shape, dtype=np.float32)
                buf[:, cm] = prof_cur.T
                prof_cur = _smooth_grid_masked(buf, cm, sigma=sig_sm)[:, cm].T
            wv = _gabor_waves(prof_cur, SB_NEAR_OFFSETS, SB_PERIODS, device=device, window=11.5)
            links_acc = []
            for sp in spans:
                a, b = _grid_links(cm, sp)
                if len(a) == 0:
                    continue
                st, mt, sg = _gabor_steps(wv, a, b, SB_PERIODS, max_step=max_st, every=0.5)
                cw = _plaquette_curl_penalty(cm, a, b, st) if sp == 1 else np.ones(len(a), dtype=np.float32)
                wt = ((0.002 + (mt ** 4) * sg) * cw) / math.sqrt(float(sp))
                links_acc.append((a, b, st, wt, mt))
            if not links_acc:
                break
            a_last, b_last, st_last, wt_cat, mt_last = (np.concatenate(x_k) for x_k in zip(*links_acc))
            ds, err_last = _irls_integrate(a_last, b_last, st_last, wt_cat, pin_w, tol=0.40, rounds=6)
            slip_c = np.clip(slip_c + ds, -float(SB_REACH - 8), float(SB_REACH - 8))

        settle_offs = np.linspace(-3.5, 3.5, 15, dtype=np.float32)
        prof_set = _sample_shifted_profiles(c_rows, slip_c, settle_offs, SB_REACH)
        w_prior = np.exp(-0.5 * (settle_offs[None, :] / 2.2) ** 2)
        best_s = (prof_set * w_prior).argmax(axis=1)
        slip_c = slip_c + settle_offs[best_s]
        p_settled = prof_set[np.arange(nc_pts), best_s]

        if len(a_last) > 0:
            dw_edge = np.maximum(0.5 * (c_dw[a_last] + c_dw[b_last]), 6.0)
            step_norm = (slip_c[b_last] - slip_c[a_last]) / dw_edge
            w_tilde_c, _ = _irls_integrate(a_last, b_last, step_norm, np.ones(len(a_last), dtype=np.float32), pin_w, tol=0.08, rounds=3)
            w_tilde_c = w_tilde_c - round(float(w_tilde_c[seed_local]))
        else:
            w_tilde_c = slip_c / np.maximum(c_dw, 6.0)

        deg = np.maximum(1, np.bincount(a_last, minlength=nc_pts) + np.bincount(b_last, minlength=nc_pts))
        ag_c = (np.bincount(a_last, weights=mt_last, minlength=nc_pts) + np.bincount(b_last, weights=mt_last, minlength=nc_pts)) / deg
        mf_c = (np.bincount(a_last, weights=err_last, minlength=nc_pts) + np.bincount(b_last, weights=err_last, minlength=nc_pts)) / deg

        W_tilde_grid[cm] = w_tilde_c
        ag_f_grid[cm] = ag_c
        mf_f_grid[cm] = mf_c
        pset_f_grid[cm] = p_settled

    W_c = W_tilde_grid[::sub, ::sub]
    ag_coarse = ag_f_grid[::sub, ::sub]
    mf_coarse = mf_f_grid[::sub, ::sub]
    ptr_coarse = ptr_f_grid[::sub, ::sub]
    pset_coarse = pset_f_grid[::sub, ::sub]

    ok_c = vm & np.isfinite(W_c)
    W_idx = np.round(W_c).astype(np.int32)
    on_int_wrap = (
        ok_c
        & (ag_coarse >= 0.43)
        & (mf_coarse <= 0.56)
        & (pset_coarse >= 0.25)
        & (np.abs(W_c - W_idx.astype(np.float32)) <= 0.37)
    )

    cand_pts: List[np.ndarray] = []
    cand_scores: List[float] = []
    cand_meta: List[Dict[str, Any]] = []

    if np.any(on_int_wrap):
        struct8 = np.ones((3, 3), dtype=bool)
        plateaus: List[Dict[str, Any]] = []
        for w_val in sorted(set(W_idx[on_int_wrap].tolist())):
            w_mask = on_int_wrap & (W_idx == w_val)
            lbl, n_cc = label(w_mask, structure=struct8)
            for cid in range(1, n_cc + 1):
                pm = lbl == cid
                nv = int(pm.sum())
                if nv < 5:
                    continue
                mean_ag = float(ag_coarse[pm].mean())
                mean_ptr = float(ptr_coarse[pm].mean())
                mean_pset = float(pset_coarse[pm].mean())
                if mean_ag < 0.50 or mean_ptr < 0.23:
                    continue
                pm_f = np.zeros(vmf.shape, dtype=bool)
                rr, cc = np.nonzero(pm)
                pm_f[rr * sub, cc * sub] = True
                pm_f &= vmf
                if not np.any(pm_f):
                    continue
                plateaus.append({
                    "w": int(w_val),
                    "mask_f": pm_f,
                    "med_w": float(np.median(W_c[pm])),
                    "mean_ag": mean_ag,
                    "mean_ptr": mean_ptr,
                    "mean_pset": mean_pset,
                    "mean_mf": float(mf_coarse[pm].mean()),
                    "nv": nv,
                    "dist_f": distance_transform_edt(~pm_f),
                })

        max_bridge_fsteps = 38 * sub
        n_p = len(plateaus)
        for i in range(n_p):
            pa = plateaus[i]
            for j in range(i + 1, n_p):
                pb = plateaus[j]
                if pa["w"] == pb["w"]:
                    continue
                sep_w = abs(pb["med_w"] - pa["med_w"])
                if sep_w < 0.66:
                    continue
                d_sum = pa["dist_f"] + pb["dist_f"]
                valid_bridge = vmf & np.isfinite(W_tilde_grid)
                if not np.any(valid_bridge):
                    continue
                min_bridge = float(d_sum[valid_bridge].min())
                if min_bridge > float(max_bridge_fsteps):
                    continue
                corridor = (
                    valid_bridge
                    & (d_sum <= min_bridge + 14.0)
                    & (pa["dist_f"] <= float(max_bridge_fsteps))
                    & (pb["dist_f"] <= float(max_bridge_fsteps))
                )
                if not np.any(corridor):
                    continue
                w_lo, w_hi = min(pa["w"], pb["w"]), max(pa["w"], pb["w"])
                if w_hi - w_lo >= 2:
                    if any((w_lo < pm["w"] < w_hi) and int(np.sum(pm["mask_f"] & corridor)) >= 2 for pm in plateaus):
                        continue

                w_half = 0.5 * (pa["med_w"] + pb["med_w"])
                diff_h = W_tilde_grid - w_half
                cross_mask = np.zeros(vmf.shape, dtype=bool)
                eh = corridor[:, :-1] & corridor[:, 1:] & ((diff_h[:, :-1] * diff_h[:, 1:]) <= 0.0)
                ev = corridor[:-1, :] & corridor[1:, :] & ((diff_h[:-1, :] * diff_h[1:, :]) <= 0.0)
                if np.any(eh):
                    pick_r = np.abs(diff_h[:, 1:]) < np.abs(diff_h[:, :-1])
                    rr, cc = np.nonzero(eh)
                    cross_mask[rr, cc + pick_r[eh].astype(np.int32)] = True
                if np.any(ev):
                    pick_d = np.abs(diff_h[1:, :]) < np.abs(diff_h[:-1, :])
                    rr, cc = np.nonzero(ev)
                    cross_mask[rr + pick_d[ev].astype(np.int32), cc] = True
                if not np.any(cross_mask):
                    cr, cc = np.nonzero(corridor)
                    best_k = int(np.argmin(np.abs(diff_h[cr, cc])))
                    cross_mask[int(cr[best_k]), int(cc[best_k])] = True

                seam_grp, n_sg = label(binary_dilation(cross_mask, iterations=3) & corridor, structure=struct8)
                plat_ptr = min(pa["mean_ptr"], pb["mean_ptr"])
                plat_ag = min(pa["mean_ag"], pb["mean_ag"])
                plat_mf = max(pa["mean_mf"], pb["mean_mf"])
                min_nv = min(pa["nv"], pb["nv"])
                bridge_mm_steps = min_bridge / float(sub)

                for sg_id in range(1, n_sg + 1):
                    sm = cross_mask & (seam_grp == sg_id)
                    if not np.any(sm):
                        continue
                    sm_band = binary_dilation(sm, iterations=max(1, sub)) & corridor
                    cross_ptr_p20 = float(np.percentile(ptr_f_grid[sm_band], 20.0))
                    cross_pset_med = float(np.median(pset_f_grid[sm_band]))
                    cross_kink = float(np.percentile(kink_grid[sm_band], 80.0))
                    trough_contrast = max(0.0, plat_ptr - cross_ptr_p20)
                    crease_pen = max(0.0, (cross_kink - 0.36) * 1.4) if trough_contrast < 0.08 else 0.0
                    span_pen = max(0.0, (bridge_mm_steps - 20.0) / 22.0)

                    logit = (
                        -3.45
                        + 2.15 * min(sep_w, 1.35)
                        + 2.65 * (plat_ag - 0.45)
                        + 1.55 * min(trough_contrast, 0.45)
                        + 1.15 * min(cross_pset_med, 0.75)
                        + 0.42 * math.log1p(min(min_nv, 120))
                        - 1.30 * plat_mf
                        - span_pen
                        - crease_pen
                    )
                    prob_score = 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, logit))))

                    sr, sc_i = np.nonzero(sm)
                    pts3_out = np.stack([xf[sr, sc_i] * cdiv, yf[sr, sc_i] * cdiv, zf[sr, sc_i] * cdiv], axis=1).astype(np.float64)
                    centroid = pts3_out.mean(axis=0)
                    span_max_work = float(np.sqrt(np.max(np.sum(((pts3_out - centroid[None, :]) / cdiv) ** 2, axis=1))) * 2.0)
                    meta_item = {
                        "sep_wraps": round(sep_w, 3),
                        "min_plateau_verts": int(min_nv),
                        "min_plateau_ag": round(plat_ag, 3),
                        "trough_contrast": round(trough_contrast, 3),
                        "bridge_csteps": round(bridge_mm_steps, 2),
                        "crease_kink": round(cross_kink, 3),
                    }
                    if span_max_work <= 320.0 or len(pts3_out) <= 4:
                        k_med = int(np.argmin(np.sum((pts3_out - centroid[None, :]) ** 2, axis=1)))
                        cand_pts.append(pts3_out[k_med])
                        cand_scores.append(prob_score)
                        cand_meta.append(meta_item)
                    else:
                        d_cent = -np.sum((pts3_out - centroid[None, :]) ** 2, axis=1)
                        order_l = np.argsort(-d_cent)
                        kept_l: List[np.ndarray] = []
                        min_sep2 = (280.0 * cdiv) ** 2
                        for idx_l in order_l:
                            pl = pts3_out[idx_l]
                            if all(float(np.sum((pl - ql) ** 2)) > min_sep2 for ql in kept_l):
                                kept_l.append(pl)
                                cand_pts.append(pl)
                                cand_scores.append(prob_score * 0.96)
                                cand_meta.append(meta_item)

    dedup_items = (
        _dedup_xyz_with_scores(
            np.asarray(cand_pts, dtype=np.float64),
            np.asarray(cand_scores, dtype=np.float64),
            cand_meta,
            radius_vox=185.0 * cdiv,
        )
        if cand_pts
        else []
    )
    alarms_xyz = [c["xyz"] for c in dedup_items if float(c["score"]) >= float(threshold)]
    return {
        "patch_id": str(getattr(surf, "uuid", None) or (Path(surf_or_dir).name if isinstance(surf_or_dir, (str, Path)) else "patch")),
        "threshold": float(threshold),
        "alarms_xyz": alarms_xyz,
        "candidates": dedup_items,
        "valid_coarse_verts": n_valid_c,
        "d_wrap_global_work_vox": round(float(d_wrap_global), 3),
        "wall_sec": round(time.time() - t0, 2),
    }
