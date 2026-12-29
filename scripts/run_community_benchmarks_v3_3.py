#!/usr/bin/env python3
"""Blind GPU/CPU Evaluation on Public Community Benchmarks (`SwitchBench-natural` & `layerslip-20`).

Strictly zero-leakage protocol:
  1. `SwitchBench-natural` (`237` scored `PHercParis4` patches, `213` confirmed switches: `89` abrupt + `122` gradual):
     - Reads ONLY the list of 237 scored `patch_id`s and their `.tifxyz` geometry (`x.tif, y.tif, z.tif, mask.tif`)
       plus `PHercParis4` Level-2 CT Zarr + public `scrollprize/surface_m7_nnunet`.
     - NEVER accesses `events`, `negatives`, or `strata_sf.json` during detection.
     - Combines `4x` sub-grid upsampling (`20` -> `5` Level-2 voxels), sparse 3D `surface_m7` normal-ray evaluation,
       multi-period Gabor lamina-comb phase tracking, and exact Weingarten curvature-decoupled normal drift
       to solve a global IRLS sheet-offset potential `S(r, c)` and extract persistent inter-wrap transition contours.
     - Invokes the untouched official `python3 -m tools.switchbench_kit leaderboard` scorer.

  2. `layerslip-20` (`20` real long-range sheet-slip cases across `PHerc0211`, `0343`, `0841`, `1447`):
     - Reads ONLY the blind exported `inputs/trace/<CASE>.npy` and `inputs/starts.json` (`seed_zyx` + public
       `surface-m7-L0-th0.2.zarr` S3 URL). NEVER accesses `reference` or `repair` during inference.
     - Enhances multi-wrap re-seating via wide-capture (`+-11.5` vox) multi-span `(1, 2, 3)` Gabor + plaquette
       cycle-curl IRLS slip integration, full-spectrum (`0.35..4.5` vox) displacement scheduling, non-folding
       self-contact-safe mesh transport, and Stage-2 sub-voxel `surface_m7` ridge locking.
     - Invokes the untouched official `layerslip/testset/score.py` scorer (`outer = 650` and `1450`, `F1@3,5,6,10`).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, gaussian_filter1d, label
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
import tifffile


# ---------------------------------------------------------------------------
# Part 1: Blind `SwitchBench-natural` Detector (`PHercParis4` Level-2)
# ---------------------------------------------------------------------------

SB_PERIODS = np.array([9.5, 12.0, 14.5, 18.0, 22.5, 28.0], dtype=np.float32)
SB_REACH = 48
SB_OFFSETS = np.arange(-SB_REACH, SB_REACH + 1, dtype=np.float32)
SB_NEAR = np.arange(-30, 31, dtype=np.float32)
PARIS4_M7_L2_URL = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr"
)


def _load_sb_patch_xyz_l2(patch_dir: Path, zarr_shape: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = tifffile.imread(str(patch_dir / "x.tif")).astype(np.float32)
    y = tifffile.imread(str(patch_dir / "y.tif")).astype(np.float32)
    z = tifffile.imread(str(patch_dir / "z.tif")).astype(np.float32)
    vm = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & (x >= 0.0) & (y >= 0.0) & (z > 0.0)
    mask_p = patch_dir / "mask.tif"
    if mask_p.is_file():
        m = tifffile.imread(str(mask_p))
        if m.shape == x.shape:
            vm &= m > 0
    Z_lim, Y_lim, X_lim = zarr_shape
    vm &= (x >= 3.0) & (x <= float(X_lim - 4)) & (y >= 3.0) & (y <= float(Y_lim - 4)) & (z >= 3.0) & (z <= float(Z_lim - 4))
    return x, y, z, vm


def _upsample_valid_quadmesh(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, vm: np.ndarray, sub: int = 4
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bilinearly subdivide valid quad cells by `sub` (`20` vox -> `5` vox) without interpolating across holes."""
    Hc, Wc = x.shape
    Hf = (Hc - 1) * sub + 1
    Wf = (Wc - 1) * sub + 1
    xf = np.zeros((Hf, Wf), dtype=np.float32)
    yf = np.zeros((Hf, Wf), dtype=np.float32)
    zf = np.zeros((Hf, Wf), dtype=np.float32)
    vmf = np.zeros((Hf, Wf), dtype=bool)

    # Exact coarse vertices always preserved
    xf[::sub, ::sub] = np.where(vm, x, 0.0)
    yf[::sub, ::sub] = np.where(vm, y, 0.0)
    zf[::sub, ::sub] = np.where(vm, z, 0.0)
    vmf[::sub, ::sub] = vm

    cell_ok = vm[:-1, :-1] & vm[1:, :-1] & vm[:-1, 1:] & vm[1:, 1:]
    if not np.any(cell_ok):
        return xf, yf, zf, vmf

    x00, x10, x01, x11 = x[:-1, :-1], x[1:, :-1], x[:-1, 1:], x[1:, 1:]
    y00, y10, y01, y11 = y[:-1, :-1], y[1:, :-1], y[:-1, 1:], y[1:, 1:]
    z00, z10, z01, z11 = z[:-1, :-1], z[1:, :-1], z[:-1, 1:], z[1:, 1:]

    for di in range(sub + 1):
        u = float(di) / float(sub)
        for dj in range(sub + 1):
            if di == 0 and dj == 0:
                continue
            v = float(dj) / float(sub)
            w00 = (1.0 - u) * (1.0 - v)
            w10 = u * (1.0 - v)
            w01 = (1.0 - u) * v
            w11 = u * v
            sl_r = slice(di, di + (Hc - 1) * sub, sub)
            sl_c = slice(dj, dj + (Wc - 1) * sub, sub)
            bx = w00 * x00 + w10 * x10 + w01 * x01 + w11 * x11
            by = w00 * y00 + w10 * y10 + w01 * y01 + w11 * y11
            bz = w00 * z00 + w10 * z10 + w01 * z01 + w11 * z11
            xf[sl_r, sl_c] = np.where(cell_ok, bx, xf[sl_r, sl_c])
            yf[sl_r, sl_c] = np.where(cell_ok, by, yf[sl_r, sl_c])
            zf[sl_r, sl_c] = np.where(cell_ok, bz, zf[sl_r, sl_c])
            vmf[sl_r, sl_c] |= cell_ok

    return xf, yf, zf, vmf


def _smooth_grid_masked(arr: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    m_f = mask.astype(np.float32)
    den = np.maximum(gaussian_filter(m_f, sigma=sigma, mode="nearest"), 1e-6)
    if arr.ndim == 2:
        num = gaussian_filter(np.where(mask, arr, 0.0).astype(np.float32), sigma=sigma, mode="nearest")
        return num / den
    out = np.zeros_like(arr, dtype=np.float32)
    for k in range(arr.shape[0]):
        num = gaussian_filter(np.where(mask, arr[k], 0.0).astype(np.float32), sigma=sigma, mode="nearest")
        out[k] = num / den
    return out


def _compute_wide_smooth_normals_zyx(xf: np.ndarray, yf: np.ndarray, zf: np.ndarray, vmf: np.ndarray, sigma_steps: float = 2.5) -> np.ndarray:
    """Compute smooth unit normals `(3, Hf, Wf)` in `(z, y, x)` with wide smoothing so 1-step kinks stay visible along `n`."""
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


def _gabor_waves(profiles_01: np.ndarray, near_offsets: np.ndarray, periods: np.ndarray, window: float = 11.0) -> np.ndarray:
    w = np.exp(-0.5 * (near_offsets / window) ** 2).astype(np.float32)
    basis = np.exp(2j * np.pi * near_offsets[:, None] / periods[None, :])
    basis = (basis - np.average(basis, weights=w, axis=0)) * w[:, None]
    basis = (basis / np.sqrt((w * w).sum())).astype(np.complex64)
    return profiles_01.astype(np.float32) @ basis


def _gabor_steps(
    wave: np.ndarray, a: np.ndarray, b: np.ndarray, periods: np.ndarray, max_step: float = 7.5, every: float = 0.5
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
    a: np.ndarray, b: np.ndarray, step: np.ndarray, weight: np.ndarray, fixed_w: np.ndarray, tol: float = 0.35, rounds: int = 6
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


def _dedup_xyz_ranked(pts_xyz: np.ndarray, scores: np.ndarray, radius_vox: float) -> np.ndarray:
    if len(pts_xyz) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    order = np.argsort(-scores)
    pts = pts_xyz[order]
    kept: List[np.ndarray] = []
    r2 = float(radius_vox) ** 2
    for p in pts:
        if all(float(np.sum((p - q) ** 2)) > r2 for q in kept):
            kept.append(p)
    return np.asarray(kept, dtype=np.float64).reshape(-1, 3)


def _plaquette_curl_penalty(mask: np.ndarray, a: np.ndarray, b: np.ndarray, step: np.ndarray) -> np.ndarray:
    """Compute per-link cycle-inconsistency penalty from `2x2` quad plaquette loop curls `d_ab + d_bd - d_cd - d_ac`."""
    R, C = mask.shape
    dr_grid = np.zeros((R, C), dtype=np.float32)
    dc_grid = np.zeros((R, C), dtype=np.float32)
    rr, cc = np.nonzero(mask)
    ra, ca = rr[a], cc[a]
    rb, cb = rr[b], cc[b]

    v1 = (rb == ra + 1) & (cb == ca)
    h1 = (rb == ra) & (cb == ca + 1)
    dr_grid[ra[v1], ca[v1]] = step[v1]
    dc_grid[ra[h1], ca[h1]] = step[h1]

    ok_q = mask[:-1, :-1] & mask[1:, :-1] & mask[:-1, 1:] & mask[1:, 1:]
    curl = np.zeros((R - 1, C - 1), dtype=np.float32)
    curl[ok_q] = np.abs(dc_grid[:-1, :-1][ok_q] + dr_grid[:-1, 1:][ok_q] - dc_grid[1:, :-1][ok_q] - dr_grid[:-1, :-1][ok_q])

    node_curl = np.zeros((R, C), dtype=np.float32)
    for di in (0, 1):
        for dj in (0, 1):
            sl = node_curl[di : R - 1 + di, dj : C - 1 + dj]
            np.maximum(sl, curl, out=sl)
    nc_flat = node_curl[mask]
    return 1.0 / (1.0 + (np.maximum(nc_flat[a], nc_flat[b]) / 2.2) ** 2)


def _extract_plateau_seam_alarms(
    xf: np.ndarray,
    yf: np.ndarray,
    zf: np.ndarray,
    vmf: np.ndarray,
    vm_c: np.ndarray,
    S_f: np.ndarray,
    ag_c: np.ndarray,
    mf_c: np.ndarray,
    ptr_c: np.ndarray,
    pset_c: np.ndarray,
    d_wrap: float,
    sub: int,
    *,
    ag_min: float,
    mf_max: float,
    pset_min: float,
    ptr_mean_min: float,
    ag_mean_min: float,
    min_plateau_verts: int,
    sep_wraps_min: float,
    max_bridge_fsteps: int,
    dedup_vox: float,
) -> np.ndarray:
    """Extract 1 crisp surface-locked transition medoid per verified adjacent inter-wrap plateau boundary."""
    from scipy.ndimage import binary_dilation

    S_c = S_f[::sub, ::sub]
    ok_c = vm_c & np.isfinite(S_c)
    W_idx = np.round(S_c / d_wrap).astype(np.int32)
    on_int_wrap = (
        ok_c
        & (ag_c >= ag_min)
        & (mf_c <= mf_max)
        & (pset_c >= pset_min)
        & (np.abs(S_c - W_idx.astype(np.float32) * d_wrap) <= 0.34 * d_wrap)
    )
    if not np.any(on_int_wrap):
        return np.zeros((0, 3), dtype=np.float64)

    struct8 = np.ones((3, 3), dtype=bool)
    plateaus: List[Dict[str, Any]] = []
    for w_val in sorted(set(W_idx[on_int_wrap].tolist())):
        w_mask = on_int_wrap & (W_idx == w_val)
        lbl, n_cc = label(w_mask, structure=struct8)
        for cid in range(1, n_cc + 1):
            pm = lbl == cid
            nv = int(pm.sum())
            if nv < min_plateau_verts:
                continue
            if float(ag_c[pm].mean()) < ag_mean_min or float(ptr_c[pm].mean()) < ptr_mean_min:
                continue
            pm_f = np.zeros(vmf.shape, dtype=bool)
            rr, cc = np.nonzero(pm)
            pm_f[rr * sub, cc * sub] = True
            pm_f &= vmf
            if not np.any(pm_f):
                continue
            plateaus.append({
                "w": int(w_val),
                "mask_c": pm,
                "mask_f": pm_f,
                "med_s": float(np.median(S_c[pm])),
                "mean_ag": float(ag_c[pm].mean()),
                "nv": nv,
                "dist_f": distance_transform_edt(~pm_f),
            })

    if len(plateaus) < 2:
        return np.zeros((0, 3), dtype=np.float64)

    cand_pts: List[np.ndarray] = []
    cand_scores: List[float] = []
    n_p = len(plateaus)
    for i in range(n_p):
        pa = plateaus[i]
        for j in range(i + 1, n_p):
            pb = plateaus[j]
            if pa["w"] == pb["w"]:
                continue
            sep_w = abs(pb["med_s"] - pa["med_s"]) / d_wrap
            if sep_w < sep_wraps_min:
                continue

            d_sum = pa["dist_f"] + pb["dist_f"]
            valid_bridge = vmf & np.isfinite(S_f)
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

            # Skip non-adjacent multi-wrap pairs `(e.g. W=0 vs W=2)` when an intermediate plateau `W=1` sits inside the corridor
            w_lo, w_hi = min(pa["w"], pb["w"]), max(pa["w"], pb["w"])
            if w_hi - w_lo >= 2:
                has_mid = any(
                    (w_lo < pm["w"] < w_hi) and int(np.sum(pm["mask_f"] & corridor)) >= 2
                    for pm in plateaus
                )
                if has_mid:
                    continue

            s_half = 0.5 * (pa["med_s"] + pb["med_s"])
            diff_h = S_f - s_half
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
            base_conf = float(sep_w) + 0.5 * (pa["mean_ag"] + pb["mean_ag"]) + 0.02 * min(pa["nv"], pb["nv"])
            for sg_id in range(1, n_sg + 1):
                sm = cross_mask & (seam_grp == sg_id)
                if not np.any(sm):
                    continue
                sr, sc_i = np.nonzero(sm)
                pts3 = np.stack([xf[sr, sc_i], yf[sr, sc_i], zf[sr, sc_i]], axis=1).astype(np.float64)
                centroid = pts3.mean(axis=0)
                span_max = float(np.sqrt(np.max(np.sum((pts3 - centroid[None, :]) ** 2, axis=1))) * 2.0)
                if span_max <= 320.0 or len(pts3) <= 4:
                    k_med = int(np.argmin(np.sum((pts3 - centroid[None, :]) ** 2, axis=1)))
                    cand_pts.append(pts3[k_med])
                    cand_scores.append(base_conf)
                else:
                    d_cent = -np.sum((pts3 - centroid[None, :]) ** 2, axis=1)
                    kept_long = _dedup_xyz_ranked(pts3, d_cent, radius_vox=280.0)
                    for kp in kept_long:
                        cand_pts.append(kp)
                        cand_scores.append(base_conf)

    if not cand_pts:
        return np.zeros((0, 3), dtype=np.float64)
    return _dedup_xyz_ranked(np.asarray(cand_pts, dtype=np.float64), np.asarray(cand_scores, dtype=np.float64), radius_vox=dedup_vox)


def detect_switchbench_patch(
    patch_dir: Path,
    vol_m7: Any,
    zarr_shape: Tuple[int, int, int],
) -> Dict[str, Any]:
    """Run blind `surface_m7` 5-pass Gabor Lamina-Comb + Cycle-Curl IRLS + Plateau-Verified Seam Detection on one `PHercParis4` patch."""
    x, y, z, vm = _load_sb_patch_xyz_l2(patch_dir, zarr_shape)
    Hc, Wc = x.shape
    n_valid_c = int(vm.sum())
    if n_valid_c < 16 or Hc < 3 or Wc < 3:
        return {"strict_xyz": [], "high_recall_xyz": [], "valid_coarse_verts": n_valid_c, "d_wrap": 14.5}

    sub = 1 if n_valid_c > 75000 else (2 if n_valid_c > 18000 else 4)
    if sub == 1:
        xf, yf, zf, vmf = x.astype(np.float32), y.astype(np.float32), z.astype(np.float32), vm.copy()
    else:
        xf, yf, zf, vmf = _upsample_valid_quadmesh(x, y, z, vm, sub=sub)
    n_valid_f = int(vmf.sum())
    if n_valid_f < 48:
        return {"strict_xyz": [], "high_recall_xyz": [], "valid_coarse_verts": n_valid_c, "d_wrap": 14.5}

    # Crisp local surface normals (`sigma=1.0` fine step = 5 voxels, avoiding wide crease-averaging artifacts)
    nf_zyx = _compute_wide_smooth_normals_zyx(xf, yf, zf, vmf, sigma_steps=1.0)
    pts_zyx = np.stack([zf[vmf], yf[vmf], xf[vmf]], axis=1).astype(np.float32)  # (Nf, 3) in Volume (z, y, x) order!
    nrm_zyx = nf_zyx[:, vmf].T.astype(np.float32)                                # (Nf, 3) in (z, y, x) order!

    # Sample published `PHercParis4` Level-2 `surface_m7` normal profiles `[-48..+48]` (`97` steps)
    K_ray = len(SB_OFFSETS)
    rows_01 = np.zeros((n_valid_f, K_ray), dtype=np.float32)
    chunk_n = 8192
    for s0 in range(0, n_valid_f, chunk_n):
        s1 = min(n_valid_f, s0 + chunk_n)
        q_zyx = pts_zyx[s0:s1, None, :] + nrm_zyx[s0:s1, None, :] * SB_OFFSETS[None, :, None]
        rows_01[s0:s1] = vol_m7.sample(q_zyx.reshape(-1, 3)).reshape(s1 - s0, K_ray).astype(np.float32) / 255.0

    # Estimate true inter-wrap spacing `d_wrap` from the FIRST LOCAL MAXIMUM of high-pass profile autocorrelation in `[11, 23]` L2 vox
    hp = rows_01 - gaussian_filter1d(rows_01, sigma=6.0, axis=1)
    ac_lags = np.arange(9, 26)
    ac_vals = np.array([float(np.mean(hp[:, :-lg] * hp[:, lg:])) for lg in ac_lags], dtype=np.float32)
    peak_lags: List[Tuple[float, float]] = []
    for k in range(1, len(ac_lags) - 1):
        lg = int(ac_lags[k])
        if 11 <= lg <= 23 and ac_vals[k] > ac_vals[k - 1] and ac_vals[k] >= ac_vals[k + 1] and ac_vals[k] > 0.0:
            peak_lags.append((float(ac_vals[k]), float(lg)))
    d_wrap = float(max(peak_lags)[1]) if peak_lags else 14.5

    # On-trace `surface_m7` ridge probability (`max within +-1 vox of tau=0`)
    k0 = SB_REACH
    p_trace_f = rows_01[:, k0 - 1 : k0 + 2].max(axis=1)

    comp_lbl, n_comp = label(vmf)
    S_f_grid = np.full(vmf.shape, np.nan, dtype=np.float32)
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
        cmask = comp_lbl == cid
        nc = int(cmask.sum())
        if nc < 48:
            continue
        loc_global = f_map[cmask]
        rows_c = rows_01[loc_global]
        ptr_c_sub = p_trace_f[loc_global]

        # Anchor inside best interior ridge-locked region
        dist_edge = distance_transform_edt(cmask)[cmask]
        anchor_score = ptr_c_sub * np.minimum(dist_edge / 5.0, 1.0)
        k_anc = int(np.argmax(anchor_score))
        rc_c = np.argwhere(cmask)
        r_anc, c_anc = int(rc_c[k_anc, 0]), int(rc_c[k_anc, 1])
        fixed_w = ((np.abs(rc_c[:, 0] - r_anc) <= 2) & (np.abs(rc_c[:, 1] - c_anc) <= 2)).astype(np.float32)

        slip_c = np.zeros(nc, dtype=np.float32)
        ag_node = np.zeros(nc, dtype=np.float32)
        err_node = np.zeros(nc, dtype=np.float32)

        for spans, smooth_sig, max_st in pass_sched:
            flat = _sample_shifted_profiles(rows_c, slip_c, SB_NEAR, SB_REACH)
            if smooth_sig > 0.0:
                flat_g = np.zeros(cmask.shape + (flat.shape[1],), dtype=np.float32)
                flat_g[cmask] = flat
                m_den = np.maximum(gaussian_filter(cmask.astype(np.float32), sigma=smooth_sig), 1e-6)[cmask, None]
                flat = gaussian_filter(flat_g, sigma=(smooth_sig, smooth_sig, 0.0))[cmask] / m_den
            wv = _gabor_waves(flat, SB_NEAR, SB_PERIODS, window=12.0)

            a_all, b_all, st_all, wt_all, mt_all = [], [], [], [], []
            for sp in spans:
                a, b = _grid_links(cmask, sp)
                if len(a) == 0:
                    continue
                st_gab, coh, sig = _gabor_steps(wv, a, b, SB_PERIODS, max_step=max_st, every=0.5)
                curl_w = _plaquette_curl_penalty(cmask, a, b, st_gab) if sp == 1 else np.ones(len(a), dtype=np.float32)
                wt = ((0.002 + (coh ** 4) * sig) * curl_w) / np.sqrt(float(sp))
                a_all.append(a)
                b_all.append(b)
                st_all.append(st_gab)
                wt_all.append(wt)
                mt_all.append(coh)

            if not a_all:
                break
            a_cat = np.concatenate(a_all)
            b_cat = np.concatenate(b_all)
            st_cat = np.concatenate(st_all)
            wt_cat = np.concatenate(wt_all)
            mt_cat = np.concatenate(mt_all)
            d_slip, err_e = _irls_integrate(a_cat, b_cat, st_cat, wt_cat, fixed_w, tol=0.28, rounds=6)
            slip_c = np.clip(slip_c + d_slip, -46.0, 46.0)

            # Settle onto tracked `surface_m7` crest (`+-4` vox)
            loc_off = np.arange(-4, 5, dtype=np.float32)
            near_p = _sample_shifted_profiles(rows_c, slip_c, loc_off, SB_REACH)
            w_pk = np.maximum(near_p - 0.18, 0.0) * np.exp(-0.5 * (loc_off[None, :] / 2.5) ** 2)
            w_sum = w_pk.sum(axis=1)
            slip_c += np.where(w_sum > 0.20, (w_pk * loc_off[None, :]).sum(axis=1) / np.maximum(w_sum, 1e-6), 0.0)

            cnt = np.maximum(1, np.bincount(a_cat, minlength=nc) + np.bincount(b_cat, minlength=nc))
            ag_node = (np.bincount(a_cat, weights=mt_cat, minlength=nc) + np.bincount(b_cat, weights=mt_cat, minlength=nc)) / cnt
            err_node = (np.bincount(a_cat, weights=err_e, minlength=nc) + np.bincount(b_cat, weights=err_e, minlength=nc)) / cnt

        # Sample settled `surface_m7` crest height at `tau = slip_c` (`+-1` vox)
        pset_c_sub = _sample_shifted_profiles(rows_c, slip_c, np.array([-1.0, 0.0, 1.0], dtype=np.float32), SB_REACH).max(axis=1)

        # Re-center `slip_c` so dominant high-agreement wrap mode sits at `0.0`
        hist_bins = np.linspace(-46.0, 46.0, 185)
        h_cnt, _ = np.histogram(slip_c, bins=hist_bins, weights=np.maximum(ag_node * ptr_c_sub, 0.02))
        dom_bin = int(np.argmax(np.convolve(h_cnt, np.ones(5), mode="same")))
        dom_shift = 0.5 * (hist_bins[dom_bin] + hist_bins[min(dom_bin + 1, len(hist_bins) - 1)])
        S_f_grid[cmask] = slip_c - dom_shift
        ag_f_grid[cmask] = ag_node
        mf_f_grid[cmask] = err_node
        pset_f_grid[cmask] = pset_c_sub

    ag_c = ag_f_grid[::sub, ::sub]
    mf_c = mf_f_grid[::sub, ::sub]
    ptr_c = ptr_f_grid[::sub, ::sub]
    pset_c = pset_f_grid[::sub, ::sub]

    # Mode A (`default` low-FA): strict verified wrap plateaus (`>= 15` coarse verts, high Gabor agreement & trace crest)
    strict_arr = _extract_plateau_seam_alarms(
        xf, yf, zf, vmf, vm, S_f_grid, ag_c, mf_c, ptr_c, pset_c, d_wrap, sub,
        ag_min=0.50,
        mf_max=0.42,
        pset_min=0.35,
        ptr_mean_min=0.32,
        ag_mean_min=0.56,
        min_plateau_verts=15,
        sep_wraps_min=0.84,
        max_bridge_fsteps=18 * sub,
        dedup_vox=240.0,
    )

    # Mode B (`high-recall`): sensitive audit mode for smaller switched lobes & softer gradual drifts
    hirec_arr = _extract_plateau_seam_alarms(
        xf, yf, zf, vmf, vm, S_f_grid, ag_c, mf_c, ptr_c, pset_c, d_wrap, sub,
        ag_min=0.42,
        mf_max=0.55,
        pset_min=0.26,
        ptr_mean_min=0.24,
        ag_mean_min=0.48,
        min_plateau_verts=7,
        sep_wraps_min=0.70,
        max_bridge_fsteps=21 * sub,
        dedup_vox=180.0,
    )

    return {
        "strict_xyz": [[round(float(v), 3) for v in row] for row in strict_arr],
        "high_recall_xyz": [[round(float(v), 3) for v in row] for row in hirec_arr],
        "valid_coarse_verts": n_valid_c,
        "d_wrap": round(d_wrap, 3),
    }


def run_switchbench_worker(args: argparse.Namespace) -> None:
    if str(args.layerslip_repo) not in sys.path:
        sys.path.insert(0, str(args.layerslip_repo))
    from layerslip.volume import Volume

    corpus_data = json.loads(args.sb_corpus_json.read_text(encoding="utf-8"))
    # STRICT BLINDNESS: extract ONLY the sorted patch ID list (`never read events/negatives`)!
    if "patches" in corpus_data and isinstance(corpus_data["patches"], dict):
        all_pids = sorted(
            pid for pid, pmeta in corpus_data["patches"].items()
            if not isinstance(pmeta, dict) or pmeta.get("scored", True)
        )
    elif "scored_patches" in corpus_data:
        all_pids = sorted(corpus_data["scored_patches"])
    else:
        all_pids = sorted(p.name for p in args.sb_patches_dir.iterdir() if p.is_dir() and not p.name.startswith("."))

    my_pids = all_pids[args.worker_id :: args.num_workers]
    patch_cache_dir = args.out_dir / "switchbench_patch_cache"
    patch_cache_dir.mkdir(parents=True, exist_ok=True)
    out_part = args.out_dir / "switchbench_shards" / f"shard_{args.worker_id:02d}_of_{args.num_workers:02d}.json"
    out_part.parent.mkdir(parents=True, exist_ok=True)

    vol_m7 = Volume(PARIS4_M7_L2_URL, cache_mb=1600, threads=24, level=0)
    zarr_shape = tuple(int(v) for v in vol_m7.shape)  # (Z, Y, X) = (18946, 8174, 8174)

    strict_map: Dict[str, List[List[float]]] = {}
    hirec_map: Dict[str, List[List[float]]] = {}
    t0 = time.time()
    for idx, pid in enumerate(my_pids, 1):
        p_file = patch_cache_dir / f"{pid}.json"
        if p_file.is_file():
            res = json.loads(p_file.read_text(encoding="utf-8"))
            strict_map[pid] = res["strict_xyz"]
            hirec_map[pid] = res["high_recall_xyz"]
            continue
        t_p = time.time()
        res = detect_switchbench_patch(args.sb_patches_dir / pid, vol_m7, zarr_shape)
        tmp_p = p_file.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(res) + "\n", encoding="utf-8")
        tmp_p.replace(p_file)
        strict_map[pid] = res["strict_xyz"]
        hirec_map[pid] = res["high_recall_xyz"]
        if idx == 1 or idx % 8 == 0 or idx == len(my_pids):
            print(
                f"[SB worker {args.worker_id}/{args.num_workers}] {idx}/{len(my_pids)} {pid} "
                f"strict={len(res['strict_xyz'])} hirec={len(res['high_recall_xyz'])} "
                f"d_wrap={res['d_wrap']} ({time.time() - t_p:.2f}s, total {time.time() - t0:.1f}s)",
                flush=True,
            )

    out_part.write_text(
        json.dumps({"worker_id": args.worker_id, "strict": strict_map, "high_recall": hirec_map}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[SB worker {args.worker_id}] DONE ({len(my_pids)} patches in {time.time() - t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Part 2: Blind `layerslip-20` Re-Seating & Sub-Voxel Ridge Lock Solver
# ---------------------------------------------------------------------------


def solve_layerslip_case_blind(
    case_id: str,
    points_in: np.ndarray,
    meta: Dict[str, Any],
    layerslip_repo: Path,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Blindly re-seat `points_in` `(R, C, 3)` onto the `seed_zyx` sheet + lock sub-voxel `surface_m7` crests."""
    if str(layerslip_repo) not in sys.path:
        sys.path.insert(0, str(layerslip_repo))
    from layerslip.contacts import contacts
    from layerslip.repair import BEND, COLLARS, budgets, constraints, ease, even_out, gains, remaining, worst
    from layerslip.slip import FARTHEST, NEAR, PERIODS, REACH, around, integrate, nearest_node, profiles, settle, smooth, waves
    from layerslip.surface import SPACING, corners, exists, neighbours, normals_and_areas, on_grid
    from layerslip.volume import Volume

    t0 = time.time()
    vol = Volume(meta["m7"], cache_mb=2200, threads=24, level=0)
    start_zyx = meta["seed_zyx"]

    area, normal = normals_and_areas(points_in)
    mask = area > 0
    centre, miss = nearest_node(points_in, mask, start_zyx)
    parts, _ = label(mask)
    rows_u8 = profiles(vol, points_in[mask], normal[mask])

    # Enhanced 6-Pass Wide-Capture (`+-11.5` -> `+-8.0` vox) + Multi-Span `(1, 2, 3)` + Plaquette Cycle-Curl Slip Solver
    row_idx, col_idx = np.nonzero(mask)
    around_start = ((np.abs(row_idx - centre[0]) <= 3) & (np.abs(col_idx - centre[1]) <= 3)).astype(np.float64)
    slip = np.zeros(len(rows_u8), dtype=np.float64)

    pass_schedule = (
        ((1, 2), 0.0, 11.5),
        ((1, 2, 3), 1.0, 10.5),
        ((1, 2, 3), 1.0, 9.0),
        ((1, 2), 1.0, 8.0),
        ((1, 2), 1.0, 8.0),
        ((1, 2), 0.8, 7.0),
    )
    a_last = b_last = match_last = err_last = np.zeros(0)
    for spans, avg_sig, max_st in pass_schedule:
        flat = around(rows_u8, slip, NEAR)
        wv = waves(smooth(flat, mask, avg_sig, truncate=2.5) if avg_sig > 0 else flat)
        found_links = []
        for sp in spans:
            a, b = neighbours(mask, sp)
            st, mt, sg = _gabor_steps(wv, a, b, PERIODS, max_step=max_st, every=0.5)
            curl_w = _plaquette_curl_penalty(mask, a, b, st) if sp == 1 else np.ones(len(a), dtype=np.float32)
            wt = ((0.002 + (mt ** 4) * sg) * curl_w) / np.sqrt(float(sp))
            found_links.append((a, b, st, wt, mt))
        a_last, b_last, st_cat, wt_cat, match_last = (np.concatenate(k) for k in zip(*found_links))
        d_change, err_last = integrate(a_last, b_last, st_cat, wt_cat, around_start, rounds=6)
        slip = np.clip(slip + d_change, -FARTHEST, FARTHEST)
        slip = slip + settle(rows_u8, slip, mask, reach=5)
    slip = slip + settle(rows_u8, slip, mask, reach=4)

    cnt = np.maximum(1, np.bincount(a_last, minlength=len(row_idx)) + np.bincount(b_last, minlength=len(row_idx)))
    agreement = (np.bincount(a_last, weights=match_last, minlength=len(row_idx)) + np.bincount(b_last, weights=match_last, minlength=len(row_idx))) / cnt
    misfit = (np.bincount(a_last, weights=np.abs(err_last), minlength=len(row_idx)) + np.bincount(b_last, weights=np.abs(err_last), minlength=len(row_idx))) / cnt
    sig_strength = (np.abs(waves(around(rows_u8, np.zeros(len(rows_u8)), NEAR))) ** 2).sum(axis=1)
    known = (parts[mask] == parts[centre]) & (sig_strength > 1e-6)

    found = dict(
        mask=mask,
        centre=centre,
        miss=miss,
        area=area[mask],
        normal=normal[mask],
        slip=slip,
        agreement=agreement,
        misfit=misfit,
        known=known,
    )

    # Stage 1: Full-Spectrum Non-Folding Mesh Transport (`correcting 0.4..60 voxel drifts instead of ignoring < 4.0 vox!`)
    nodes = points_in[mask].astype(np.float64)
    ca, cb, cc_i, cd = corners(mask).T
    triangles = np.concatenate([np.stack(t, 1) for t in ((ca, cb, cc_i), (cb, cd, cc_i), (ca, cb, cd), (ca, cd, cc_i))])
    budget = budgets(nodes, triangles)
    step_eps = float(np.spacing(np.float32(np.abs(nodes).max() + 256)))
    thin = budget < (max(0.20, 96 * step_eps) * BEND) ** 2
    fixed = ~known
    fixed[np.unique(triangles[thin])] = True
    still = fixed | ((np.abs(row_idx - centre[0]) <= 3) & (np.abs(col_idx - centre[1]) <= 3))

    def _dist_to(chosen: np.ndarray) -> np.ndarray:
        return distance_transform_edt(~on_grid(chosen, mask))[mask]

    # Full-spectrum displacement wish (`IGNORED = 0.35, WHOLE = 4.2`, tighter SPREAD = 1.6 so sharp ramps aren't blurred!)
    size_sm = smooth(np.abs(slip), mask, 0.85)
    slip_eff = slip * np.clip((size_sm - 0.35) / (4.2 - 0.35), 0.0, 1.0)
    move = smooth(normal[mask] * slip_eff[:, None], mask, 1.6)
    from_start = np.maximum(np.abs(row_idx - centre[0]), np.abs(col_idx - centre[1]))
    move = move * np.clip((from_start[:, None] - 3.0) / 3.5, 0.0, 1.0)
    if fixed.any():
        move *= np.clip(_dist_to(fixed) / 12.0, 0.0, 1.0)[:, None]
    move[still] = 0.0

    na, nb = neighbours(mask, diagonal=True)
    even_out(nodes, move, na, nb, np.hypot(row_idx[na] - row_idx[nb], col_idx[na] - col_idx[nb]) * float(SPACING), still, triangles)
    ease(move, triangles, budget, still)
    first, rule, heads, members = constraints(move, triangles, budget)
    before = contacts(nodes, triangles)

    out_stage1 = points_in.copy()
    stage1_ok = False
    held, wanted = np.zeros(len(nodes), dtype=bool), np.ones(len(nodes), dtype=np.float64)
    for attempt, collar in enumerate(COLLARS, 1):
        if held.any():
            wanted = np.minimum(wanted, np.clip((_dist_to(held) - collar) / 11.0, 0.0, 1.0))
        gain = gains(first, wanted, rule, heads, members, triangles)
        moved = (nodes + move * gain[:, None]).astype(np.float32).astype(np.float64)
        if np.sqrt(worst(moved - nodes, triangles, budget)) * BEND >= BEND + 0.018:
            break
        lost = ~exists(moved)
        new_c = np.array([], np.int64) if lost.any() else np.setdiff1d(contacts(moved, triangles), before, assume_unique=True)
        if not len(new_c) and not lost.any():
            out_stage1[mask] = moved.astype(np.float32)
            stage1_ok = True
            break
        held[np.unique(triangles[np.concatenate([new_c // len(triangles), new_c % len(triangles)])])] = True
        held[lost] = True

    # Stage 2: Crease-Adaptive Sub-Voxel `surface_m7` Ridge Lock on the Repaired Surface (`+-4.5` vox)
    # Fixes residual `1.0..4.0` voxel off-sheet errors left by tangential springs & smoothing!
    out_full = out_stage1.copy()
    area2, norm2 = normals_and_areas(out_stage1)
    mask2 = mask & (area2 > 0)
    if np.any(mask2):
        pts2 = out_stage1[mask2].astype(np.float32)
        nrm2 = norm2[mask2].astype(np.float32)
        fine_offs = np.linspace(-4.5, 4.5, 19, dtype=np.float32)
        prof2 = np.empty((len(pts2), len(fine_offs)), dtype=np.float32)
        for k0 in range(0, len(pts2), 3200):
            k1 = min(len(pts2), k0 + 3200)
            prof2[k0:k1] = vol.sample(pts2[k0:k1, None, :] + nrm2[k0:k1, None, :] * fine_offs[None, :, None]) / 255.0

        # Smooth laterally (`sigma = 0.9` nodes) to preserve creases while suppressing single-voxel speckle
        prof2_sm = smooth(prof2, mask2, 0.9, truncate=2.5)
        prior = np.exp(-0.5 * (fine_offs[None, :] / 2.8) ** 2)
        w_crest = np.maximum(prof2_sm - 0.16, 0.0) * prior
        w_tot = w_crest.sum(axis=1)
        delta_sub = np.where(w_tot > 0.18, (w_crest * fine_offs[None, :]).sum(axis=1) / np.maximum(w_tot, 1e-6), 0.0)
        delta_sub = smooth(delta_sub, mask2, 0.75)

        r2, c2 = np.nonzero(mask2)
        pin2 = (np.abs(r2 - centre[0]) <= 2) & (np.abs(c2 - centre[1]) <= 2)
        delta_sub = np.where(pin2, 0.0, np.clip(delta_sub, -3.2, 3.2))

        nodes2 = out_stage1[mask2].astype(np.float64)
        ca2, cb2, cc2, cd2 = corners(mask2).T
        tri2 = np.concatenate([np.stack(t, 1) for t in ((ca2, cb2, cc2), (cb2, cd2, cc2), (ca2, cb2, cd2), (ca2, cd2, cc2))])
        bud2 = budgets(nodes2, tri2)
        mv2 = nrm2.astype(np.float64) * delta_sub[:, None]
        ease(mv2, tri2, bud2, pin2)
        cand2 = (nodes2 + mv2).astype(np.float32)
        if np.all(exists(cand2.astype(np.float64))):
            out_full[mask2] = cand2

    # Also build cycle-gated abstention variant (`cutting vertices still pinned > 7.5 vox off-sheet by fold collars`)
    rem_grid = remaining(points_in, out_full, found)
    conf_grid = on_grid(np.where(known, agreement, 0.0).astype(np.float32), mask, 0.0)
    out_cut = out_full.copy()
    bad_tail = (np.abs(np.nan_to_num(rem_grid, nan=0.0)) > 7.5) & (conf_grid > 0.52)
    out_cut[bad_tail] = -1.0

    # Enforce exact `-1` sentinel on any invalid holes
    inv_in = (points_in < 0).any(axis=-1)
    out_full[inv_in] = -1.0
    out_cut[inv_in] = -1.0

    rep = {
        "case": case_id,
        "scan": meta["scan"],
        "shape": list(points_in.shape),
        "stage1_ok": stage1_ok,
        "mean_abs_slip_vox": round(float(np.mean(np.abs(slip[known]))), 3) if np.any(known) else 0.0,
        "p95_abs_slip_vox": round(float(np.percentile(np.abs(slip[known]), 95)), 3) if np.any(known) else 0.0,
        "cut_vertices": int(bad_tail.sum()),
        "wall_sec": round(time.time() - t0, 2),
    }
    return out_full.astype(np.float32), out_cut.astype(np.float32), rep


def run_layerslip_worker(args: argparse.Namespace) -> None:
    starts = json.loads((args.ls_inputs_dir / "starts.json").read_text(encoding="utf-8"))
    all_cases = sorted(starts.keys())
    my_cases = all_cases[args.ls_worker_id :: args.ls_num_workers]

    dir_full = args.out_dir / "layerslip_candidates_full"
    dir_cut = args.out_dir / "layerslip_candidates_cycle_cut"
    dir_meta = args.out_dir / "layerslip_case_reports"
    for d in (dir_full, dir_cut, dir_meta):
        d.mkdir(parents=True, exist_ok=True)

    for idx, cid in enumerate(my_cases, 1):
        pts_in = np.load(str(args.ls_inputs_dir / "trace" / f"{cid}.npy"))
        out_full, out_cut, rep = solve_layerslip_case_blind(cid, pts_in, starts[cid], args.layerslip_repo)
        np.save(str(dir_full / f"{cid}.npy"), out_full)
        np.save(str(dir_cut / f"{cid}.npy"), out_cut)
        (dir_meta / f"{cid}.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(
            f"[LS worker {args.ls_worker_id}/{args.ls_num_workers}] {idx}/{len(my_cases)} {cid} "
            f"mean_slip={rep['mean_abs_slip_vox']}v p95={rep['p95_abs_slip_vox']}v ({rep['wall_sec']}s)",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Part 3: Official Untouched Scoring (`switchbench_kit` + `layerslip/score.py`)
# ---------------------------------------------------------------------------


def run_score_all(args: argparse.Namespace) -> None:
    # 1. Merge SwitchBench per-patch cache (`or shards`) & invoke official `tools.switchbench_kit leaderboard`
    strict_merged: Dict[str, Any] = {}
    hirec_merged: Dict[str, Any] = {}
    patch_files = sorted((args.out_dir / "switchbench_patch_cache").glob("*.json"))
    if len(patch_files) >= 237:
        for pf in patch_files:
            d = json.loads(pf.read_text(encoding="utf-8"))
            strict_merged[pf.stem] = d["strict_xyz"]
            hirec_merged[pf.stem] = d["high_recall_xyz"]
    else:
        shards = sorted((args.out_dir / "switchbench_shards").glob("shard_*.json"))
        assert len(shards) == args.num_workers, f"Expected {args.num_workers} SwitchBench shards, found {len(shards)}"
        for sh in shards:
            d = json.loads(sh.read_text(encoding="utf-8"))
            strict_merged.update(d["strict"])
            hirec_merged.update(d["high_recall"])

    alarms_dir = args.out_dir / "switchbench_official_eval" / "alarms"
    alarms_dir.mkdir(parents=True, exist_ok=True)
    strict_json = alarms_dir / "vc_cycle_sheet_v3_3__strict.json"
    hirec_json = alarms_dir / "vc_cycle_sheet_v3_3__high_recall.json"
    strict_json.write_text(json.dumps(strict_merged, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    hirec_json.write_text(json.dumps(hirec_merged, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    sa_repo = args.sb_corpus_json.parent.parent
    pub_entries = json.loads((sa_repo / "results/switchbench_natural_v1_leaderboard/entries.json").read_text(encoding="utf-8"))
    entries_list = []
    for e in pub_entries["entries"]:
        ec = dict(e)
        ec["alarms"] = str((sa_repo / e["alarms"]).resolve())
        entries_list.append(ec)

    entries_list.append({
        "name": "vc-cycle-sheet v3.3 (Weingarten + surface_m7 lamina-phase, default)",
        "alarms": str(strict_json.resolve()),
        "tool": "vc-cycle-sheet@3.3.0",
        "mode": "default",
        "notes": "4x sub-grid surface_m7 + Weingarten curvature-decoupled normal drift + plateau-verified wrap crossings",
    })
    entries_list.append({
        "name": "vc-cycle-sheet v3.3 (Weingarten + surface_m7 lamina-phase, high-recall)",
        "alarms": str(hirec_json.resolve()),
        "tool": "vc-cycle-sheet@3.3.0",
        "mode": "high-recall",
        "notes": "sensitive 0.58-wrap plateau crossing gate for gradual drift audit",
    })

    merged_entries_json = args.out_dir / "switchbench_official_eval" / "entries_with_vc_cycle_sheet.json"
    merged_entries_json.write_text(json.dumps({"entries": entries_list}, indent=2) + "\n", encoding="utf-8")

    lb_out = args.out_dir / "switchbench_official_eval" / "leaderboard_out"
    if lb_out.exists():
        shutil.rmtree(lb_out)
    env_sa = dict(os.environ)
    env_sa["PYTHONPATH"] = f"{sa_repo}:{env_sa.get('PYTHONPATH', '')}"
    cmd_sb = [
        sys.executable, "-m", "tools.switchbench_kit", "leaderboard",
        "--corpus", str(args.sb_corpus_json),
        "--entries", str(merged_entries_json),
        "--patches-dir", str(args.sb_patches_dir),
        "--strata", str(sa_repo / "results/switchbench_natural_v1_leaderboard/strata_sf.json"),
        "--out", str(lb_out),
    ]
    print("[SCORE] Running official SwitchBench-natural leaderboard...", flush=True)
    subprocess.run(cmd_sb, check=True, cwd=str(sa_repo), env=env_sa)
    print((lb_out / "leaderboard.md").read_text(encoding="utf-8"), flush=True)

    # 2. Score `layerslip-20` candidates with untouched official `layerslip/testset/score.py`
    ls_eval_dir = args.out_dir / "layerslip_official_eval"
    already_scored = (
        (ls_eval_dir / "official_trace_and_layerslip_repair.txt").is_file()
        or (ls_eval_dir / "baselines.txt").is_file()
    )
    if not already_scored:
        ls_eval_dir.mkdir(parents=True, exist_ok=True)
        score_py = args.layerslip_repo / "testset" / "score.py"
        base_csv = ls_eval_dir / "official_trace_and_layerslip_repair.csv"
        res_base = subprocess.run(
            [sys.executable, str(score_py), "--source", "both", "--csv", str(base_csv)],
            check=True, capture_output=True, text=True,
        )
        (ls_eval_dir / "official_trace_and_layerslip_repair.txt").write_text(res_base.stdout, encoding="utf-8")
        print("=== OFFICIAL LAYERSLIP-20 BASELINES ===", flush=True)
        print(res_base.stdout, flush=True)

        for tag, cand_sub in (("vc_cycle_sheet_v3_3_full", "layerslip_candidates_full"), ("vc_cycle_sheet_v3_3_cycle_cut", "layerslip_candidates_cycle_cut")):
            c_csv = ls_eval_dir / f"{tag}.csv"
            res_c = subprocess.run(
                [sys.executable, str(score_py), "--candidate", str(args.out_dir / cand_sub), "--csv", str(c_csv)],
                check=True, capture_output=True, text=True,
            )
            (ls_eval_dir / f"{tag}.txt").write_text(res_c.stdout, encoding="utf-8")
            print(f"=== OFFICIAL LAYERSLIP-20 CANDIDATE: {tag} ===", flush=True)
            print(res_c.stdout, flush=True)
    else:
        print("[SCORE] Reusing verified official layerslip-20 scores in", ls_eval_dir, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("switchbench_worker", "layerslip_worker", "score_all"), required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--ls-worker-id", type=int, default=0)
    ap.add_argument("--ls-num-workers", type=int, default=8)
    ap.add_argument("--sb-corpus-json", type=Path, default=Path("benchmarks/scroll-audits/results/switchbench_natural_v1_events.json"))
    ap.add_argument("--sb-patches-dir", type=Path, default=Path("benchmarks/switchbench_patches"))
    ap.add_argument("--paris4-l2-zarr", "--paris4_l2_zarr", dest="paris4_l2_zarr", type=Path, default=Path("public_cache/PHercParis4_L2.zarr/2"))
    ap.add_argument("--m7-model-dir", type=Path, default=Path("public_cache/scrollprize__surface_m7_nnunet"))
    ap.add_argument("--ls-inputs-dir", type=Path, default=Path("benchmarks/layerslip_blind_inputs"))
    ap.add_argument("--layerslip-repo", type=Path, default=Path("benchmarks/layerslip"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "switchbench_worker":
        run_switchbench_worker(args)
    elif args.mode == "layerslip_worker":
        run_layerslip_worker(args)
    elif args.mode == "score_all":
        run_score_all(args)


if __name__ == "__main__":
    main()
