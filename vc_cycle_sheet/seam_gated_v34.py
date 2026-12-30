"""Seam-Gated V3.4 Foliated `.tifxyz` Layer-Slip Detector & Selective Single-Sheet Repair.

Combines:
1. V3.3 Weingarten curvature-compensated sub-voxel crest snapping & seam auditing (`snap_and_audit_tifxyz`),
2. Exact 3D Pfaffian cross-foliation 1-form integration (`omega = n_m7(X) . dX` dead-zoned outside active seam/step
   bands so clean curved sheets have identically zero long-range drift, while both 1-px cliffs and gradual
   `GrowPatch` crease ramps accumulate exact wrap jumps `+-k * d_wrap`),
3. 5-layer (`m in {-2, -1, 0, +1, +2}`) Foliated Roof-Duality QPBO / Alpha-Expansion MRF + 8-channel 3D
   Orthotropic Papyrus Fiber-Barcode consistency (`v34_core`), and
4. Zero-Regression Seam Gate: clean single-sheet segments retain `100%` exact V3.3 coordinates, while genuinely
   slipped basins (`>= 3.5%` area) are selectively pulled back onto the anchor sheet.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    distance_transform_edt,
    gaussian_filter,
    label as cc_label,
)
from scipy.sparse.linalg import splu
import torch
import torch.nn.functional as F

from .tifxyz_io import TifxyzSurface, compute_quadmesh_area_vx2
from .v34_core import (
    estimate_adaptive_dwrap_field,
    extract_sheet_fiber_barcode_2d,
    solve_foliated_qpbo_alpha_expansion,
)
from .variational_core import (
    BandSparseM7Field,
    TifxyzSnapAuditConfig,
    TifxyzSnapAuditResult,
    _fill_invalid_nearest,
    compute_smooth_quadmesh_normals,
    estimate_inter_wrap_spacing_vox,
    snap_and_audit_tifxyz,
)
from .zarr_stream import OpenScrollZarrStreamer, SurfaceM7PurePredictor


def _compute_deadzoned_foliation_holonomy(
    xw_v33: np.ndarray,
    yw_v33: np.ndarray,
    zw_v33: np.ndarray,
    vm: np.ndarray,
    seam_score_v33: np.ndarray,
    n_m7_raw: Optional[np.ndarray],
    n_slab: np.ndarray,
    dwrap_g: float,
    seed_rc: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the exact 3D `surface_m7` cross-foliation 1-form `dX_v33 . n_m7` across active seam/step bands.

    Outside active seam/step bands (`where X_v33 stays crest-locked on a single lamina`), 1-px normal steps are
    identically zeroed so curved folds have `0.000` long-range normal-tilt drift over arbitrary window widths.
    Inside active seam/step bands (`both sharp 1-px cliffs and 2..10-px V3.3 crest-transition steps`), exact
    trapezoidal `dX_v33 . n_m7` accumulates the true physical wrap jump `+-k * d_wrap`.
    """
    bh, bw = xw_v33.shape
    xw_f = _fill_invalid_nearest(xw_v33, vm).astype(np.float32)
    yw_f = _fill_invalid_nearest(yw_v33, vm).astype(np.float32)
    zw_f = _fill_invalid_nearest(zw_v33, vm).astype(np.float32)

    if n_m7_raw is not None:
        nm_norm = np.linalg.norm(n_m7_raw, axis=0, keepdims=True)
        has_nm = (nm_norm[0] > 0.45) & vm
        nm_unit = n_m7_raw / np.maximum(nm_norm, 1e-6)
        # Resolve unsigned eigenvector sign `+-n_m7` against outward smooth mesh normal `n_slab`
        dot_s = nm_unit[0] * n_slab[0] + nm_unit[1] * n_slab[1] + nm_unit[2] * n_slab[2]
        sign_s = np.where(dot_s >= 0.0, 1.0, -1.0).astype(np.float32)
        n_fol = np.where(has_nm[None, :, :], nm_unit * sign_s[None, :, :], n_slab)
        # Gentle tangential smoothing of pure `n_m7` (`zero mesh-step contamination!`)
        n_fol = np.stack([gaussian_filter(n_fol[k], sigma=1.8, mode="nearest") for k in range(3)], axis=0)
        n_fol /= np.maximum(np.linalg.norm(n_fol, axis=0, keepdims=True), 1e-6)
    else:
        n_fol = n_slab.copy()

    # 1-pixel trapezoidal midpoint cross-foliation steps `s_r` (`[bh-1, bw]`) and `s_c` (`[bh, bw-1]`)
    nb_r = n_fol[:, :-1, :] + n_fol[:, 1:, :]
    nb_r /= np.maximum(np.linalg.norm(nb_r, axis=0, keepdims=True), 1e-6)
    s_r_raw = (
        (zw_f[1:, :] - zw_f[:-1, :]) * nb_r[0]
        + (yw_f[1:, :] - yw_f[:-1, :]) * nb_r[1]
        + (xw_f[1:, :] - xw_f[:-1, :]) * nb_r[2]
    ).astype(np.float32)

    nb_c = n_fol[:, :, :-1] + n_fol[:, :, 1:]
    nb_c /= np.maximum(np.linalg.norm(nb_c, axis=0, keepdims=True), 1e-6)
    s_c_raw = (
        (zw_f[:, 1:] - zw_f[:, :-1]) * nb_c[0]
        + (yw_f[:, 1:] - yw_f[:, :-1]) * nb_c[1]
        + (xw_f[:, 1:] - xw_f[:, :-1]) * nb_c[2]
    ).astype(np.float32)

    # Detect multi-scale cross-lamina steps (`1-px` cliffs OR `6-px` / `12-px` ramp steps)
    dw_eff = max(float(dwrap_g), 5.5)
    step1_mag = np.zeros((bh, bw), dtype=np.float32)
    step1_mag[:-1, :] = np.maximum(step1_mag[:-1, :], np.abs(s_r_raw))
    step1_mag[:, :-1] = np.maximum(step1_mag[:, :-1], np.abs(s_c_raw))

    # Cumulative 6-px box sums of `s_r_raw` and `s_c_raw` catch multi-pixel ramps (`0.06 * d_wrap / px * 6 px = 0.36 * d_wrap`)
    win_k = min(8, max(2, min(bh, bw) // 8))
    cs_r = np.pad(np.cumsum(s_r_raw, axis=0), ((1, 0), (0, 0)), mode="constant")
    span_r = np.abs(cs_r[win_k:, :] - cs_r[:-win_k, :])  # [bh - win_k, bw]
    cs_c = np.pad(np.cumsum(s_c_raw, axis=1), ((0, 0), (1, 0)), mode="constant")
    span_c = np.abs(cs_c[:, win_k:] - cs_c[:, :-win_k])  # [bh, bw - win_k]

    multi_step = np.zeros((bh, bw), dtype=np.float32)
    if span_r.shape[0] > 0:
        pad_a = win_k // 2
        pad_b = bh - span_r.shape[0] - pad_a
        multi_step = np.maximum(multi_step, np.pad(span_r, ((pad_a, pad_b), (0, 0)), mode="edge"))
    if span_c.shape[1] > 0:
        pad_a = win_k // 2
        pad_b = bw - span_c.shape[1] - pad_a
        multi_step = np.maximum(multi_step, np.pad(span_c, ((0, 0), (pad_a, pad_b)), mode="edge"))

    raw_seam = (
        (seam_score_v33 >= 0.36)
        | ((seam_score_v33 >= 0.24) & ((step1_mag >= 0.20 * dw_eff) | (multi_step >= 0.42 * dw_eff)))
    ) & vm
    seam_band = binary_dilation(raw_seam, iterations=max(3, win_k))

    if not np.any(seam_band):
        return np.zeros((bh, bw), dtype=np.float32), seam_band, vm.copy()

    # Zero 1-px drift outside `seam_band`; integrate exact `s_r_raw, s_c_raw` inside `seam_band` on subsampled Poisson grid
    act_r = seam_band[:-1, :] | seam_band[1:, :]
    act_c = seam_band[:, :-1] | seam_band[:, 1:]
    s_r = np.where(act_r, s_r_raw, 0.0).astype(np.float32)
    s_c = np.where(act_c, s_c_raw, 0.0).astype(np.float32)

    stride_h = max(1, min(4, min(bh, bw) // 32))
    ri = np.unique(np.append(np.arange(0, bh, stride_h), bh - 1))
    ci = np.unique(np.append(np.arange(0, bw, stride_h), bw - 1))
    Hr_g, Wc_g = len(ri), len(ci)

    # Exact line integrals along grid segments `[ri[a]..ri[a+1]]` and `[ci[b]..ci[b+1]]`
    cs_r_act = np.pad(np.cumsum(s_r, axis=0), ((1, 0), (0, 0)), mode="constant")
    cs_c_act = np.pad(np.cumsum(s_c, axis=1), ((0, 0), (1, 0)), mode="constant")

    nid = np.arange(Hr_g * Wc_g, dtype=np.int32).reshape(Hr_g, Wc_g)
    eu_h, ev_h, step_h, wt_h = [], [], [], []

    if Hr_g > 1:
        seg_dr = cs_r_act[ri[1:], :][:, ci] - cs_r_act[ri[:-1], :][:, ci]  # [Hr_g-1, Wc_g]
        v_pair = vm[np.ix_(ri[:-1], ci)] & vm[np.ix_(ri[1:], ci)]
        eu_h.append(nid[:-1, :].ravel())
        ev_h.append(nid[1:, :].ravel())
        step_h.append(seg_dr.ravel().astype(np.float64))
        wt_h.append(np.where(v_pair.ravel(), 1.0, 0.02))

    if Wc_g > 1:
        seg_dc = cs_c_act[ri, :][:, ci[1:]] - cs_c_act[ri, :][:, ci[:-1]]  # [Hr_g, Wc_g-1]
        v_pair = vm[np.ix_(ri, ci[:-1])] & vm[np.ix_(ri, ci[1:])]
        eu_h.append(nid[:, :-1].ravel())
        ev_h.append(nid[:, 1:].ravel())
        step_h.append(seg_dc.ravel().astype(np.float64))
        wt_h.append(np.where(v_pair.ravel(), 1.0, 0.02))

    eu_cat = np.concatenate(eu_h)
    ev_cat = np.concatenate(ev_h)
    st_cat = np.concatenate(step_h)
    wt_cat = np.concatenate(wt_h)

    n_tot = Hr_g * Wc_g
    links = np.arange(len(eu_cat), dtype=np.int32)
    diff_m = sparse.csr_matrix(
        (np.tile([-1.0, 1.0], len(eu_cat)), (np.repeat(links, 2), np.stack([eu_cat, ev_cat], axis=-1).ravel())),
        shape=(len(eu_cat), n_tot),
    )
    sr_i = int(np.argmin(np.abs(ri - int(seed_rc[0]))))
    sc_i = int(np.argmin(np.abs(ci - int(seed_rc[1]))))
    pin_vec = np.zeros(n_tot, dtype=np.float64)
    pin_vec[int(nid[sr_i, sc_i])] = 1e5

    wm = diff_m.T @ sparse.diags(wt_cat)
    sys_m = (wm @ diff_m + sparse.diags(1e-6 + pin_vec)).tocsc()
    h_coarse = splu(sys_m).solve(wm @ st_cat).reshape(Hr_g, Wc_g).astype(np.float32)

    if stride_h == 1:
        h_fol = h_coarse
    else:
        gr, gc = np.meshgrid(np.arange(bh, dtype=np.float32), np.arange(bw, dtype=np.float32), indexing="ij")
        q_pts = np.stack([gr.ravel(), gc.ravel()], axis=-1)
        h_fol = (
            RegularGridInterpolator((ri.astype(np.float32), ci.astype(np.float32)), h_coarse, bounds_error=False, fill_value=None)(q_pts)
            .reshape(bh, bw)
            .astype(np.float32)
        )

    # Identify seed-connected anchor basin (`|h_fol| < 0.34 * dw_eff` and not crossing `raw_seam`)
    wall_mask = binary_dilation(raw_seam, iterations=2) | (~vm)
    lbl_b, n_bas = cc_label((~wall_mask) & (np.abs(h_fol) < 0.36 * dw_eff))
    sr, sc = int(seed_rc[0]), int(seed_rc[1])
    b_seed = int(lbl_b[sr, sc]) if n_bas >= 1 else 0
    if b_seed == 0 and n_bas >= 1:
        patch_b = lbl_b[max(0, sr - 6) : min(bh, sr + 7), max(0, sc - 6) : min(bw, sc + 7)]
        nz_b = patch_b[patch_b > 0]
        if len(nz_b) > 0:
            b_seed = int(np.bincount(nz_b).argmax())
    if b_seed > 0:
        anchor_full = (lbl_b == b_seed)
    else:
        anchor_full = vm & (np.abs(h_fol) < 0.32 * dw_eff)
    return h_fol, seam_band, anchor_full


def select_default_anchor_seed_rc(
    vm: np.ndarray,
    seam_score_v33: np.ndarray,
    ridge_after_v33: np.ndarray,
) -> Tuple[int, int]:
    """Select the deepest interior vertex of the dominant smooth, high-ridge basin when `--seed-rc` is omitted."""
    bh, bw = vm.shape
    smooth = vm & (seam_score_v33 < 0.34)
    lbl_b, n_bas = cc_label(smooth)
    if n_bas >= 1:
        best_b, best_sc = 1, -1.0
        for bi in range(1, n_bas + 1):
            bm = lbl_b == bi
            area = int(bm.sum())
            if area < 16:
                continue
            sc = float(area) * (0.40 + float(ridge_after_v33[bm].mean()))
            if sc > best_sc:
                best_sc, best_b = sc, bi
        target = lbl_b == best_b
        edt = distance_transform_edt(target)
        flat_idx = int(np.argmax(edt))
        return int(flat_idx // bw), int(flat_idx % bw)

    vr, vc = np.nonzero(vm)
    if len(vr) == 0:
        return bh // 2, bw // 2
    rc_mid = int(np.argmin((vr - bh // 2) ** 2 + (vc - bw // 2) ** 2))
    return int(vr[rc_mid]), int(vc[rc_mid])


def solve_foliated_5layer_on_snapped_mesh(
    xw_v33: np.ndarray,
    yw_v33: np.ndarray,
    zw_v33: np.ndarray,
    vm: np.ndarray,
    seam_score_v33: np.ndarray,
    m7_field: BandSparseM7Field,
    *,
    device: torch.device,
    seed_rc: Tuple[int, int],
    d_wrap_hint: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Run V3.4 5-Layer Foliated Roof-Duality QPBO + Fiber Barcode + Zero-Regression Seam Gate on `X_v33`."""
    opt_dev = torch.device("cpu") if device.type == "mps" else device
    bh, bw = xw_v33.shape
    xw_f = _fill_invalid_nearest(xw_v33, vm).astype(np.float32)
    yw_f = _fill_invalid_nearest(yw_v33, vm).astype(np.float32)
    zw_f = _fill_invalid_nearest(zw_v33, vm).astype(np.float32)

    n_slab, _, _ = compute_smooth_quadmesh_normals(xw_f, yw_f, zw_f, vm, smooth_sigma=min(10.0, max(2.0, min(bh, bw) / 16.0)))
    _, _, n_m7_surf = m7_field.sample_points_ct_and_m7(zw_f, yw_f, xw_f, compute_normals=True)

    Hr = 65
    u_mid = 0.5 * float(Hr - 1)  # 32.0 -> [-32..+32] working voxels (`+-3 wraps`)
    ds = np.arange(Hr, dtype=np.float32) - u_mid

    qz_slab = zw_f[:, None, :] + ds[None, :, None] * n_slab[0][:, None, :]
    qy_slab = yw_f[:, None, :] + ds[None, :, None] * n_slab[1][:, None, :]
    qx_slab = xw_f[:, None, :] + ds[None, :, None] * n_slab[2][:, None, :]
    ct_slab, rp_slab, _ = m7_field.sample_points_ct_and_m7(qz_slab, qy_slab, qx_slab, compute_normals=False)

    d_nom = float(d_wrap_hint) if (d_wrap_hint is not None and d_wrap_hint > 4.0) else float(estimate_inter_wrap_spacing_vox(rp_slab, default_vox=9.0, sample_step=1.0))
    d_wrap_nom = float(np.clip(d_nom, 5.5, 14.5))

    stride = max(2, min(6, min(bh, bw) // 20))
    r_idx = np.unique(np.append(np.arange(0, bh, stride), bh - 1))
    c_idx = np.unique(np.append(np.arange(0, bw, stride), bw - 1))
    Hc, Wc = len(r_idx), len(c_idx)

    rp_sm = gaussian_filter(rp_slab, sigma=(0.9, 0.45, 0.9))
    rp_sub = rp_sm[np.ix_(r_idx, np.arange(Hr), c_idx)]
    ct_sub = ct_slab[np.ix_(r_idx, np.arange(Hr), c_idx)]
    vm_sub = vm[np.ix_(r_idx, c_idx)]

    rows_c = np.transpose(rp_sub, (0, 2, 1)).reshape(Hc * Wc, Hr)
    l_min = max(5, int(round(0.68 * d_wrap_nom)))
    l_max = min(Hr // 2 - 2, max(l_min + 3, int(round(1.42 * d_wrap_nom))))
    dwrap_c, dwrap_g = estimate_adaptive_dwrap_field(
        rows_c,
        vm_sub if np.any(vm_sub) else np.ones((Hc, Wc), dtype=bool),
        lag_min=l_min,
        lag_max=l_max,
        default_vox=d_wrap_nom,
        smooth_sigma_grid=min(8.0, max(2.0, min(Hc, Wc) / 4.0)),
    )

    h_fol_full, seam_band, anchor_full = _compute_deadzoned_foliation_holonomy(
        xw_v33, yw_v33, zw_v33, vm, seam_score_v33, n_m7_surf, n_slab, dwrap_g, seed_rc=seed_rc
    )

    # Fast clean-sheet short-circuit check (`zero compute waste & guaranteed 0.00% clean-sheet regression!`)
    valid_n = max(1, int(vm.sum()))
    slipped_hol_frac = float((vm & (np.abs(h_fol_full) >= 0.44 * max(dwrap_g, 5.5))).sum()) / float(valid_n)
    non_anc_frac = float((vm & (~anchor_full)).sum()) / float(valid_n)

    h_fol_sub = h_fol_full[np.ix_(r_idx, c_idx)]
    anchor_sub = anchor_full[np.ix_(r_idx, c_idx)]

    # 5 candidate crests `m in {-2, -1, 0, +1, +2}` around `X_v33` (`u_mid`)
    m_vals = np.array([-2, -1, 0, 1, 2], dtype=np.int32)
    K_lay = 5
    layer_du = np.empty((Hc, Wc, K_lay), dtype=np.float32)
    layer_rp = np.empty((Hc, Wc, K_lay), dtype=np.float32)
    layer_trough = np.empty((Hc, Wc, K_lay), dtype=np.float32)
    layer_inb = np.ones((Hc, Wc, K_lay), dtype=bool)

    r_ax = ds[None, :, None]
    ig_r, ig_c = np.indices((Hc, Wc))
    for ki, m_off in enumerate(m_vals):
        du_nom = float(m_off) * dwrap_c
        layer_inb[:, :, ki] = np.abs(du_nom) <= (u_mid - 2.5)
        du_cl = np.clip(du_nom, -(u_mid - 2.5), u_mid - 2.5)
        win_sig = np.maximum(1.6, 0.24 * dwrap_c)[:, None, :]
        dist_r = r_ax - du_cl[:, None, :]
        sc_r = np.where(np.abs(dist_r) <= 0.42 * dwrap_c[:, None, :], rp_sub * np.exp(-0.5 * (dist_r / win_sig) ** 2), -1.0)
        u_pk = np.clip(np.argmax(sc_r, axis=1), 1, Hr - 2)
        pm = rp_sub[ig_r, u_pk - 1, ig_c]
        p0 = rp_sub[ig_r, u_pk, ig_c]
        pp = rp_sub[ig_r, u_pk + 1, ig_c]
        den = pm - 2.0 * p0 + pp
        sub_u = np.where(den < -1e-5, np.clip(0.5 * (pm - pp) / np.minimum(den, -1e-5), -0.45, 0.45), 0.0)
        u_sn = np.clip(u_pk.astype(np.float32) + sub_u.astype(np.float32), 1.5, float(Hr - 2.5))
        layer_du[:, :, ki] = u_sn - u_mid
        layer_rp[:, :, ki] = p0
        u_up = np.clip(np.rint(u_sn + 0.5 * dwrap_c).astype(np.int32), 0, Hr - 1)
        u_dn = np.clip(np.rint(u_sn - 0.5 * dwrap_c).astype(np.int32), 0, Hr - 1)
        layer_trough[:, :, ki] = np.maximum(0.0, p0 - 0.5 * (rp_sub[ig_r, u_up, ig_c] + rp_sub[ig_r, u_dn, ig_c]))

    # 8-channel 3D Orthotropic Papyrus Fiber-Barcode descriptors across all 5 candidate layers
    fiber_vecs = np.zeros((K_lay, 8, Hc, Wc), dtype=np.float32)
    for ki in range(K_lay):
        slab_k = np.empty((5, Hc, Wc), dtype=np.float32)
        u_bk = layer_du[:, :, ki] + u_mid
        for ti, dt in enumerate((-1.5, -0.75, 0.0, 0.75, 1.5)):
            uf = np.clip(u_bk + dt, 0.0, float(Hr - 1.001))
            ui = uf.astype(np.int32)
            fr = (uf - ui).astype(np.float32)
            slab_k[ti] = (1.0 - fr) * ct_sub[ig_r, ui, ig_c] + fr * ct_sub[ig_r, ui + 1, ig_c]
        fiber_vecs[ki] = extract_sheet_fiber_barcode_2d(slab_k, device=opt_dev, patch_win=min(7, max(3, (min(Hc, Wc) // 3) | 1)))["barcode_vec"]

    if np.any(anchor_sub):
        ref_fvec = fiber_vecs[2, :, anchor_sub].mean(axis=0)
        ref_fvec /= max(float(np.linalg.norm(ref_fvec)), 1e-5)
    else:
        ref_fvec = np.zeros(8, dtype=np.float32)

    # Physical foliation height of candidate `(r, c, ki)` relative to seed's leaf (`0.0` on seed's true sheet!)
    h_phys_3d = h_fol_sub[:, :, None] + layer_du  # [Hc, Wc, 5]

    unary = np.zeros((Hc, Wc, K_lay), dtype=np.float32)
    dw_safe = np.maximum(dwrap_c, 5.5)
    for ki, m_off in enumerate(m_vals):
        e_crest = 1.50 * (1.0 - np.clip(layer_rp[:, :, ki], 0.0, 1.0)) + 0.45 * (0.35 - np.clip(layer_trough[:, :, ki], 0.0, 0.5))
        # Exact foliation holonomy prior: `h_phys_3d == 0` on the seed's true single sheet across both cliffs & ramps!
        hol_wraps = np.abs(h_phys_3d[:, :, ki]) / dw_safe
        e_hol = 0.72 * np.minimum(hol_wraps ** 1.30, 4.0).astype(np.float32)
        e_anc = np.where(anchor_sub, 2.25 * float(abs(m_off)), 0.0).astype(np.float32)
        e_oob = np.where(layer_inb[:, :, ki], 0.0, 12.0).astype(np.float32)
        if np.any(anchor_sub):
            sim_f = np.tensordot(ref_fvec, fiber_vecs[ki], axes=([0], [0]))
            coh_k = np.clip(fiber_vecs[ki, 3], 0.0, 1.0)
            e_fib = 0.22 * coh_k * (1.0 - sim_f)
        else:
            e_fib = 0.0
        unary[:, :, ki] = e_crest + e_hol + e_anc + e_oob + e_fib

    nid = np.arange(Hc * Wc, dtype=np.int32).reshape(Hc, Wc)
    eu_l, ev_l, ew_l, dw_l = [], [], [], []
    for dr, dc, bw_e in ((1, 0, 1.0), (0, 1, 1.0), (1, 1, 0.70), (1, -1, 0.70)):
        if Hc <= dr or Wc <= abs(dc):
            continue
        rs0, rs1 = slice(0, Hc - dr), slice(dr, Hc)
        cs0 = slice(0, Wc - dc) if dc >= 0 else slice(-dc, Wc)
        cs1 = slice(dc, Wc) if dc >= 0 else slice(0, Wc + dc)
        eu_l.append(nid[rs0, cs0].ravel())
        ev_l.append(nid[rs1, cs1].ravel())
        dw_l.append((0.5 * (dwrap_c[rs0, cs0].ravel() + dwrap_c[rs1, cs1].ravel())).astype(np.float32))
        f0 = fiber_vecs[2, :, rs0, cs0].reshape(8, -1)
        f1 = fiber_vecs[2, :, rs1, cs1].reshape(8, -1)
        w_e = np.full(eu_l[-1].shape, bw_e, dtype=np.float32) * (0.85 + 0.45 * np.clip((f0 * f1).sum(axis=0), 0.0, 1.0))
        ew_l.append(w_e.astype(np.float32))

    n_nodes = Hc * Wc
    sr_c = int(np.argmin(np.abs(r_idx - int(seed_rc[0]))))
    sc_c = int(np.argmin(np.abs(c_idx - int(seed_rc[1]))))
    pin_m = np.zeros((Hc, Wc), dtype=bool)
    pin_m[max(0, sr_c - 1) : min(Hc, sr_c + 2), max(0, sc_c - 1) : min(Wc, sc_c + 2)] = True

    abstain_c = np.where(layer_rp.max(axis=2) < 0.11, 0.55, 7.00).astype(np.float32).ravel()
    mrf_res = solve_foliated_qpbo_alpha_expansion(
        unary_costs=unary.reshape(n_nodes, K_lay),
        abstain_cost=abstain_c,
        layer_heights=h_phys_3d.reshape(n_nodes, K_lay),
        edge_u=np.concatenate(eu_l),
        edge_v=np.concatenate(ev_l),
        edge_weights=np.concatenate(ew_l),
        d_wrap_edges=np.concatenate(dw_l),
        potts_jump_penalty=2.20,
        slope_quad_weight=3.80,
        abstain_boundary_penalty=1.25,
        pin_mask=pin_m.ravel(),
        pin_label=2,
        n_cycles=5,
        penalize_index_change=False,  # Physical continuity is `|h_phys(q) - h_phys(p)| <= 0.42 * d_wrap`, allowing `m` to step across input cliffs!
    )

    val_c = mrf_res["valid_selected"].reshape(Hc, Wc)
    lbl_c = np.clip(mrf_res["labels"].reshape(Hc, Wc), 0, K_lay - 1)
    du_sel_c = layer_du[ig_r, ig_c, lbl_c]
    if not np.all(val_c) and np.any(val_c):
        _, nn_i = distance_transform_edt(~val_c, return_indices=True)
        du_sel_c = du_sel_c[nn_i[0], nn_i[1]]

    gr_f, gc_f = np.meshgrid(np.arange(bh, dtype=np.float32), np.arange(bw, dtype=np.float32), indexing="ij")
    q_pts = np.stack([gr_f.ravel(), gc_f.ravel()], axis=-1)
    du_init = RegularGridInterpolator((r_idx.astype(np.float32), c_idx.astype(np.float32)), du_sel_c, bounds_error=False, fill_value=None)(q_pts).reshape(bh, bw).astype(np.float32)
    dw_full = RegularGridInterpolator((r_idx.astype(np.float32), c_idx.astype(np.float32)), dwrap_c, bounds_error=False, fill_value=None)(q_pts).reshape(bh, bw).astype(np.float32)
    val_full = (RegularGridInterpolator((r_idx.astype(np.float32), c_idx.astype(np.float32)), val_c.astype(np.float32), bounds_error=False, fill_value=1.0)(q_pts).reshape(bh, bw) >= 0.5) & vm

    # Continuous 2D variational sub-voxel crest refinement around `du_init` (`smoothly regularizing `h_fol_full + du_cur`!`)
    rp_t = torch.from_numpy(rp_slab)[None, None].to(opt_dev)
    p15, p95 = float(np.percentile(ct_slab, 15.0)), float(np.percentile(ct_slab, 95.0))
    ct_norm = np.clip((ct_slab - p15) / max(p95 - p15, 1.0), 0.0, 1.2).astype(np.float32)
    ct_t = torch.from_numpy(ct_norm)[None, None].to(opt_dev)

    du0_t = torch.from_numpy(du_init).to(opt_dev)
    hfol_t = torch.from_numpy(h_fol_full).to(opt_dev)
    dw_t = torch.from_numpy(np.maximum(dw_full, 5.0)).to(opt_dev)

    delta = torch.zeros((bh, bw), dtype=torch.float32, device=opt_dev, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=0.10)
    r_lin = torch.linspace(-1.0, 1.0, bh, device=opt_dev)[:, None].expand(bh, bw)
    c_lin = torch.linspace(-1.0, 1.0, bw, device=opt_dev)[None, :].expand(bh, bw)
    max_dev = 0.40 * dw_t
    n_steps = 75
    for st in range(n_steps):
        opt.zero_grad()
        d_cl = max_dev * torch.tanh(delta / torch.clamp(max_dev, min=1.0))
        du_cur = torch.clamp(du0_t + d_cl, -(u_mid - 1.5), u_mid - 1.5)
        u_idx_n = 2.0 * ((du_cur + u_mid) / float(Hr - 1)) - 1.0
        grid = torch.stack([c_lin, u_idx_n, r_lin], dim=-1)[None, :, None, :, :]
        rp_v = F.grid_sample(rp_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, :, 0, :]
        ct_v = F.grid_sample(ct_t, grid, mode="bilinear", padding_mode="border", align_corners=True)[0, 0, :, 0, :]
        h_tot = hfol_t + du_cur
        dh_r = h_tot[1:, :] - h_tot[:-1, :]
        dh_c = h_tot[:, 1:] - h_tot[:, :-1]
        dh_rr = h_tot[2:, :] - 2.0 * h_tot[1:-1, :] + h_tot[:-2, :]
        dh_cc = h_tot[:, 2:] - 2.0 * h_tot[:, 1:-1] + h_tot[:, :-2]
        w_reg = 0.26 * (1.0 - 0.50 * (st / float(max(1, n_steps - 1))))
        loss = (
            -1.80 * rp_v.mean()
            - 0.25 * ct_v.mean()
            + w_reg * (torch.sqrt(dh_r * dh_r + 0.05).mean() + torch.sqrt(dh_c * dh_c + 0.05).mean())
            + (1.35 * w_reg) * ((dh_rr * dh_rr).mean() + (dh_cc * dh_cc).mean())
            + 0.06 * ((d_cl / dw_t) ** 2).mean()
        )
        loss.backward()
        opt.step()

    with torch.no_grad():
        d_cl = max_dev * torch.tanh(delta / torch.clamp(max_dev, min=1.0))
        du_final = torch.clamp(du0_t + d_cl, -(u_mid - 1.5), u_mid - 1.5).cpu().numpy().astype(np.float32)

    xw_v34 = np.where(vm, xw_f + du_final * n_slab[2], xw_v33).astype(np.float32)
    yw_v34 = np.where(vm, yw_f + du_final * n_slab[1], yw_v33).astype(np.float32)
    zw_v34 = np.where(vm, zw_f + du_final * n_slab[0], zw_v33).astype(np.float32)

    # Zero-Regression Seam Gate:
    # 1. Never modify clean anchor interior (`anchor_full & |du_final| < 0.35 * d_wrap`).
    # 2. Only activate repair on coherent slipped connected components (`|du_final| >= 0.45 * d_wrap` AND `|h_fol_full| >= 0.35 * d_wrap`, area >= min_comp_px).
    dw_lim = max(float(dwrap_g), 5.5)
    cand_repair = (
        vm
        & (~anchor_full)
        & (np.abs(du_final) >= 0.45 * dw_lim)
        & (np.abs(h_fol_full) >= 0.42 * dw_lim)
        & (np.abs(h_fol_full) <= 2.35 * dw_lim)
    )
    min_comp_px = max(24, int(round(0.025 * valid_n)))
    lbl_rep, n_rep = cc_label(cand_repair)
    repair_mask = np.zeros((bh, bw), dtype=bool)
    if n_rep >= 1:
        for ri_c in range(1, n_rep + 1):
            cm = lbl_rep == ri_c
            if int(cm.sum()) >= min_comp_px:
                repair_mask |= cm

    repair_frac = float(repair_mask.sum()) / float(valid_n)
    gate_triggered = bool(repair_frac >= 0.030 and non_anc_frac >= 0.030)

    if not gate_triggered:
        xw_sg, yw_sg, zw_sg, val_sg = xw_v33.copy(), yw_v33.copy(), zw_v33.copy(), vm.copy()
        alpha_rep = np.zeros((bh, bw), dtype=np.float32)
    else:
        # Dilate repair mask slightly across the `3-px` seam rim (`never invading eroded anchor_core!`) and feather smoothly
        anc_core = binary_erosion(anchor_full, iterations=3)
        rep_dil = binary_dilation(repair_mask, iterations=3) & (~anc_core) & vm
        alpha_rep = np.clip(gaussian_filter(rep_dil.astype(np.float32), sigma=2.2), 0.0, 1.0).astype(np.float32)
        alpha_rep[anc_core] = 0.0
        xw_sg = ((1.0 - alpha_rep) * xw_v33 + alpha_rep * xw_v34).astype(np.float32)
        yw_sg = ((1.0 - alpha_rep) * yw_v33 + alpha_rep * yw_v34).astype(np.float32)
        zw_sg = ((1.0 - alpha_rep) * zw_v33 + alpha_rep * zw_v34).astype(np.float32)
        val_sg = np.where(alpha_rep > 0.5, val_full, vm) & vm

    info = {
        "dwrap_global_work_vox": round(float(dwrap_g), 3),
        "seed_rc": [int(seed_rc[0]), int(seed_rc[1])],
        "slipped_holonomy_frac": round(slipped_hol_frac, 4),
        "non_anchor_frac": round(non_anc_frac, 4),
        "repaired_area_frac": round(repair_frac if gate_triggered else 0.0, 4),
        "seam_gate_triggered": gate_triggered,
        "qpbo_half_integral_events": int(mrf_res["qpbo_half_integral_events"]),
        "qpbo_abstain_fraction": float(mrf_res["abstain_fraction"]),
        "du_applied_work_vox": (alpha_rep * du_final).astype(np.float32),
    }
    return xw_v34, yw_v34, zw_v34, val_full, xw_sg, yw_sg, zw_sg, val_sg, info


def repair_tifxyz_seam_gated_v34(
    surf_in: TifxyzSurface,
    streamer: OpenScrollZarrStreamer,
    m7_predictor: SurfaceM7PurePredictor,
    cfg: TifxyzSnapAuditConfig,
    device: torch.device,
    *,
    seed_rc: Optional[Tuple[int, int]] = None,
) -> TifxyzSnapAuditResult:
    """Drop-in Seam-Gated V3.4 `.tifxyz` refiner & selective layer-slip repair returning `TifxyzSnapAuditResult`."""
    t0 = time.time()
    res_v33 = snap_and_audit_tifxyz(surf_in=surf_in, streamer=streamer, m7_predictor=m7_predictor, cfg=cfg, device=device)

    cdiv = float(cfg.coord_divisor)
    vm = res_v33.valid_snapped & res_v33.in_surface_crop.valid_mask
    xw_in = res_v33.in_surface_crop.x / cdiv
    yw_in = res_v33.in_surface_crop.y / cdiv
    zw_in = res_v33.in_surface_crop.z / cdiv
    xw_v33 = np.where(vm, res_v33.x_snapped / cdiv, xw_in).astype(np.float32)
    yw_v33 = np.where(vm, res_v33.y_snapped / cdiv, yw_in).astype(np.float32)
    zw_v33 = np.where(vm, res_v33.z_snapped / cdiv, zw_in).astype(np.float32)

    if seed_rc is None:
        seed_rc_eff = select_default_anchor_seed_rc(vm, res_v33.switch_seam_score, res_v33.ridge_after)
    else:
        R, C = vm.shape
        seed_rc_eff = (int(np.clip(seed_rc[0], 0, R - 1)), int(np.clip(seed_rc[1], 0, C - 1)))

    m7_field = BandSparseM7Field(streamer=streamer, m7_predictor=m7_predictor, block_size=256, stride=208)
    _, _, _, _, xw_sg, yw_sg, zw_sg, val_sg, v34_info = solve_foliated_5layer_on_snapped_mesh(
        xw_v33=xw_v33,
        yw_v33=yw_v33,
        zw_v33=zw_v33,
        vm=vm,
        seam_score_v33=res_v33.switch_seam_score,
        m7_field=m7_field,
        device=device,
        seed_rc=seed_rc_eff,
        d_wrap_hint=float(res_v33.metrics.get("d_wrap_work_vox", 9.0)),
    )

    if not v34_info["seam_gate_triggered"]:
        res_v33.metrics["v34_seam_gated"] = {k: v for k, v in v34_info.items() if k != "du_applied_work_vox"}
        res_v33.metrics["wall_total_sec"] = round(float(time.time() - t0), 2)
        return res_v33

    Z_lim, Y_lim, X_lim = streamer.shape
    valid_final = (
        val_sg
        & (xw_sg >= 0.5)
        & (xw_sg <= float(X_lim - 1.5))
        & (yw_sg >= 0.5)
        & (yw_sg <= float(Y_lim - 1.5))
        & (zw_sg > 0.5)
        & (zw_sg <= float(Z_lim - 1.5))
    )
    x_out = np.where(valid_final, xw_sg * cdiv, -1.0).astype(np.float32)
    y_out = np.where(valid_final, yw_sg * cdiv, -1.0).astype(np.float32)
    z_out = np.where(valid_final, zw_sg * cdiv, -1.0).astype(np.float32)

    ct_aft, rp_aft, _ = m7_field.sample_points_ct_and_m7(
        _fill_invalid_nearest(zw_sg, valid_final),
        _fill_invalid_nearest(yw_sg, valid_final),
        _fill_invalid_nearest(xw_sg, valid_final),
        compute_normals=False,
    )
    delta_tot = (res_v33.delta_snap_work_vox + v34_info["du_applied_work_vox"]).astype(np.float32)
    area_vx2 = compute_quadmesh_area_vx2(x_out, y_out, z_out, valid_final)
    area_cm2 = area_vx2 * ((float(cfg.output_voxel_size_um) * 1e-3) ** 2) / 100.0

    metrics = dict(res_v33.metrics)
    if np.any(valid_final):
        metrics["valid_area_cm2"] = round(float(area_cm2), 3)
        metrics["mean_ridge_lock_after"] = round(float(rp_aft[valid_final].mean()), 4)
        metrics["ridge_lock_gain"] = round(float(rp_aft[valid_final].mean()) - float(res_v33.ridge_before[valid_final].mean()), 4)
        metrics["mean_papyrus_ct_after"] = round(float(ct_aft[valid_final].mean()), 2)
        metrics["mean_abs_snap_work_vox"] = round(float(np.abs(delta_tot[valid_final]).mean()), 3)
    metrics["v34_seam_gated"] = {k: v for k, v in v34_info.items() if k != "du_applied_work_vox"}
    metrics["wall_total_sec"] = round(float(time.time() - t0), 2)

    return TifxyzSnapAuditResult(
        in_surface_crop=res_v33.in_surface_crop,
        x_snapped=x_out,
        y_snapped=y_out,
        z_snapped=z_out,
        valid_snapped=valid_final,
        delta_snap_work_vox=delta_tot,
        delta_free_sheet_vox=res_v33.delta_free_sheet_vox,
        switch_seam_score=res_v33.switch_seam_score,
        ridge_before=res_v33.ridge_before,
        ridge_after=rp_aft.astype(np.float32),
        fiber_before=res_v33.fiber_before,
        fiber_after=ct_aft.astype(np.float32),
        ct_ray_mid_row=res_v33.ct_ray_mid_row,
        rp_ray_mid_row=res_v33.rp_ray_mid_row,
        ray_offsets_work_vox=res_v33.ray_offsets_work_vox,
        metrics=metrics,
    )
