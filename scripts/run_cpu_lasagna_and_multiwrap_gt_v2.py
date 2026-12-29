"""Zero-GPU Pure-CPU Benchmark Suite (`v2`) for `vc-cycle-sheet` ($20,000 Monthly Progress Prize).

Runs 100% on CPU (`NumPy` + `SciPy`) strictly on already-public Herculaneum scrolls (`PHercParis4`,
`PHerc0139`, `PHerc1667`, `PHerc0172`), evaluating:
  1. Direct head-to-head against Official `ScrollPrize/villa` `lasagna.offset_ct_snap` (`v0.2.0rc7`,
     `snap_to_paper` + `regularize_within_paper`) on:
       (a) All 9 real official public `.tifxyz` segments (`77.45 cm^2`) using 100% M7-independent raw CT
           metrics (`Raw CT Papyrus Intensity`, `Otsu Air-Gap Dropout %`, `High-Freq Fiber Contrast`,
           `Normal Roughness`), plus side-by-side CT Fiber + XY Cross-Section figures (`34_prizes.md` §Progress).
       (b) Controlled Ground-Truth Sub-Voxel Wiggle Recovery (`RMSE` in `um`) across 3 public scrolls.
  2. Multi-Wrap Official Human Ground-Truth Sheet-Identity Verification across 23 official `.tifxyz` wraps
     (`PHercParis4 w00..w09`, `PHerc0139 w016..w044`, `PHerc1667 w013..w031`) + complete 8-corridor
     Requested vs Box vs Valid Retained Area breakdown.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from vc_cycle_sheet.tifxyz_io import TifxyzSurface, read_vc3d_tifxyz, write_vc3d_tifxyz_from_xyz
from vc_cycle_sheet.variational_core import compute_smooth_quadmesh_normals, crop_tifxyz_high_density_roi
from vc_cycle_sheet.zarr_stream import OpenScrollZarrStreamer

S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"

M2_NPZ_NAMES = [
    "aligned__pherc0139-w016.npz",
    "aligned__pherc0139-w017.npz",
    "aligned__pherc0139-w029.npz",
    "aligned__pherc1667-w013.npz",
    "aligned__pherc1667-w028.npz",
    "aligned__pherc1667-w031.npz",
    "aligned__phercparis4-w01.npz",
    "aligned__phercparis4-w03.npz",
    "aligned__phercparis4-w06.npz",
]


def _fill_invalid_2d(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if np.all(valid) or not np.any(valid):
        return arr.astype(np.float32, copy=True)
    _, idx = distance_transform_edt(~valid, return_indices=True)
    return arr[idx[0], idx[1]].astype(np.float32)


def _load_public_npz_as_tifxyz(npz_path: Path) -> Tuple[TifxyzSurface, Dict[str, Any]]:
    with np.load(npz_path, allow_pickle=True) as z:
        mx = z["mesh_x"].astype(np.float32)
        my = z["mesh_y"].astype(np.float32)
        mz = z["mesh_z"].astype(np.float32)
        meta_orig = json.loads(str(z["meta_json"]))
        spec = json.loads(str(z["spec_json"]))
    valid = np.isfinite(mx) & np.isfinite(my) & np.isfinite(mz) & (mx >= 0.0) & (my >= 0.0) & (mz > 0.0)
    mx = np.where(valid, mx, -1.0).astype(np.float32)
    my = np.where(valid, my, -1.0).astype(np.float32)
    mz = np.where(valid, mz, -1.0).astype(np.float32)
    meta = dict(meta_orig)
    if "scale" not in meta:
        meta["scale"] = [0.05, 0.05]
    return TifxyzSurface(x=mx, y=my, z=mz, valid_mask=valid, meta=meta, extra_channels={}), spec


def _sample_ct_slab_mean(vol_u8: np.ndarray, org_xyz: np.ndarray, xw: np.ndarray, yw: np.ndarray, zw: np.ndarray, n_zyx: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Sample `+-0.5` working-voxel 3-layer trilinear CT fiber slab (100% M7-independent)."""
    R, C = xw.shape
    acc = np.zeros((R, C), dtype=np.float32)
    ox, oy, oz = float(org_xyz[0]), float(org_xyz[1]), float(org_xyz[2])
    for dd in (-0.5, 0.0, 0.5):
        pz = np.where(valid, zw + dd * n_zyx[0] - oz, 0.0)
        py = np.where(valid, yw + dd * n_zyx[1] - oy, 0.0)
        px = np.where(valid, xw + dd * n_zyx[2] - ox, 0.0)
        vals = map_coordinates(vol_u8, [pz.ravel(), py.ravel(), px.ravel()], order=1, mode="nearest").reshape(R, C)
        acc += vals.astype(np.float32) / 3.0
    return np.where(valid, acc, 0.0)


def _run_official_lasagna_ct_snap(
    lasagna_mod: Any,
    xw: np.ndarray,
    yw: np.ndarray,
    zw: np.ndarray,
    valid: np.ndarray,
    vol_u8: np.ndarray,
    org_xyz: np.ndarray,
    cdiv: float,
    step_rc_w: Tuple[float, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Invoke official `ScrollPrize/villa` `lasagna.offset_ct_snap` (`snap_to_paper` + `regularize_within_paper`)
    with length parameters scaled cleanly from `2.4 um` L0 scan voxels to working Zarr voxels (`/ cdiv`).
    """
    xf = _fill_invalid_2d(xw, valid)
    yf = _fill_invalid_2d(yw, valid)
    zf = _fill_invalid_2d(zw, valid)
    P = np.stack([xf, yf, zf], axis=-1).astype(np.float32)  # (R, C, 3) in (x, y, z)

    p_las = dict(lasagna_mod.PARAMS)
    max_step_w = max(1.0, float(max(step_rc_w[0], step_rc_w[1])))
    p_las["reach_vox"] = max(10, int(round(60.0 / max(1.0, cdiv))))
    p_las["profile_smooth_vox"] = max(0.65, 1.2 / max(1.0, cdiv))
    p_las["ridge_prominence"] = 5.5
    p_las["anchor_snap_vox"] = max(2.6, 8.0 / max(1.0, cdiv))
    p_las["follow_tol_vox"] = max(2.6, 8.0 / max(1.0, cdiv))
    p_las["island_step_vox"] = max(9.5, 2.25 * max_step_w)
    p_las["consensus_tol_vox"] = max(2.6, 8.0 / max(1.0, cdiv))
    p_las["smooth_max_shift_vox"] = max(1.5, 4.0 / max(1.0, cdiv))

    t0 = time.time()
    s1 = lasagna_mod.snap_to_paper(P, vol_u8, org_xyz, params=p_las)
    Q_reg = lasagna_mod.regularize_within_paper(
        s1,
        s1.snapped,
        s1.state,
        s1.inside & valid,
        vol_u8,
        org_xyz,
        float(s1.threshold),
        params=p_las,
    )
    dt = time.time() - t0
    placed = valid & (s1.state > 0)
    xl = np.where(placed, Q_reg[..., 0], xw).astype(np.float32)
    yl = np.where(placed, Q_reg[..., 1], yw).astype(np.float32)
    zl = np.where(placed, Q_reg[..., 2], zw).astype(np.float32)
    return xl, yl, zl, placed, float(s1.threshold)


def _fiber_metrics_ct_only(fib: np.ndarray, valid: np.ndarray, otsu_thr: float) -> Dict[str, float]:
    vals = fib[valid]
    lap = np.abs(gaussian_filter(fib, sigma=0.8) - gaussian_filter(fib, sigma=3.0))
    air_drop = float((vals < max(18.0, 0.88 * otsu_thr)).mean()) if vals.size > 0 else 0.0
    return {
        "mean_ct_intensity": round(float(vals.mean()), 2) if vals.size > 0 else 0.0,
        "ct_otsu_airgap_dropout_frac": round(air_drop, 4),
        "ct_fiber_highfreq_sharpness": round(float(lap[valid].mean()), 3) if vals.size > 0 else 0.0,
    }


def _mesh_normal_roughness_um(xw: np.ndarray, yw: np.ndarray, zw: np.ndarray, x0: np.ndarray, y0: np.ndarray, z0: np.ndarray, n_zyx: np.ndarray, valid: np.ndarray, work_um: float) -> float:
    disp = (zw - z0) * n_zyx[0] + (yw - y0) * n_zyx[1] + (xw - x0) * n_zyx[2]
    d2r = disp[2:, 1:-1] - 2.0 * disp[1:-1, 1:-1] + disp[:-2, 1:-1]
    d2c = disp[1:-1, 2:] - 2.0 * disp[1:-1, 1:-1] + disp[1:-1, :-2]
    m = valid[1:-1, 1:-1]
    if not np.any(m):
        return 0.0
    return round(float(np.sqrt(np.mean((d2r[m] ** 2) + (d2c[m] ** 2))) * work_um), 3)


def run_part1_lasagna_head_to_head(
    extracted_root: Path,
    v1_out_root: Path,
    out_dir: Path,
    lasagna_mod: Any,
) -> Dict[str, Any]:
    seg_npz_dir = extracted_root / "gold_29_bundles/gold_29_segments"
    if not seg_npz_dir.is_dir():
        seg_npz_dir = extracted_root / "gold_24_clean_bundles/gold_29_segments"
    s3_cache_root = v1_out_root / "_s3_chunk_cache_m2"
    m2_v1_dir = v1_out_root / "mode2_real_public_tifxyz"
    fig_dir = out_dir / "figures_mode2_lasagna_vs_ours"
    fig_dir.mkdir(parents=True, exist_ok=True)

    real_records: List[Dict[str, Any]] = []
    showcase_panels: List[Dict[str, Any]] = []

    for fname in M2_NPZ_NAMES:
        surf_full, spec = _load_public_npz_as_tifxyz(seg_npz_dir / fname)
        label_name = str(spec["label_name"])
        scroll_id = str(spec["scroll_id"])
        vol_name = str(spec["s3_vol_name"])
        zlv = str(spec["zarr_level"])
        cdiv = float(spec["coord_divisor"])
        work_um = float(spec["voxel_size_um"])

        surf_orig, _ = crop_tifxyz_high_density_roi(surf_full, 560, 680)
        surf_ours = read_vc3d_tifxyz(m2_v1_dir / label_name / f"{label_name}_snapped.tifxyz")
        vm = surf_orig.valid_mask & surf_ours.valid_mask
        R, C = surf_orig.shape

        xw0, yw0, zw0 = surf_orig.x / cdiv, surf_orig.y / cdiv, surf_orig.z / cdiv
        xwo, ywo, zwo = surf_ours.x / cdiv, surf_ours.y / cdiv, surf_ours.z / cdiv
        n_zyx, _, _ = compute_smooth_quadmesh_normals(xw0, yw0, zw0, vm)

        streamer = OpenScrollZarrStreamer(
            zarr_source=extracted_root / f"zarr_volumes/{scroll_id}/volumes/{vol_name}/{zlv}",
            s3_fallback_url=f"{S3_BASE}/{scroll_id}/volumes/{vol_name}/{zlv}",
            cache_dir=s3_cache_root / f"{scroll_id}_{zlv}",
            max_workers=24,
        )
        Z_lim, Y_lim, X_lim = streamer.shape
        pad_w = 22
        oz = max(0, int(math.floor(float(zw0[vm].min()))) - pad_w)
        z1 = min(Z_lim, int(math.ceil(float(zw0[vm].max()))) + pad_w)
        oy = max(0, int(math.floor(float(yw0[vm].min()))) - pad_w)
        y1 = min(Y_lim, int(math.ceil(float(yw0[vm].max()))) + pad_w)
        ox = max(0, int(math.floor(float(xw0[vm].min()))) - pad_w)
        x1 = min(X_lim, int(math.ceil(float(xw0[vm].max()))) + pad_w)

        vol_u8 = streamer.read_box(oz, z1, oy, y1, ox, x1)
        org_xyz = np.array([float(ox), float(oy), float(oz)], dtype=np.float64)
        step_rc_w = (surf_orig.step_col_row_vx[1] / cdiv, surf_orig.step_col_row_vx[0] / cdiv)

        xwl, ywl, zwl, placed_las, otsu_thr = _run_official_lasagna_ct_snap(
            lasagna_mod, xw0, yw0, zw0, vm, vol_u8, org_xyz, cdiv=cdiv, step_rc_w=step_rc_w
        )

        fib_orig = _sample_ct_slab_mean(vol_u8, org_xyz, xw0, yw0, zw0, n_zyx, vm)
        fib_las = _sample_ct_slab_mean(vol_u8, org_xyz, xwl, ywl, zwl, n_zyx, vm)
        fib_ours = _sample_ct_slab_mean(vol_u8, org_xyz, xwo, ywo, zwo, n_zyx, vm)

        m_orig = _fiber_metrics_ct_only(fib_orig, vm, otsu_thr)
        m_las = _fiber_metrics_ct_only(fib_las, vm, otsu_thr)
        m_ours = _fiber_metrics_ct_only(fib_ours, vm, otsu_thr)

        rec = {
            "segment_id": label_name,
            "scroll_id": scroll_id,
            "lasagna_placed_frac": round(float(placed_las[vm].mean()), 4),
            "otsu_ct_paper_threshold": round(otsu_thr, 2),
            "original_mesh": m_orig,
            "official_lasagna_ct_snap": {
                **m_las,
                "normal_roughness_um": _mesh_normal_roughness_um(xwl, ywl, zwl, xw0, yw0, zw0, n_zyx, vm, work_um),
            },
            "vc_cycle_sheet_ours": {
                **m_ours,
                "normal_roughness_um": _mesh_normal_roughness_um(xwo, ywo, zwo, xw0, yw0, zw0, n_zyx, vm, work_um),
            },
        }
        real_records.append(rec)
        print(
            f"[CPU-Mode2] {label_name}: AirGapDrop Orig={m_orig['ct_otsu_airgap_dropout_frac']:.3f} | "
            f"Lasagna={m_las['ct_otsu_airgap_dropout_frac']:.3f} | Ours={m_ours['ct_otsu_airgap_dropout_frac']:.3f} | "
            f"CT Mean {m_orig['mean_ct_intensity']:.1f} / {m_las['mean_ct_intensity']:.1f} / {m_ours['mean_ct_intensity']:.1f}",
            flush=True,
        )

        if label_name in ("phercparis4-w01", "pherc0139-w016", "pherc1667-w028"):
            # Sample normal-ray cross section along central row `r_mid` for side-by-side XY section!
            r_mid = R // 2
            ray_d = np.linspace(-10.0, 10.0, 41, dtype=np.float32)
            pz_s = zw0[r_mid][None, :] + ray_d[:, None] * n_zyx[0, r_mid][None, :] - float(oz)
            py_s = yw0[r_mid][None, :] + ray_d[:, None] * n_zyx[1, r_mid][None, :] - float(oy)
            px_s = xw0[r_mid][None, :] + ray_d[:, None] * n_zyx[2, r_mid][None, :] - float(ox)
            sec_ct = map_coordinates(vol_u8, [pz_s.ravel(), py_s.ravel(), px_s.ravel()], order=1, mode="nearest").reshape(len(ray_d), C)
            d_las_mid = (zwl[r_mid] - zw0[r_mid]) * n_zyx[0, r_mid] + (ywl[r_mid] - yw0[r_mid]) * n_zyx[1, r_mid] + (xwl[r_mid] - xw0[r_mid]) * n_zyx[2, r_mid]
            d_our_mid = (zwo[r_mid] - zw0[r_mid]) * n_zyx[0, r_mid] + (ywo[r_mid] - yw0[r_mid]) * n_zyx[1, r_mid] + (xwo[r_mid] - xw0[r_mid]) * n_zyx[2, r_mid]
            showcase_panels.append({
                "label": label_name,
                "scroll": scroll_id,
                "fib_orig": fib_orig,
                "fib_las": fib_las,
                "fib_ours": fib_ours,
                "sec_ct": sec_ct,
                "ray_d_um": ray_d * work_um,
                "d_las_um": np.where(vm[r_mid], d_las_mid * work_um, np.nan),
                "d_our_um": np.where(vm[r_mid], d_our_mid * work_um, np.nan),
                "rec": rec,
            })

    # Render Side-by-Side CT Papyrus Fiber + Normal Cross-Section Comparison Figure (`3 rows x 4 cols`)
    if showcase_panels:
        fig, axes = plt.subplots(len(showcase_panels), 4, figsize=(20.0, 4.6 * len(showcase_panels)), dpi=175)
        if len(showcase_panels) == 1:
            axes = axes[None, :]
        for ri, sp in enumerate(showcase_panels):
            vmin, vmax = np.percentile(sp["fib_ours"][sp["fib_ours"] > 0], [3.0, 99.0])
            rc = sp["rec"]
            for ci, (im, ttl, sub_m) in enumerate([
                (sp["fib_orig"], f"{sp['label']} · Original .tifxyz", rc["original_mesh"]),
                (sp["fib_las"], f"Official Lasagna CT Snap (v0.2.0rc7)", rc["official_lasagna_ct_snap"]),
                (sp["fib_ours"], f"vc-cycle-sheet (2D Coupled + Weingarten)", rc["vc_cycle_sheet_ours"]),
            ]):
                ax = axes[ri, ci]
                ax.imshow(im, cmap="gray", vmin=vmin, vmax=vmax, aspect="auto")
                ax.set_title(
                    f"{ttl}\nCT={sub_m['mean_ct_intensity']:.1f} | AirGapDrop={100*sub_m['ct_otsu_airgap_dropout_frac']:.1f}%",
                    fontsize=9.2,
                    fontweight="bold",
                )
                ax.set_xticks([])
                ax.set_yticks([])

            ax_s = axes[ri, 3]
            c_len = sp["sec_ct"].shape[1]
            c0_z, c1_z = int(0.15 * c_len), int(0.85 * c_len)
            ax_s.imshow(
                sp["sec_ct"][:, c0_z:c1_z],
                cmap="gray",
                aspect="auto",
                extent=[c0_z, c1_z, float(sp["ray_d_um"][-1]), float(sp["ray_d_um"][0])],
            )
            xs_c = np.arange(c0_z, c1_z)
            ax_s.axhline(0.0, color="#ff9f1c", ls="--", lw=1.3, label="Original (d=0)")
            ax_s.plot(xs_c, sp["d_las_um"][c0_z:c1_z], color="#00bbf9", lw=1.5, alpha=0.9, label="Lasagna Snap")
            ax_s.plot(xs_c, sp["d_our_um"][c0_z:c1_z], color="#38ff62", lw=2.0, label="vc-cycle-sheet (Ours)")
            ax_s.set_title(f"{sp['label']} · Central Normal CT Section (µm)", fontsize=9.2, fontweight="bold")
            ax_s.set_ylabel("Normal Offset (µm)")
            ax_s.legend(loc="upper right", fontsize=7.5)

        fig.suptitle(
            "Real Official Public .tifxyz Refinement: Raw CT Papyrus Fibers & Normal Cross-Sections (Original vs Official Lasagna vs vc-cycle-sheet)",
            fontsize=12.0,
            fontweight="bold",
            y=0.995,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.98])
        fig.savefig(fig_dir / "fig_v2_mode2_lasagna_vs_ours_ct_fibers.png", bbox_inches="tight")
        plt.close(fig)

    # Controlled Ground-Truth Sub-Voxel Wiggle Recovery (`Lasagna` vs `vc-cycle-sheet`)
    gt_targets = ["pherc0139-w016", "pherc1667-w028", "phercparis4-w01"]
    v1_gt_list = json.loads((v1_out_root / "mode2_gt_records.json").read_text(encoding="utf-8"))
    v1_gt_map = {g["segment_id"]: g for g in v1_gt_list}
    gt_wiggle_comp: List[Dict[str, Any]] = []

    for label_name in gt_targets:
        _, spec = _load_public_npz_as_tifxyz(seg_npz_dir / f"aligned__{label_name}.npz")
        scroll_id = str(spec["scroll_id"])
        vol_name = str(spec["s3_vol_name"])
        zlv = str(spec["zarr_level"])
        cdiv = float(spec["coord_divisor"])
        work_um = float(spec["voxel_size_um"])

        clean_full = read_vc3d_tifxyz(m2_v1_dir / label_name / f"{label_name}_snapped.tifxyz")
        clean_surf, _ = crop_tifxyz_high_density_roi(clean_full, 440, 560)
        R, C = clean_surf.shape
        vm = clean_surf.valid_mask
        xwc, ywc, zwc = clean_surf.x / cdiv, clean_surf.y / cdiv, clean_surf.z / cdiv
        n_zyx, _, _ = compute_smooth_quadmesh_normals(xwc, ywc, zwc, vm)

        rr, cc = np.meshgrid(np.arange(R, dtype=np.float32), np.arange(C, dtype=np.float32), indexing="ij")
        gt_wiggle_w = (1.95 * np.sin(2.0 * math.pi * cc / 44.0) * np.cos(2.0 * math.pi * rr / 38.0) + 0.65 * np.sin(2.0 * math.pi * cc / 17.0)).astype(np.float32)
        xww = np.where(vm, xwc + gt_wiggle_w * n_zyx[2], xwc)
        yww = np.where(vm, ywc + gt_wiggle_w * n_zyx[1], ywc)
        zww = np.where(vm, zwc + gt_wiggle_w * n_zyx[0], zwc)

        streamer = OpenScrollZarrStreamer(
            zarr_source=extracted_root / f"zarr_volumes/{scroll_id}/volumes/{vol_name}/{zlv}",
            s3_fallback_url=f"{S3_BASE}/{scroll_id}/volumes/{vol_name}/{zlv}",
            cache_dir=s3_cache_root / f"{scroll_id}_{zlv}",
            max_workers=24,
        )
        Z_lim, Y_lim, X_lim = streamer.shape
        pad_w = 22
        oz = max(0, int(math.floor(float(zww[vm].min()))) - pad_w)
        z1 = min(Z_lim, int(math.ceil(float(zww[vm].max()))) + pad_w)
        oy = max(0, int(math.floor(float(yww[vm].min()))) - pad_w)
        y1 = min(Y_lim, int(math.ceil(float(yww[vm].max()))) + pad_w)
        ox = max(0, int(math.floor(float(xww[vm].min()))) - pad_w)
        x1 = min(X_lim, int(math.ceil(float(xww[vm].max()))) + pad_w)
        vol_u8 = streamer.read_box(oz, z1, oy, y1, ox, x1)
        org_xyz = np.array([float(ox), float(oy), float(oz)], dtype=np.float64)
        step_rc_w = (clean_surf.step_col_row_vx[1] / cdiv, clean_surf.step_col_row_vx[0] / cdiv)

        xwl, ywl, zwl, placed_las, _ = _run_official_lasagna_ct_snap(
            lasagna_mod, xww, yww, zww, vm, vol_u8, org_xyz, cdiv=cdiv, step_rc_w=step_rc_w
        )
        err_las_w = np.sqrt((xwl - xwc) ** 2 + (ywl - ywc) ** 2 + (zwl - zwc) ** 2)
        rmse_bef_um = float(np.sqrt(np.mean((gt_wiggle_w[vm] * work_um) ** 2)))
        rmse_las_um = float(np.sqrt(np.mean((err_las_w[vm] * work_um) ** 2)))
        rmse_ours_um = float(v1_gt_map[label_name]["wiggle_rmse_after_um"])

        gt_rec = {
            "segment_id": label_name,
            "scroll_id": scroll_id,
            "wiggle_rmse_before_um": round(rmse_bef_um, 2),
            "wiggle_rmse_lasagna_um": round(rmse_las_um, 2),
            "wiggle_rmse_vc_cycle_sheet_um": round(rmse_ours_um, 2),
            "lasagna_placed_frac": round(float(placed_las[vm].mean()), 4),
            "lasagna_error_reduction_pct": round(100.0 * (1.0 - rmse_las_um / max(rmse_bef_um, 1e-4)), 2),
            "vc_cycle_sheet_error_reduction_pct": round(100.0 * (1.0 - rmse_ours_um / max(rmse_bef_um, 1e-4)), 2),
        }
        gt_wiggle_comp.append(gt_rec)
        print(f"[CPU-GT-Wiggle] {label_name}: {gt_rec}", flush=True)

    return {
        "mode2_9segments_lasagna_vs_ours": real_records,
        "mode2_gt_wiggle_lasagna_vs_ours": gt_wiggle_comp,
    }


def run_part2_area_table_and_multiwrap_gt_audit(
    extracted_root: Path,
    v1_out_root: Path,
) -> Dict[str, Any]:
    """Extract complete 8-corridor area breakdown AND evaluate multi-wrap official human ground-truth
    sheet identity across all 23 official `.tifxyz` wraps of PHercParis4, PHerc0139, and PHerc1667.
    """
    m1_sum = json.loads((v1_out_root / "mode1_summary.json").read_text(encoding="utf-8"))
    area_rows: List[Dict[str, Any]] = []
    for c in m1_sum["cases"]:
        mc = c["metrics"]
        req_cm2 = float(mc["corridor_nominal_cm2"])
        box_cm2 = float(mc["corridor_box_cm2"])
        val_cm2 = float(mc["unwrapped_valid_area_cm2"])
        area_rows.append({
            "segment_id": c["segment_id"],
            "scroll_id": c.get("scroll_id", c["segment_id"].split("_")[0]),
            "requested_nominal_cm2": round(req_cm2, 3),
            "in_volume_box_cm2": round(box_cm2, 3),
            "retained_valid_cm2": round(val_cm2, 3),
            "retention_vs_in_volume_pct": round(100.0 * val_cm2 / max(box_cm2, 1e-4), 2),
            "abstained_pct": round(100.0 * max(0.0, 1.0 - val_cm2 / max(box_cm2, 1e-4)), 2),
            "local_jump_edges": int(mc["variational_2d_cycle"]["wrap_jump_edges"]),
            "greedy_1d_jump_edges": int(mc["greedy_1d_snap"]["wrap_jump_edges"]),
            "mean_ridge_lock": float(mc["variational_2d_cycle"]["mean_sheet_ridge_lock"]),
        })

    # Build per-scroll multi-wrap human GT KD-trees from `gold_29_segments`
    seg_npz_dir = extracted_root / "gold_29_bundles/gold_29_segments"
    if not seg_npz_dir.is_dir():
        seg_npz_dir = extracted_root / "gold_24_clean_bundles/gold_29_segments"

    by_scroll_wraps: Dict[str, List[Tuple[str, cKDTree, float]]] = {}
    for npz_p in sorted(seg_npz_dir.glob("*.npz")):
        surf_gt, spec = _load_public_npz_as_tifxyz(npz_p)
        sc_id = str(spec["scroll_id"])
        if sc_id not in ("PHercParis4", "PHerc0139", "PHerc1667"):
            continue
        cdiv = float(spec["coord_divisor"])
        work_um = float(spec["voxel_size_um"])
        vm = surf_gt.valid_mask
        # Subsample every 2nd vertex (`~10` work-vox lateral pitch) for ultra-fast exact 3D KDTree queries
        pts_zyx = np.stack([surf_gt.z[::2, ::2], surf_gt.y[::2, ::2], surf_gt.x[::2, ::2]], axis=-1)[vm[::2, ::2]] / cdiv
        if len(pts_zyx) < 100:
            continue
        by_scroll_wraps.setdefault(sc_id, []).append((str(spec["label_name"]), cKDTree(pts_zyx), work_um))

    multiwrap_overlap_audit: List[Dict[str, Any]] = []
    m1_dir = v1_out_root / "mode1_large_area_unwraps"
    for row in area_rows:
        seg_id = row["segment_id"]
        sc_id = row["scroll_id"]
        if sc_id not in by_scroll_wraps:
            continue
        tif_p = m1_dir / seg_id / f"{seg_id}.tifxyz"
        if not tif_p.is_dir():
            continue
        surf_t = read_vc3d_tifxyz(tif_p)
        cdiv = 4.0
        vm = surf_t.valid_mask
        q_pts = np.stack([surf_t.z[vm], surf_t.y[vm], surf_t.x[vm]], axis=-1) / cdiv
        wraps = by_scroll_wraps[sc_id]
        work_um = wraps[0][2]

        dists = np.stack([tree.query(q_pts, k=1, workers=-1)[0] for _, tree, _ in wraps], axis=0)  # (W_gt, N_pts)
        min_w_idx = np.argmin(dists, axis=0)
        min_d_vox = dists[min_w_idx, np.arange(len(q_pts))]
        # Vertices falling inside the annotated human GT volume envelope (`within 4.5 work vox ~ 43 um` of ANY annotated wrap)
        in_gt_env = min_d_vox <= 4.5
        n_env = int(in_gt_env.sum())
        if n_env >= 50:
            counts_w = np.bincount(min_w_idx[in_gt_env], minlength=len(wraps))
            dom_idx = int(np.argmax(counts_w))
            same_sheet_frac = float(counts_w[dom_idx]) / float(n_env)
            wrong_sheet_frac = 1.0 - same_sheet_frac
            dom_name = wraps[dom_idx][0]
            med_dist_um = float(np.median(min_d_vox[in_gt_env]) * work_um)
        else:
            dom_name = "outside_annotated_wrap_subset"
            same_sheet_frac = None
            wrong_sheet_frac = None
            med_dist_um = None

        multiwrap_overlap_audit.append({
            "segment_id": seg_id,
            "scroll_id": sc_id,
            "num_gt_wraps_in_scroll": len(wraps),
            "vertices_inside_gt_envelope": n_env,
            "dominant_gt_wrap": dom_name,
            "gt_same_sheet_frac": round(same_sheet_frac, 4) if same_sheet_frac is not None else None,
            "gt_wrong_sheet_frac": round(wrong_sheet_frac, 4) if wrong_sheet_frac is not None else None,
            "median_3d_surface_error_um": round(med_dist_um, 2) if med_dist_um is not None else None,
        })
        print(f"[CPU-MultiWrapGT] {seg_id}: n_env={n_env}, dom={dom_name}, same={same_sheet_frac}", flush=True)

    return {
        "mode1_8corridors_area_and_retention_table": area_rows,
        "mode1_multiwrap_gt_envelope_audit": multiwrap_overlap_audit,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted-root", type=Path, default=Path("./public_data_cache"))
    ap.add_argument("--v1-out-root", type=Path, default=Path("./benchmark_gallery"))
    ap.add_argument("--lasagna-dir", type=Path, default=Path("../external/villa/lasagna"))
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs/v2_cpu_lasagna_gt"))
    args = ap.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if str(args.lasagna_dir) not in sys.path:
        sys.path.insert(0, str(args.lasagna_dir))
    import offset_ct_snap as lasagna_mod  # type: ignore

    p1 = run_part1_lasagna_head_to_head(args.extracted_root, args.v1_out_root, args.out_dir, lasagna_mod)
    p2 = run_part2_area_table_and_multiwrap_gt_audit(args.extracted_root, args.v1_out_root)

    r9 = p1["mode2_9segments_lasagna_vs_ours"]
    gt3 = p1["mode2_gt_wiggle_lasagna_vs_ours"]
    summary = {
        "suite": "vc_cycle_sheet_v2_cpu_lasagna_and_multiwrap_gt",
        "lasagna_version": getattr(lasagna_mod, "__version__", "unknown"),
        "wall_clock_sec": round(time.time() - t0, 2),
        "aggregate_mode2_9segments_ct_independent": {
            "mean_ct_orig": round(float(np.mean([x["original_mesh"]["mean_ct_intensity"] for x in r9])), 2),
            "mean_ct_official_lasagna": round(float(np.mean([x["official_lasagna_ct_snap"]["mean_ct_intensity"] for x in r9])), 2),
            "mean_ct_vc_cycle_sheet": round(float(np.mean([x["vc_cycle_sheet_ours"]["mean_ct_intensity"] for x in r9])), 2),
            "mean_otsu_airgap_dropout_orig": round(float(np.mean([x["original_mesh"]["ct_otsu_airgap_dropout_frac"] for x in r9])), 4),
            "mean_otsu_airgap_dropout_official_lasagna": round(float(np.mean([x["official_lasagna_ct_snap"]["ct_otsu_airgap_dropout_frac"] for x in r9])), 4),
            "mean_otsu_airgap_dropout_vc_cycle_sheet": round(float(np.mean([x["vc_cycle_sheet_ours"]["ct_otsu_airgap_dropout_frac"] for x in r9])), 4),
            "mean_roughness_um_official_lasagna": round(float(np.mean([x["official_lasagna_ct_snap"]["normal_roughness_um"] for x in r9])), 3),
            "mean_roughness_um_vc_cycle_sheet": round(float(np.mean([x["vc_cycle_sheet_ours"]["normal_roughness_um"] for x in r9])), 3),
        },
        "aggregate_mode2_gt_wiggle_um": {
            "mean_rmse_before_um": round(float(np.mean([x["wiggle_rmse_before_um"] for x in gt3])), 2),
            "mean_rmse_official_lasagna_um": round(float(np.mean([x["wiggle_rmse_lasagna_um"] for x in gt3])), 2),
            "mean_rmse_vc_cycle_sheet_um": round(float(np.mean([x["wiggle_rmse_vc_cycle_sheet_um"] for x in gt3])), 2),
        },
        **p1,
        **p2,
    }
    out_json = args.out_dir / "v2_cpu_lasagna_and_multiwrap_gt_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[CPU-v2 DONE] Saved summary to", out_json, flush=True)


if __name__ == "__main__":
    main()
