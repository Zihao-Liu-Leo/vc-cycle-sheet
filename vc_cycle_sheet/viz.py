"""Publication-grade visual diagnostic renderers for `vc-cycle-sheet` Dual-Mode CLI."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .variational_core import LargeSheetTraceResult, TifxyzSnapAuditResult


def _auto_contrast(img: np.ndarray, valid: np.ndarray | None = None, p_lo: float = 2.0, p_hi: float = 98.5) -> np.ndarray:
    vals = img[valid] if (valid is not None and int(valid.sum()) > 32) else img.reshape(-1)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return np.zeros_like(img, dtype=np.float32)
    lo = float(np.percentile(vals, p_lo))
    hi = float(np.percentile(vals, p_hi))
    out = np.clip((img - lo) / max(hi - lo, 1e-4), 0.0, 1.0).astype(np.float32)
    if valid is not None:
        out = np.where(valid, out, 0.06)
    return out


def render_large_sheet_diagnostic_panel(
    res: LargeSheetTraceResult,
    title_prefix: str,
    out_png: str | Path,
) -> None:
    """Render an 8-panel (`2 x 4`) head-to-head single-sheet unwrapping & raw-CT cross-section showcase."""
    m = res.metrics_comparison
    mb = m["intensity_baseline"]
    mg = m["greedy_1d_snap"]
    mgp = m.get("wavefront_growpatch", m.get("wavefront_growpatch_py", mg))
    mnc = m.get("variational_2d_nocycle", m["variational_2d_cycle"])
    mv = m["variational_2d_cycle"]

    fig = plt.figure(figsize=(22.5, 10.8), dpi=170)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.18], hspace=0.28, wspace=0.17)

    ct_xy_img = _auto_contrast(res.ct_mid_xy)
    xs = np.arange(res.ct_mid_xy.shape[1])
    zs_seed, us_seed, ss_seed = (
        res.seed_zrs_solver
        if res.seed_zrs_solver is not None
        else (res.ct_mid_zr.shape[0] // 2, 0.5 * (res.ct_mid_xy.shape[0] - 1), res.ct_mid_xy.shape[1] // 2)
    )

    # Panel (0, 0): Uncluttered Same-Region Raw CT Polar-Arc XY Cross-Section + Seed
    ax_raw = fig.add_subplot(gs[0, 0])
    ax_raw.imshow(ct_xy_img, cmap="gray", aspect="auto", origin="lower")
    ax_raw.scatter([ss_seed], [us_seed], c="#38ff62", s=46, marker="*", zorder=6, label="Seed (zs, rs, ss)")
    ax_raw.set_title(f"{title_prefix} — Raw CT XY Cross-Section\n(Uncluttered Papyrus Laminae @ Mid-Z)", fontsize=9.8, fontweight="bold")
    ax_raw.set_xlabel("Arc Column Index s")
    ax_raw.set_ylabel("Radial Band Offset u (vox)")
    ax_raw.legend(loc="lower right", fontsize=7.5, framealpha=0.82)

    # Panel (0, 1): Same Raw CT XY Cross-Section + All Competing Method Traces
    ax0 = fig.add_subplot(gs[0, 1])
    ax0.imshow(ct_xy_img, cmap="gray", aspect="auto", origin="lower")
    ax0.plot(xs, res.u_traces_mid_xy["baseline"], color="#ff9f1c", lw=1.15, alpha=0.85, label=f"Intensity (jumps={mb['wrap_jump_edges']})")
    ax0.plot(xs, res.u_traces_mid_xy["greedy_1d"], color="#ff3366", lw=1.25, alpha=0.9, label=f"1D Greedy (jumps={mg['wrap_jump_edges']})")
    if "growpatch" in res.u_traces_mid_xy:
        gp_v = res.u_traces_mid_xy.get("growpatch_valid", np.ones_like(xs, dtype=bool))
        ax0.plot(xs, np.where(gp_v, res.u_traces_mid_xy["growpatch"], np.nan), color="#a855f7", lw=1.5, alpha=0.92, label=f"GrowPatch-Py (jumps={mgp['wrap_jump_edges']})")
    vm_xy = res.u_traces_mid_xy["valid"]
    ax0.plot(xs, np.where(vm_xy, res.u_traces_mid_xy["variational_bwd"], np.nan), color="#00f5d4", lw=1.2, ls="--", alpha=0.9, label="Certified Reverse B->A")
    ax0.plot(xs, np.where(vm_xy, res.u_traces_mid_xy["variational_2d"], np.nan), color="#38ff62", lw=2.05, label=f"vc-cycle-sheet v3.1 (jumps={mv['wrap_jump_edges']})")
    ax0.scatter([ss_seed], [us_seed], c="#facc15", s=42, marker="*", zorder=7)
    ax0.set_title("Same XY Cross-Section — 5-Method Trace Overlay", fontsize=9.8, fontweight="bold")
    ax0.set_xlabel("Arc Column Index s")
    ax0.set_ylabel("Radial Band Offset u (vox)")
    ax0.legend(loc="lower right", fontsize=7.0, framealpha=0.84)

    # Panel (0, 2): Mid-Arc Axial ZR Cross-Section (`Nz x Hr` transposed to `Hr x Nz`)
    ax1 = fig.add_subplot(gs[0, 2])
    ax1.imshow(_auto_contrast(res.ct_mid_zr.T), cmap="gray", aspect="auto", origin="lower")
    zs = np.arange(res.ct_mid_zr.shape[0])
    ax1.plot(zs, res.u_traces_mid_zr["baseline"], color="#ff9f1c", lw=1.15, alpha=0.85, label="Intensity")
    ax1.plot(zs, res.u_traces_mid_zr["greedy_1d"], color="#ff3366", lw=1.25, alpha=0.9, label="1D Greedy")
    if "growpatch" in res.u_traces_mid_zr:
        gp_vz = res.u_traces_mid_zr.get("growpatch_valid", np.ones_like(zs, dtype=bool))
        ax1.plot(zs, np.where(gp_vz, res.u_traces_mid_zr["growpatch"], np.nan), color="#a855f7", lw=1.5, alpha=0.92, label="GrowPatch-Py")
    vm_zr = res.u_traces_mid_zr["valid"]
    ax1.plot(zs, np.where(vm_zr, res.u_traces_mid_zr["variational_bwd"], np.nan), color="#00f5d4", lw=1.2, ls="--", label="Reverse B->A")
    ax1.plot(zs, np.where(vm_zr, res.u_traces_mid_zr["variational_2d"], np.nan), color="#38ff62", lw=2.05, label="vc-cycle-sheet v3.1")
    ax1.scatter([zs_seed], [us_seed], c="#facc15", s=42, marker="*", zorder=7)
    ax1.set_title("Axial Z-R Cross-Section (Mid-Arc Spine)", fontsize=9.8, fontweight="bold")
    ax1.set_xlabel("Axial Row Index z")
    ax1.set_ylabel("Radial Band Offset u (vox)")
    ax1.legend(loc="lower right", fontsize=7.0, framealpha=0.84)

    # Panel (0, 3): Bidirectional Cycle-Consistency Error (`|u_fwd - u_bwd| / d_wrap`) + Active Valid Domain Mask
    ax2 = fig.add_subplot(gs[0, 3])
    d_wrap = max(4.0, float(mv["d_wrap_vox"]))
    cyc_norm = np.where(res.valid_solver, res.cycle_err_solver / d_wrap, np.nan)
    im2 = ax2.imshow(cyc_norm, cmap="magma", vmin=0.0, vmax=0.48, aspect="auto", origin="lower")
    ax2.set_facecolor("#101820")
    plt.colorbar(im2, ax=ax2, fraction=0.042, pad=0.03, label="|u_fwd - u_bwd| / d_wrap")
    ax2.set_title(
        f"Certified Cycle Error & Mask ({m['unwrapped_valid_area_cm2']:.2f} cm²)\n"
        f"Pass<=0.25w: {100.0 * mv['cycle_pass_rate_quarter_wrap']:.1f}% | w/oCyc={100.0 * mnc['valid_area_frac']:.1f}% -> Full={100.0 * mv['valid_area_frac']:.1f}%",
        fontsize=9.3,
        fontweight="bold",
    )
    ax2.set_xlabel("Arc Column Index s")
    ax2.set_ylabel("Axial Row Index z")

    # Bottom Row: Unwrapped Papyrus Fiber CT Comparison (`Baseline` vs `1D Greedy` vs `GrowPatch-Py` vs `vc-cycle-sheet v3.1`)
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.imshow(_auto_contrast(res.fiber_base), cmap="gray", aspect="auto", origin="lower")
    ax3.set_title(
        f"Intensity Baseline Unwrap\nRidge Lock={mb['mean_sheet_ridge_lock']:.3f} | Jumps={mb['wrap_jump_edges']}",
        fontsize=9.6,
        fontweight="bold",
    )
    ax3.set_xlabel("Arc Width s")
    ax3.set_ylabel("Axial Height z")

    ax4 = fig.add_subplot(gs[1, 1])
    ax4.imshow(_auto_contrast(res.fiber_greedy), cmap="gray", aspect="auto", origin="lower")
    ax4.set_title(
        f"1D Row-Wise Greedy Unwrap\nRidge Lock={mg['mean_sheet_ridge_lock']:.3f} | Jumps={mg['wrap_jump_edges']}",
        fontsize=9.6,
        fontweight="bold",
    )
    ax4.set_xlabel("Arc Width s")
    ax4.set_ylabel("Axial Height z")

    ax_gp = fig.add_subplot(gs[1, 2])
    if res.fiber_growpatch is not None and res.valid_growpatch is not None:
        ax_gp.imshow(_auto_contrast(res.fiber_growpatch, valid=res.valid_growpatch), cmap="gray", aspect="auto", origin="lower")
    else:
        ax_gp.imshow(_auto_contrast(res.fiber_greedy), cmap="gray", aspect="auto", origin="lower")
    ax_gp.set_title(
        f"Wavefront GrowPatch-Py ({100.0 * mgp['valid_area_frac']:.1f}% cov)\n"
        f"Ridge Lock={mgp['mean_sheet_ridge_lock']:.3f} | Jumps={mgp['wrap_jump_edges']}",
        fontsize=9.6,
        fontweight="bold",
    )
    ax_gp.set_xlabel("Arc Width s")
    ax_gp.set_ylabel("Axial Height z")

    ax5 = fig.add_subplot(gs[1, 3])
    ax5.imshow(_auto_contrast(res.fiber_var, valid=res.valid_solver), cmap="gray", aspect="auto", origin="lower")
    ax5.set_title(
        f"vc-cycle-sheet v3.1 (Ours, {m['unwrapped_valid_area_cm2']:.2f} cm²)\n"
        f"Ridge Lock={mv['mean_sheet_ridge_lock']:.3f} | Jumps={mv['wrap_jump_edges']} | SeedErr={mv['seed_return_err_vox']:.2f}vx",
        fontsize=9.6,
        fontweight="bold",
        color="#0b6e2d",
    )
    ax5.set_xlabel("Arc Width s")
    ax5.set_ylabel("Axial Height z")

    fig.suptitle(
        f"vc-cycle-sheet v3.1 Mode 1 (trace-from-seed): {title_prefix} — Continuous {m['unwrapped_valid_area_cm2']:.2f} cm² Single-Sheet Unwrap",
        fontsize=12.8,
        fontweight="bold",
        y=0.988,
    )
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)


def render_tifxyz_snap_audit_panel(
    res: TifxyzSnapAuditResult,
    title_prefix: str,
    out_png: str | Path,
) -> None:
    """Render a 6-panel Before/After `.tifxyz` Sub-Voxel Label Snapping & Sheet-Switch Audit figure."""
    m = res.metrics
    vm = res.valid_snapped

    fig = plt.figure(figsize=(18, 10.2), dpi=170)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 1.15], hspace=0.28, wspace=0.18)

    # Panel 1: Normal-Ray CT Cross-Section along Central Row (`Before d=0` vs `Snapped delta` vs `Free True Sheet`)
    ax0 = fig.add_subplot(gs[0, 0])
    d_min, d_max = float(res.ray_offsets_work_vox[0]), float(res.ray_offsets_work_vox[-1])
    C = res.ct_ray_mid_row.shape[1]
    ax0.imshow(
        _auto_contrast(res.ct_ray_mid_row),
        cmap="gray",
        aspect="auto",
        origin="lower",
        extent=[0, C - 1, d_min, d_max],
    )
    r_mid = res.delta_snap_work_vox.shape[0] // 2
    cs = np.arange(C)
    ax0.axhline(0.0, color="#ff3366", lw=1.4, ls="--", label="Input .tifxyz (d=0)")
    ax0.plot(cs, np.where(vm[r_mid], res.delta_free_sheet_vox[r_mid], np.nan), color="#00f5d4", lw=1.4, alpha=0.85, label="Covariant True-Sheet Trace")
    ax0.plot(cs, np.where(vm[r_mid], res.delta_snap_work_vox[r_mid], np.nan), color="#38ff62", lw=2.0, label="Snapped .tifxyz (Ours)")
    ax0.set_title(f"{title_prefix} — Normal-Ray Cross-Section (Central Row)", fontsize=10.2, fontweight="bold")
    ax0.set_xlabel("Mesh Column c")
    ax0.set_ylabel("Normal Offset d (work vox)")
    ax0.legend(loc="lower right", fontsize=7.5, framealpha=0.82)

    # Panel 2: 2D Normal-Offset Displacement Map (`delta_snap` in um)
    ax1 = fig.add_subplot(gs[0, 1])
    work_um = float(m["mean_abs_snap_um"]) / max(float(m["mean_abs_snap_work_vox"]), 1e-4) if m["mean_abs_snap_work_vox"] > 0 else 9.6
    disp_um = np.where(vm, res.delta_snap_work_vox * work_um, np.nan)
    lim_um = max(18.0, float(np.nanpercentile(np.abs(disp_um), 98.0)) if np.any(vm) else 25.0)
    im1 = ax1.imshow(disp_um, cmap="coolwarm", vmin=-lim_um, vmax=lim_um, aspect="auto", origin="lower")
    ax1.set_facecolor("#141820")
    plt.colorbar(im1, ax=ax1, fraction=0.042, pad=0.03, label="Sub-Voxel Normal Snap (µm)")
    ax1.set_title(
        f"2D Variational Normal Snap Field ({m['valid_area_cm2']:.2f} cm²)\n"
        f"Mean |Δn|={m['mean_abs_snap_um']:.1f} µm | P95 |Δn|={m['p95_abs_snap_um']:.1f} µm",
        fontsize=9.8,
        fontweight="bold",
    )
    ax1.set_xlabel("Mesh Column c")
    ax1.set_ylabel("Mesh Row r")

    # Panel 3: Sheet-Switch Seam Anomaly Score (`switch_seam_score.tif`)
    ax2 = fig.add_subplot(gs[0, 2])
    seam_vis = np.where(vm, res.switch_seam_score, np.nan)
    im2 = ax2.imshow(seam_vis, cmap="inferno", vmin=0.0, vmax=1.0, aspect="auto", origin="lower")
    ax2.set_facecolor("#10141c")
    plt.colorbar(im2, ax=ax2, fraction=0.042, pad=0.03, label="Sheet-Switch Seam Score")
    ax2.set_title(
        f"Covariant Sheet-Switch Seam Audit\nFlagged Seam Fraction (>=0.55): {100.0 * m['flagged_switch_vertex_frac']:.2f}%",
        fontsize=9.8,
        fontweight="bold",
    )
    ax2.set_xlabel("Mesh Column c")
    ax2.set_ylabel("Mesh Row r")

    # Panel 4: Input `.tifxyz` Rendered CT Papyrus Fibers (`Before`)
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.imshow(_auto_contrast(res.fiber_before, valid=vm), cmap="gray", aspect="auto", origin="lower")
    ax3.set_title(
        f"Input .tifxyz Fiber Render (Before)\nRidge Lock={m['mean_ridge_lock_before']:.3f} | Off-Lamina Moiré={100.0*m['off_lamina_moire_frac_before']:.1f}%",
        fontsize=9.8,
        fontweight="bold",
    )
    ax3.set_xlabel("Mesh Column c")
    ax3.set_ylabel("Mesh Row r")

    # Panel 5: Snapped `.tifxyz` Rendered CT Papyrus Fibers (`After`)
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.imshow(_auto_contrast(res.fiber_after, valid=vm), cmap="gray", aspect="auto", origin="lower")
    ax4.set_title(
        f"Snapped .tifxyz Fiber Render (After, -{m['off_lamina_reduction_pct']:.1f}% Moiré Dropout)\n"
        f"Ridge Lock={m['mean_ridge_lock_after']:.3f} ({m['ridge_lock_gain']:+.3f}) | CT={m['mean_papyrus_ct_before']:.1f}->{m['mean_papyrus_ct_after']:.1f}",
        fontsize=9.6,
        fontweight="bold",
        color="#0b6e2d",
    )
    ax4.set_xlabel("Mesh Column c")
    ax4.set_ylabel("Mesh Row r")

    # Panel 6: Sub-Voxel `surface_m7` Ridge Probability Gain (`After - Before`)
    ax5 = fig.add_subplot(gs[1, 2])
    gain_map = np.where(vm, res.ridge_after - res.ridge_before, np.nan)
    im5 = ax5.imshow(gain_map, cmap="RdYlGn", vmin=-0.35, vmax=0.35, aspect="auto", origin="lower")
    ax5.set_facecolor("#141820")
    plt.colorbar(im5, ax=ax5, fraction=0.042, pad=0.03, label="Δ surface_m7 Ridge Lock")
    ax5.set_title(
        f"Per-Vertex Surface Ridge Lock Gain\nWall Time={m['wall_total_sec']:.1f}s ({m['sparse_m7_blocks_evaluated']} sparse m7 blocks)",
        fontsize=9.8,
        fontweight="bold",
    )
    ax5.set_xlabel("Mesh Column c")
    ax5.set_ylabel("Mesh Row r")

    fig.suptitle(
        f"vc-cycle-sheet Mode 2 (snap-and-audit-tifxyz): {title_prefix} — Sub-Voxel Label Snapping & Sheet-Switch Audit",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
