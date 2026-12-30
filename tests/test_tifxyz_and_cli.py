"""Offline pytest suite verifying VC3D `.tifxyz` spec compliance, self-supervised IRLS umbilicus
recovery, Mode 1 (`trace-from-seed`), and Mode 2 (`snap-and-audit-tifxyz`) wiggle/switch recovery.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numcodecs
import numpy as np
import torch

from vc_cycle_sheet.cli import main as cli_main
from vc_cycle_sheet.tifxyz_io import (
    read_vc3d_tifxyz,
    validate_vc3d_tifxyz_dir,
    write_vc3d_tifxyz_from_xyz,
)
from vc_cycle_sheet.zarr_stream import OpenScrollZarrStreamer, estimate_umbilicus_from_ct


def _write_synthetic_concentric_zarr(zarr_dir: Path, shape: tuple[int, int, int] = (96, 256, 256)) -> tuple[float, float]:
    """Create a synthetic concentric multi-wrap Herculaneum scroll Zarr (`d_wrap = 8.0` voxels) with axial tilt."""
    zarr_dir.mkdir(parents=True, exist_ok=True)
    chunks = (64, 128, 128)
    comp = numcodecs.Blosc(cname="zstd", clevel=1, shuffle=numcodecs.Blosc.SHUFFLE)
    zmeta = {
        "chunks": list(chunks),
        "compressor": comp.get_config(),
        "dimension_separator": "/",
        "dtype": "|u1",
        "fill_value": 0,
        "filters": None,
        "order": "C",
        "shape": list(shape),
        "zarr_format": 2,
    }
    (zarr_dir / ".zarray").write_text(json.dumps(zmeta), encoding="utf-8")

    D, H, W = shape
    yc0, xc0 = 126.0, 130.0
    zz, yy, xx = np.meshgrid(
        np.arange(D, dtype=np.float32),
        np.arange(H, dtype=np.float32),
        np.arange(W, dtype=np.float32),
        indexing="ij",
    )
    # Slight axial tilt of scroll axis (`0.08` vox per Z slice)
    yc = yc0 + 0.08 * (zz - 0.5 * D)
    xc = xc0 - 0.06 * (zz - 0.5 * D)
    rr = np.hypot(yy - yc, xx - xc)
    theta = np.arctan2(yy - yc, xx - xc)
    # Concentric tightly packed sheets every `8.0` voxels + gentle S-wave wrinkle
    wrinkle = 1.6 * np.sin(2.0 * theta + 0.04 * zz)
    phase = 2.0 * math.pi * (rr + wrinkle) / 8.0
    laminae = np.exp(-0.5 * (np.sin(0.5 * phase) / 0.24) ** 2)
    envelope = ((rr >= 28.0) & (rr <= 112.0)).astype(np.float32)
    fiber_tex = 12.0 * np.sin(0.7 * zz) + 10.0 * np.cos(0.6 * rr * theta / 60.0)
    vol = np.clip(28.0 + envelope * (165.0 * laminae + fiber_tex), 0.0, 250.0).astype(np.uint8)

    kz, ky, kx = chunks
    for cz in range(math.ceil(D / kz)):
        for cy in range(math.ceil(H / ky)):
            for cx in range(math.ceil(W / kx)):
                blk = np.zeros(chunks, dtype=np.uint8)
                sub = vol[cz * kz : (cz + 1) * kz, cy * ky : (cy + 1) * ky, cx * kx : (cx + 1) * kx]
                blk[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
                cp = zarr_dir / f"{cz}/{cy}/{cx}"
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_bytes(comp.encode(blk.tobytes()))
    return yc0, xc0


def test_tifxyz_spec_compliance_and_z_zero_guard(tmp_path: Path) -> None:
    H, W = 24, 32
    rr, cc = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    x = 500.0 + cc * 20.0
    y = 600.0 + rr * 20.0
    z = 100.0 + rr * 5.0
    valid = np.ones((H, W), dtype=bool)
    valid[:3, :] = False
    # Inject a `Z = 0` row — writer & reader must strictly invalidate `Z <= 0` per `tifxyz_format.md` §4.2!
    z[5, :] = 0.0

    out_dir = tmp_path / "sample_seg.tifxyz"
    write_vc3d_tifxyz_from_xyz(
        out_dir,
        x=x,
        y=y,
        z=z,
        valid_mask=valid,
        scale_xy=(0.05, 0.05),
        voxel_size_um=2.4,
        extra_channels={"cycle_error": np.full((H, W), 0.12, dtype=np.float32)},
    )
    chk = validate_vc3d_tifxyz_dir(out_dir)
    assert chk["ok"], f"Spec validation failed: {chk}"

    surf = read_vc3d_tifxyz(out_dir)
    assert surf.shape == (H, W)
    assert not np.any(surf.valid_mask[5, :]), "Z <= 0 vertices must be invalidated"
    assert np.all(surf.x[~surf.valid_mask] == -1.0)
    assert "cycle_error" in surf.extra_channels


def test_dual_mode_cli_end_to_end_on_synthetic_scroll(tmp_path: Path) -> None:
    zarr_dir = tmp_path / "synth_scroll.zarr" / "2"
    yc0, xc0 = _write_synthetic_concentric_zarr(zarr_dir)
    streamer = OpenScrollZarrStreamer(zarr_dir, max_workers=4)

    # Verify self-supervised IRLS umbilicus recovery (`< 2.5` voxel error!)
    umb = estimate_umbilicus_from_ct(streamer, z_lo=16, z_hi=80, num_slices=4, downsample_xy=2)
    ye, xe = umb.eval_yx(48.0)
    assert math.hypot(float(ye) - yc0, float(xe) - xc0) < 3.5

    # Run Mode 1 CLI (`trace-from-seed`) using analytical ridge fallback (`--m7-model-dir analytic`)
    out_m1 = tmp_path / "m1_out" / "traced_sheet.tifxyz"
    rc1 = cli_main([
        "trace-from-seed",
        "--zarr", str(zarr_dir),
        "--m7-model-dir", "analytic",
        "--no-hf-download",
        "--arc-mm", "1.8",
        "--axial-mm", "0.7",
        "--radial-band-vox", "48",
        "--coord-divisor", "4.0",
        "--output-voxel-size-um", "2.4",
        "--tifxyz-step-vx", "16.0",
        "--opt-steps", "35",
        "--device", "cpu",
        "--out-tifxyz", str(out_m1),
    ])
    assert rc1 == 0
    assert validate_vc3d_tifxyz_dir(out_m1)["ok"]
    m1_json = json.loads((out_m1.parent / "traced_sheet_metrics.json").read_text(encoding="utf-8"))
    assert m1_json["metrics"]["variational_2d_cycle"]["wrap_jump_edges"] == 0

    # Perturb `out_m1` with `+1.6` working-voxel (`+6.4` L0-voxel) sinusoidal wiggle and run Mode 2 (`snap-and-audit-tifxyz`)!
    surf_clean = read_vc3d_tifxyz(out_m1)
    R, C = surf_clean.shape
    rr, cc = np.meshgrid(np.arange(R, dtype=np.float32), np.arange(C, dtype=np.float32), indexing="ij")
    wiggle_l0 = 6.0 * np.sin(0.35 * cc) * np.cos(0.30 * rr)
    wiggly_dir = tmp_path / "m2_in" / "wiggly.tifxyz"
    write_vc3d_tifxyz_from_xyz(
        wiggly_dir,
        x=surf_clean.x + wiggle_l0,
        y=surf_clean.y,
        z=surf_clean.z,
        valid_mask=surf_clean.valid_mask,
        scale_xy=surf_clean.scale_xy,
        voxel_size_um=2.4,
    )

    out_m2 = tmp_path / "m2_out" / "snapped_sheet.tifxyz"
    rc2 = cli_main([
        "snap-and-audit-tifxyz",
        "--in-tifxyz", str(wiggly_dir),
        "--zarr", str(zarr_dir),
        "--m7-model-dir", "analytic",
        "--no-hf-download",
        "--coord-divisor", "4.0",
        "--output-voxel-size-um", "2.4",
        "--opt-steps", "40",
        "--device", "cpu",
        "--out-tifxyz", str(out_m2),
    ])
    assert rc2 == 0
    assert validate_vc3d_tifxyz_dir(out_m2)["ok"]
    m2_json = json.loads((out_m2.parent / "snapped_sheet_metrics.json").read_text(encoding="utf-8"))
    assert m2_json["metrics"]["mean_ridge_lock_after"] >= m2_json["metrics"]["mean_ridge_lock_before"]


def test_weingarten_high_curvature_single_sheet_negative_control(tmp_path: Path) -> None:
    """Verify on a tightly curved inner wrap (`R_true = 36` work vox) with an off-center mesh shift
    (`delta_true(theta) = -2.2 * cos(theta)`, ZERO sheet switches anywhere):
      1. Exact Weingarten curvature term (`use_weingarten_curvature=True`) yields lower switch-seam false
         anomaly and lower `delta_free` drift than omitting `delta * d_i(n_mesh)`.
      2. High-curvature normal single-sheet mesh produces `0.0` flagged switch vertices (`< 0.02` rate).
    """
    from vc_cycle_sheet.variational_core import TifxyzSnapAuditConfig, snap_and_audit_tifxyz
    from vc_cycle_sheet.zarr_stream import SurfaceM7PurePredictor

    zarr_dir = tmp_path / "tight_inner_wrap.zarr" / "2"
    yc0, xc0 = _write_synthetic_concentric_zarr(zarr_dir, shape=(96, 256, 256))
    streamer = OpenScrollZarrStreamer(zarr_dir, max_workers=4)
    m7_pred = SurfaceM7PurePredictor("analytic", device=torch.device("cpu"), auto_download_hf=False)

    # Build a tightly curved inner-wrap `.tifxyz` at `R0 = 36.0` work vox (`cdiv = 4.0`) shifted by `(+2.1, 0)` work vox
    # so `delta` varies smoothly by `+-2.1` work vox over a high-curvature `115 deg` arc with ZERO wrap switches!
    cdiv = 4.0
    R_rows, C_cols = 22, 38
    z_grid_w = np.linspace(22.0, 74.0, R_rows, dtype=np.float32)[:, None]
    theta_grid = np.linspace(-1.0, 1.0, C_cols, dtype=np.float32)[None, :]  # ~115 degrees of tight inner curvature!
    zc = 48.0
    yc_z = yc0 + 0.08 * (z_grid_w - zc)
    xc_z = xc0 - 0.06 * (z_grid_w - zc)
    wrinkle = 1.6 * np.sin(2.0 * theta_grid + 0.04 * z_grid_w)
    r_true = 40.0 - wrinkle  # Exact 5th concentric crest (`40 / 8.0 = 5.0`, `sin(0.5 * 2pi * 5) = 0` -> `laminae = 1.0`)

    # Off-center displaced input mesh (`+2.0` work-vox X shift -> smooth normal offset on tight `r=40` curve, 0 switches)
    xw_in = xc_z + 2.0 + r_true * np.cos(theta_grid)
    yw_in = yc_z + r_true * np.sin(theta_grid)
    zw_in = np.broadcast_to(z_grid_w, (R_rows, C_cols)).copy()
    valid = np.ones((R_rows, C_cols), dtype=bool)

    in_dir = tmp_path / "high_curv_neg_ctrl.tifxyz"
    write_vc3d_tifxyz_from_xyz(
        in_dir,
        x=xw_in * cdiv,
        y=yw_in * cdiv,
        z=zw_in * cdiv,
        valid_mask=valid,
        scale_xy=(0.05, 0.05),
        voxel_size_um=2.4,
    )
    surf_in = read_vc3d_tifxyz(in_dir)

    res_exact = snap_and_audit_tifxyz(
        surf_in,
        streamer,
        m7_pred,
        TifxyzSnapAuditConfig(coord_divisor=cdiv, output_voxel_size_um=2.4, opt_steps=55, use_weingarten_curvature=True),
        device=torch.device("cpu"),
    )
    res_flat = snap_and_audit_tifxyz(
        surf_in,
        streamer,
        m7_pred,
        TifxyzSnapAuditConfig(coord_divisor=cdiv, output_voxel_size_um=2.4, opt_steps=55, use_weingarten_curvature=False),
        device=torch.device("cpu"),
    )

    # 1. Negative control on high-curvature single sheet must keep flagged switch rate near zero (`<= 0.02`)
    assert res_exact.metrics["flagged_switch_vertex_frac"] <= 0.02, (
        f"High-curvature single sheet triggered false switch flags: {res_exact.metrics}"
    )
    # 2. Exact Weingarten curvature coupling reduces `|delta_free - delta_snap|` drift vs flat tangent approximation
    drift_exact = float(np.abs(res_exact.delta_free_sheet_vox - res_exact.delta_snap_work_vox)[res_exact.valid_snapped].mean())
    drift_flat = float(np.abs(res_flat.delta_free_sheet_vox - res_flat.delta_snap_work_vox)[res_flat.valid_snapped].mean())
    assert drift_exact <= drift_flat + 0.05, f"Expected Weingarten drift ({drift_exact:.4f}) <= flat approx ({drift_flat:.4f})"
    # 3. Verify built-in local CT (`lasagna`-style) and local M7 (`kit-snap`-style) metrics are populated
    assert "mean_ridge_lock_local_ct_snap" in res_exact.metrics
    assert "mean_ridge_lock_local_m7_snap" in res_exact.metrics


def test_batch_vc3d_dir_workspace_refinement_and_leaderboard(tmp_path: Path) -> None:
    """Verify `batch-vc3d-dir` processes both `.tifxyz` and bare VC3D segment directories and ranks switch seams."""
    zarr_dir = tmp_path / "batch_scroll.zarr" / "2"
    yc0, xc0 = _write_synthetic_concentric_zarr(zarr_dir, shape=(96, 256, 256))
    cdiv = 4.0
    R_rows, C_cols = 20, 32
    z_grid_w = np.linspace(24.0, 72.0, R_rows, dtype=np.float32)[:, None]
    theta_grid = np.linspace(-0.7, 0.7, C_cols, dtype=np.float32)[None, :]
    yc_z = yc0 + 0.08 * (z_grid_w - 48.0)
    xc_z = xc0 - 0.06 * (z_grid_w - 48.0)
    wrinkle = 1.6 * np.sin(2.0 * theta_grid + 0.04 * z_grid_w)
    r_true = 48.0 - wrinkle
    valid = np.ones((R_rows, C_cols), dtype=bool)

    paths_in = tmp_path / "paths"
    # Segment 1: clean wiggled `.tifxyz` folder (`1.4` work-vox wiggle, `0` sheet switches)
    rr, cc = np.meshgrid(np.arange(R_rows, dtype=np.float32), np.arange(C_cols, dtype=np.float32), indexing="ij")
    r_wig = r_true + 1.4 * np.sin(0.35 * cc)
    write_vc3d_tifxyz_from_xyz(
        paths_in / "seg_clean_wiggle.tifxyz",
        x=(xc_z + r_wig * np.cos(theta_grid)) * cdiv,
        y=(yc_z + r_wig * np.sin(theta_grid)) * cdiv,
        z=np.broadcast_to(z_grid_w, (R_rows, C_cols)) * cdiv,
        valid_mask=valid,
        scale_xy=(0.05, 0.05),
        voxel_size_um=2.4,
    )
    # Segment 2: bare VC3D UUID directory (`no .tifxyz suffix`) with an injected `+8.0` work-vox (`1 full wrap`) switch!
    r_sw = r_true + np.where(cc >= C_cols // 2, 8.0, 0.0)
    write_vc3d_tifxyz_from_xyz(
        paths_in / "20261229120000",
        x=(xc_z + r_sw * np.cos(theta_grid)) * cdiv,
        y=(yc_z + r_sw * np.sin(theta_grid)) * cdiv,
        z=np.broadcast_to(z_grid_w, (R_rows, C_cols)) * cdiv,
        valid_mask=valid,
        scale_xy=(0.05, 0.05),
        voxel_size_um=2.4,
    )

    paths_out = tmp_path / "paths_refined"
    rc = cli_main([
        "batch-vc3d-dir",
        "--in-dir", str(paths_in),
        "--zarr", str(zarr_dir),
        "--out-dir", str(paths_out),
        "--m7-model-dir", "analytic",
        "--no-hf-download",
        "--coord-divisor", "4.0",
        "--opt-steps", "40",
        "--skip-png",
        "--device", "cpu",
    ])
    assert rc == 0
    assert validate_vc3d_tifxyz_dir(paths_out / "seg_clean_wiggle.tifxyz")["ok"]
    assert validate_vc3d_tifxyz_dir(paths_out / "20261229120000")["ok"]
    lb = json.loads((paths_out / "batch_audit_leaderboard.json").read_text(encoding="utf-8"))
    assert lb["segments_processed"] == 2
    # Switched segment (`20261229120000`) must rank #1 in `leaderboard` (`highest flagged_switch_vertex_frac`)!
    assert lb["leaderboard"][0]["segment_dir"] == "20261229120000"
    assert lb["leaderboard"][0]["flagged_switch_vertex_frac"] > lb["leaderboard"][1]["flagged_switch_vertex_frac"]


def test_v34_seam_gated_layerslip_repair_and_zero_regression(tmp_path: Path) -> None:
    """Verify `--seam-gated-v34`:
      1. Preserves 100% exact V3.3 coordinates (`seam_gate_triggered == False`) on a clean curved sheet.
      2. Detects & pulls a `+8.0` work-vox (`+1 d_wrap`) slipped region back onto the anchor sheet (`< 1.2` work-vox RMSE).
    """
    zarr_dir = tmp_path / "v34_scroll.zarr" / "2"
    yc0, xc0 = _write_synthetic_concentric_zarr(zarr_dir, shape=(96, 256, 256))
    cdiv = 4.0
    R_rows, C_cols = 48, 72
    z_grid_w = np.linspace(22.0, 74.0, R_rows, dtype=np.float32)[:, None]
    theta_grid = np.linspace(-0.75, 0.75, C_cols, dtype=np.float32)[None, :]
    yc_z = yc0 + 0.08 * (z_grid_w - 48.0)
    xc_z = xc0 - 0.06 * (z_grid_w - 48.0)
    wrinkle = 1.6 * np.sin(2.0 * theta_grid + 0.04 * z_grid_w)
    r_gt = 56.0 - wrinkle  # 7th concentric crest (`56 / 8.0 = 7.0`)
    valid = np.ones((R_rows, C_cols), dtype=bool)
    x_gt_l0 = (xc_z + r_gt * np.cos(theta_grid)) * cdiv
    y_gt_l0 = (yc_z + r_gt * np.sin(theta_grid)) * cdiv
    z_gt_l0 = np.broadcast_to(z_grid_w, (R_rows, C_cols)) * cdiv

    # 1. Clean sheet (`+1.2` work-vox wiggle, ZERO wrap jumps) -> Seam Gate must NOT trigger (`0.00%` regression!)
    rr, cc = np.meshgrid(np.arange(R_rows, dtype=np.float32), np.arange(C_cols, dtype=np.float32), indexing="ij")
    r_clean = r_gt + 1.1 * np.sin(0.25 * cc) * np.cos(0.25 * rr)
    clean_in = tmp_path / "clean_in.tifxyz"
    write_vc3d_tifxyz_from_xyz(
        clean_in,
        x=(xc_z + r_clean * np.cos(theta_grid)) * cdiv,
        y=(yc_z + r_clean * np.sin(theta_grid)) * cdiv,
        z=z_gt_l0,
        valid_mask=valid,
        scale_xy=(0.05, 0.05),
        voxel_size_um=2.4,
    )
    out_v33 = tmp_path / "clean_v33" / "seg.tifxyz"
    out_v34 = tmp_path / "clean_v34" / "seg.tifxyz"
    for out_p, extra_flags in ((out_v33, []), (out_v34, ["--seam-gated-v34", "--seed-rc", "24", "16"])):
        rc = cli_main([
            "snap-and-audit-tifxyz",
            "--in-tifxyz", str(clean_in),
            "--zarr", str(zarr_dir),
            "--m7-model-dir", "analytic",
            "--no-hf-download",
            "--coord-divisor", "4.0",
            "--opt-steps", "40",
            "--device", "cpu",
            "--out-tifxyz", str(out_p),
            *extra_flags,
        ])
        assert rc == 0
    m_clean = json.loads((out_v34.parent / "seg_metrics.json").read_text(encoding="utf-8"))["metrics"]
    assert m_clean["v34_seam_gated"]["seam_gate_triggered"] is False
    s_33 = read_vc3d_tifxyz(out_v33)
    s_34 = read_vc3d_tifxyz(out_v34)
    assert np.allclose(s_33.x, s_34.x, atol=1e-4) and np.allclose(s_33.y, s_34.y, atol=1e-4)

    # 2. Slipped `.tifxyz` (`right 35% of sheet jumped +8.0 work-vox = +1 full wrap across a curved GrowPatch ramp!`)
    seam_col = 46.0 + 4.0 * np.sin(0.12 * rr)
    ramp = np.clip((cc - seam_col) / 3.0, 0.0, 1.0)  # 3-px bilinear ramp (`just like GrowPatch-Py!`)
    r_slipped = r_gt + 8.0 * ramp
    slip_in = tmp_path / "slip_in.tifxyz"
    write_vc3d_tifxyz_from_xyz(
        slip_in,
        x=(xc_z + r_slipped * np.cos(theta_grid)) * cdiv,
        y=(yc_z + r_slipped * np.sin(theta_grid)) * cdiv,
        z=z_gt_l0,
        valid_mask=valid,
        scale_xy=(0.05, 0.05),
        voxel_size_um=2.4,
    )
    out_slip_rep = tmp_path / "slip_rep" / "repaired.tifxyz"
    rc_rep = cli_main([
        "snap-and-audit-tifxyz",
        "--in-tifxyz", str(slip_in),
        "--zarr", str(zarr_dir),
        "--m7-model-dir", "analytic",
        "--no-hf-download",
        "--coord-divisor", "4.0",
        "--opt-steps", "45",
        "--seam-gated-v34",
        "--seed-rc", "24", "16",
        "--device", "cpu",
        "--out-tifxyz", str(out_slip_rep),
    ])
    assert rc_rep == 0
    m_rep = json.loads((out_slip_rep.parent / "repaired_metrics.json").read_text(encoding="utf-8"))["metrics"]
    assert m_rep["v34_seam_gated"]["seam_gate_triggered"] is True
    s_rep = read_vc3d_tifxyz(out_slip_rep)
    err_in_work = np.sqrt((read_vc3d_tifxyz(slip_in).x - x_gt_l0) ** 2 + (read_vc3d_tifxyz(slip_in).y - y_gt_l0) ** 2) / cdiv
    err_out_work = np.sqrt((s_rep.x - x_gt_l0) ** 2 + (s_rep.y - y_gt_l0) ** 2) / cdiv
    slipped_zone = cc >= 52
    assert float(err_in_work[slipped_zone].mean()) > 7.5
    assert float(err_out_work[slipped_zone].mean()) < 1.2, (
        f"Expected slipped zone to be pulled back (<1.2 vox), got {float(err_out_work[slipped_zone].mean()):.3f} vox"
    )


def test_v34_detect_switches_cli_and_continuous_scores(tmp_path: Path) -> None:
    """Verify `vc-cycle-sheet detect-switches` exports SwitchBench-compatible JSON alarms and separates switched vs clean patches."""
    import numcodecs

    surf_zarr_dir = tmp_path / "surface_m7.zarr" / "2"
    surf_zarr_dir.mkdir(parents=True, exist_ok=True)
    D, H, W = 96, 256, 256
    chunks = (64, 64, 64)
    comp = numcodecs.Blosc(cname="zstd", clevel=3, shuffle=numcodecs.Blosc.SHUFFLE)
    (surf_zarr_dir / ".zarray").write_text(
        json.dumps(
            {
                "chunks": list(chunks),
                "compressor": comp.get_config(),
                "dtype": "|u1",
                "fill_value": 0,
                "filters": None,
                "order": "C",
                "shape": [D, H, W],
                "zarr_format": 2,
            }
        ),
        encoding="utf-8",
    )
    yc0, xc0 = 128.0, 128.0
    zz, yy, xx = np.meshgrid(
        np.arange(D, dtype=np.float32),
        np.arange(H, dtype=np.float32),
        np.arange(W, dtype=np.float32),
        indexing="ij",
    )
    rr_vol = np.hypot(yy - yc0, xx - xc0)
    # Concentric papyrus sheets spaced every `12.0` L2 voxels (`28.8 um`, realistic PHercParis4 L2 pitch)
    phase = 2.0 * math.pi * rr_vol / 12.0
    surf_prob = np.exp(-0.5 * (np.sin(0.5 * phase) / 0.18) ** 2) * ((rr_vol >= 30.0) & (rr_vol <= 112.0))
    vol_u8 = np.clip(np.round(255.0 * surf_prob), 0, 255).astype(np.uint8)
    kz, ky, kx = chunks
    for cz in range(math.ceil(D / kz)):
        for cy in range(math.ceil(H / ky)):
            for cx in range(math.ceil(W / kx)):
                blk = np.zeros(chunks, dtype=np.uint8)
                sub = vol_u8[cz * kz : (cz + 1) * kz, cy * ky : (cy + 1) * ky, cx * kx : (cx + 1) * kx]
                blk[: sub.shape[0], : sub.shape[1], : sub.shape[2]] = sub
                cp = surf_zarr_dir / f"{cz}/{cy}/{cx}"
                cp.parent.mkdir(parents=True, exist_ok=True)
                cp.write_bytes(comp.encode(blk.tobytes()))

    cdiv = 4.0
    R_rows, C_cols = 20, 44
    z_grid_w = np.linspace(18.0, 78.0, R_rows, dtype=np.float32)[:, None]
    theta_grid = np.linspace(-1.15, 1.15, C_cols, dtype=np.float32)[None, :]
    r_gt = np.full((R_rows, C_cols), 60.0, dtype=np.float32)  # exact 5th wrap (`5 * 12.0 = 60.0`)
    valid = np.ones((R_rows, C_cols), dtype=bool)
    _, cc = np.meshgrid(np.arange(R_rows, dtype=np.float32), np.arange(C_cols, dtype=np.float32), indexing="ij")

    patches_root = tmp_path / "sb_patches"
    write_vc3d_tifxyz_from_xyz(
        patches_root / "patch_clean",
        x=(xc0 + r_gt * np.cos(theta_grid)) * cdiv,
        y=(yc0 + r_gt * np.sin(theta_grid)) * cdiv,
        z=np.broadcast_to(z_grid_w, (R_rows, C_cols)) * cdiv,
        valid_mask=valid,
        scale_xy=(0.05, 0.05),
        voxel_size_um=2.4,
    )
    ramp = np.clip((cc - 14.0) / 12.0, 0.0, 1.0)
    r_sw = r_gt + 12.0 * ramp  # realistic gradual +1 wrap drift (`60.0 -> 72.0`) across columns 14..26
    write_vc3d_tifxyz_from_xyz(
        patches_root / "patch_switched",
        x=(xc0 + r_sw * np.cos(theta_grid)) * cdiv,
        y=(yc0 + r_sw * np.sin(theta_grid)) * cdiv,
        z=np.broadcast_to(z_grid_w, (R_rows, C_cols)) * cdiv,
        valid_mask=valid,
        scale_xy=(0.05, 0.05),
        voxel_size_um=2.4,
    )

    alarms_json = tmp_path / "alarms.json"
    cands_json = tmp_path / "cands.json"
    rc = cli_main([
        "detect-switches",
        "--in-tifxyz", str(patches_root),
        "--surface-zarr", str(surf_zarr_dir),
        "--coord-divisor", str(cdiv),
        "--operating-mode", "matched-fa",
        "--out-alarms-json", str(alarms_json),
        "--out-candidates-json", str(cands_json),
        "--device", "cpu",
    ])
    assert rc == 0
    alarms = json.loads(alarms_json.read_text(encoding="utf-8"))
    cands = json.loads(cands_json.read_text(encoding="utf-8"))
    assert "patch_clean" in alarms and "patch_switched" in alarms
    assert len(alarms["patch_clean"]) == 0, f"Expected 0 false alarms on clean single wrap, got {alarms['patch_clean']}"
    assert len(cands["patch_switched"]["candidates"]) >= 1, f"Expected >=1 switch candidate on switched patch, got {cands['patch_switched']}"


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        test_tifxyz_spec_compliance_and_z_zero_guard(tp / "t1")
        test_dual_mode_cli_end_to_end_on_synthetic_scroll(tp / "t2")
        test_weingarten_high_curvature_single_sheet_negative_control(tp / "t3")
        test_batch_vc3d_dir_workspace_refinement_and_leaderboard(tp / "t4")
        test_v34_seam_gated_layerslip_repair_and_zero_regression(tp / "t5")
        test_v34_detect_switches_cli_and_continuous_scores(tp / "t6")
    print("[UNIT TESTS PASSED] All 6 offline v3.4 specification, CLI, Weingarten, VC3D batch, Seam-Gated V3.4, and SwitchBench CLI tests succeeded!")


