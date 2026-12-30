"""Command-line interface (`vc-cycle-sheet`) for Dual-Mode Herculaneum Sheet Unwrapping & `.tifxyz` Auditing.

Subcommands:
  1. `trace-from-seed`:
     Streams an OME-Zarr scroll volume (local path or direct `s3://` / `https://` URL on
     `vesuvius-challenge-open-data`), unwraps a `6-15 cm^2` continuous single papyrus sheet in
     Umbilicus-Centered Polar-Cylindrical coordinates using 2D Variational + Bidirectional
     Cycle-Consistency optimization, and exports a VC3D-ready `.tifxyz` directory + `.ply` + PNG panel.

  2. `snap-and-audit-tifxyz`:
     Loads any existing VC3D `.tifxyz` segment, performs sub-voxel 2D variational normal-offset
     snapping (`Open Problem #3: Label snapping`) and covariant sheet-switch seam auditing
     (`Open Problem #4: Sheet switches`), and writes a refined `.tifxyz` + diagnostic channels + PNG panel.

  3. `batch-vc3d-dir`:
     Zero-friction workspace batch mode for the Vesuvius Annotation Team: scans an entire VC3D `paths/`
     directory (supporting both `*.tifxyz` folders and bare VC3D segment UUID folders containing
     `x.tif/y.tif/z.tif/meta.json`), reuses a single OME-Zarr streamer + `surface_m7` predictor on GPU/CPU,
     writes a drop-in `paths_refined/` directory for VC3D, and outputs `batch_audit_leaderboard.json`
     ranking every segment by `flagged_switch_vertex_frac` and `off_lamina_reduction_pct`.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from PIL import Image
import torch

from .seam_gated_v34 import repair_tifxyz_seam_gated_v34
from .switch_detector_v34 import SWITCH_OPERATING_THRESHOLDS, detect_switches_tifxyz_v34
from .tifxyz_io import (
    read_vc3d_tifxyz,
    validate_vc3d_tifxyz_dir,
    write_masked_ply_from_xyz,
    write_vc3d_tifxyz_from_xyz,
)
from .variational_core import (
    LargeSheetTraceConfig,
    TifxyzSnapAuditConfig,
    snap_and_audit_tifxyz,
    trace_large_sheet_from_seed,
)
from .viz import render_large_sheet_diagnostic_panel, render_tifxyz_snap_audit_panel
from .zarr_stream import OpenScrollZarrStreamer, SurfaceM7PurePredictor, load_umbilicus_curve


def _save_u8_fiber_png(path: Path, fiber: np.ndarray, valid: np.ndarray) -> None:
    vals = fiber[valid] if int(valid.sum()) > 32 else fiber.reshape(-1)
    lo = float(np.percentile(vals, 1.5)) if len(vals) else 0.0
    hi = float(np.percentile(vals, 98.5)) if len(vals) else 255.0
    u8 = (np.clip((fiber - lo) / max(hi - lo, 1e-4), 0.0, 1.0) * 255.0).astype(np.uint8)
    u8 = np.where(valid, u8, 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(u8).save(path, format="PNG")


def _resolve_device(dev_arg: str) -> torch.device:
    if dev_arg != "auto":
        return torch.device(dev_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _cmd_trace_from_seed(args: argparse.Namespace) -> int:
    dev = _resolve_device(args.device)
    streamer = OpenScrollZarrStreamer(
        zarr_source=args.zarr,
        s3_fallback_url=args.s3_fallback_url,
        cache_dir=args.cache_dir,
        max_workers=args.io_workers,
    )
    m7 = SurfaceM7PurePredictor(
        model_dir=args.m7_model_dir,
        device=dev,
        auto_download_hf=not args.no_hf_download,
    )
    umb = load_umbilicus_curve(args.umbilicus, coord_divisor=args.coord_divisor) if args.umbilicus else None
    seed_zyx = tuple(float(v) for v in args.seed_zyx) if args.seed_zyx is not None else None  # type: ignore[assignment]

    cfg = LargeSheetTraceConfig(
        arc_mm=args.arc_mm,
        axial_mm=args.axial_mm,
        radial_band_vox=args.radial_band_vox,
        coord_divisor=args.coord_divisor,
        output_voxel_size_um=args.output_voxel_size_um,
        tifxyz_step_out_vx=args.tifxyz_step_vx,
        opt_steps=args.opt_steps,
    )
    res = trace_large_sheet_from_seed(
        streamer=streamer,
        m7_predictor=m7,
        cfg=cfg,
        device=dev,
        umbilicus=umb,
        seed_zyx_out=seed_zyx,  # type: ignore[arg-type]
        auto_z_center_work=args.auto_z_work,
        preferred_theta_deg=args.theta_deg,
    )

    out_tif = Path(args.out_tifxyz)
    scale_xy = (1.0 / float(args.tifxyz_step_vx), 1.0 / float(args.tifxyz_step_vx))
    meta = write_vc3d_tifxyz_from_xyz(
        tifxyz_dir=out_tif,
        x=res.x_out,
        y=res.y_out,
        z=res.z_out,
        valid_mask=res.valid_out,
        scale_xy=scale_xy,
        voxel_size_um=args.output_voxel_size_um,
        segment_uuid=args.segment_id or out_tif.stem,
        extra_channels={
            "cycle_error": res.cycle_err_out,
            "ridge_lock": res.ridge_lock_out,
        },
        extra_meta={"solver": "vc-cycle-sheet/trace-from-seed", "coord_divisor": args.coord_divisor},
    )
    spec_check = validate_vc3d_tifxyz_dir(out_tif)
    if not spec_check["ok"]:
        raise RuntimeError(f"Generated .tifxyz failed VC3D spec validation: {spec_check}")

    out_artifacts = Path(args.artifacts_dir) if args.artifacts_dir else out_tif.parent
    out_artifacts.mkdir(parents=True, exist_ok=True)
    stem = args.segment_id or out_tif.stem
    n_v, n_f = write_masked_ply_from_xyz(
        out_artifacts / f"{stem}.ply", res.x_out, res.y_out, res.z_out, res.valid_out, subsample=2
    )
    _save_u8_fiber_png(out_artifacts / f"{stem}_fiber_unwrap.png", res.fiber_var, res.valid_solver)
    render_large_sheet_diagnostic_panel(res, title_prefix=stem, out_png=out_artifacts / f"{stem}_diagnostic.png")

    if res.ablation_sheets_work is not None:
        flat_npz = {}
        for m_name, d_m in res.ablation_sheets_work.items():
            for arr_k, arr_v in d_m.items():
                flat_npz[f"{m_name}__{arr_k}"] = arr_v
        flat_npz["preview__ct_mid_xy"] = res.ct_mid_xy.astype(np.float16)
        flat_npz["preview__fiber_var"] = res.fiber_var[::2, ::2].astype(np.float16)
        flat_npz["preview__valid_solver"] = res.valid_solver[::2, ::2].astype(np.uint8)
        flat_npz["preview__cycle_err"] = res.cycle_err_solver[::2, ::2].astype(np.float16)
        for tk, tv in res.u_traces_mid_xy.items():
            flat_npz[f"preview__uxy_{tk}"] = np.asarray(tv)
        np.savez_compressed(out_artifacts / f"{stem}_ablation_3d.npz", **flat_npz)

    report = {
        "mode": "trace-from-seed",
        "segment_id": stem,
        "tifxyz_dir": out_tif.name,
        "tifxyz_meta": meta,
        "tifxyz_spec_validation": spec_check,
        "ply_vertices": n_v,
        "ply_faces": n_f,
        "metrics": res.metrics_comparison,
    }
    (out_artifacts / f"{stem}_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    return 0


def _cmd_snap_and_audit(args: argparse.Namespace) -> int:
    dev = _resolve_device(args.device)
    surf_in = read_vc3d_tifxyz(args.in_tifxyz)
    streamer = OpenScrollZarrStreamer(
        zarr_source=args.zarr,
        s3_fallback_url=args.s3_fallback_url,
        cache_dir=args.cache_dir,
        max_workers=args.io_workers,
    )
    m7 = SurfaceM7PurePredictor(
        model_dir=args.m7_model_dir,
        device=dev,
        auto_download_hf=not args.no_hf_download,
    )
    cfg = TifxyzSnapAuditConfig(
        coord_divisor=args.coord_divisor,
        output_voxel_size_um=args.output_voxel_size_um,
        ray_half_span_work_vox=args.ray_half_span_vox,
        opt_steps=args.opt_steps,
        roi_max_rows=args.roi_max_rows,
        roi_max_cols=args.roi_max_cols,
    )
    seed_rc = (int(args.seed_rc[0]), int(args.seed_rc[1])) if getattr(args, "seed_rc", None) is not None else None
    if getattr(args, "seam_gated_v34", False):
        res = repair_tifxyz_seam_gated_v34(surf_in=surf_in, streamer=streamer, m7_predictor=m7, cfg=cfg, device=dev, seed_rc=seed_rc)
        solver_tag = "vc-cycle-sheet/snap-and-audit-tifxyz+seam-gated-v34"
    else:
        res = snap_and_audit_tifxyz(surf_in=surf_in, streamer=streamer, m7_predictor=m7, cfg=cfg, device=dev)
        solver_tag = "vc-cycle-sheet/snap-and-audit-tifxyz"

    out_tif = Path(args.out_tifxyz)
    stem = args.segment_id or out_tif.stem
    meta = write_vc3d_tifxyz_from_xyz(
        tifxyz_dir=out_tif,
        x=res.x_snapped,
        y=res.y_snapped,
        z=res.z_snapped,
        valid_mask=res.valid_snapped,
        scale_xy=res.in_surface_crop.scale_xy,
        voxel_size_um=args.output_voxel_size_um,
        segment_uuid=stem,
        extra_channels={
            "normal_shift_vx": res.delta_snap_work_vox * float(args.coord_divisor),
            "switch_seam_score": res.switch_seam_score,
            "ridge_lock": res.ridge_after,
        },
        extra_meta={"solver": solver_tag, "coord_divisor": args.coord_divisor},
    )
    spec_check = validate_vc3d_tifxyz_dir(out_tif)
    if not spec_check["ok"]:
        raise RuntimeError(f"Snapped .tifxyz failed VC3D spec validation: {spec_check}")

    out_artifacts = Path(args.artifacts_dir) if args.artifacts_dir else out_tif.parent
    out_artifacts.mkdir(parents=True, exist_ok=True)
    _save_u8_fiber_png(out_artifacts / f"{stem}_fiber_before.png", res.fiber_before, res.valid_snapped)
    _save_u8_fiber_png(out_artifacts / f"{stem}_fiber_after.png", res.fiber_after, res.valid_snapped)
    render_tifxyz_snap_audit_panel(res, title_prefix=stem, out_png=out_artifacts / f"{stem}_snap_audit.png")

    report = {
        "mode": "snap-and-audit-tifxyz",
        "segment_id": stem,
        "in_tifxyz": Path(args.in_tifxyz).name,
        "out_tifxyz": out_tif.name,
        "tifxyz_meta": meta,
        "tifxyz_spec_validation": spec_check,
        "metrics": res.metrics,
    }
    (out_artifacts / f"{stem}_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    return 0


def _discover_vc3d_segments(in_dir: Path) -> list[Path]:
    """Discover all valid VC3D `.tifxyz` or bare segment folders inside `in_dir`."""
    found: list[Path] = []
    if not in_dir.is_dir():
        return found
    for child in sorted(in_dir.iterdir()):
        if not child.is_dir():
            continue
        if (child / "x.tif").is_file() and (child / "y.tif").is_file() and (child / "z.tif").is_file() and (child / "meta.json").is_file():
            found.append(child)
    return found


def _cmd_batch_vc3d_dir(args: argparse.Namespace) -> int:
    in_root = Path(args.in_dir)
    out_root = Path(args.out_dir)
    seg_dirs = _discover_vc3d_segments(in_root)
    if args.max_segments > 0:
        seg_dirs = seg_dirs[: int(args.max_segments)]
    if not seg_dirs:
        raise ValueError(f"No VC3D .tifxyz segment directories (with x.tif/y.tif/z.tif/meta.json) found in {in_root}")

    dev = _resolve_device(args.device)
    streamer = OpenScrollZarrStreamer(
        zarr_source=args.zarr,
        s3_fallback_url=args.s3_fallback_url,
        cache_dir=args.cache_dir,
        max_workers=args.io_workers,
    )
    m7 = SurfaceM7PurePredictor(
        model_dir=args.m7_model_dir,
        device=dev,
        auto_download_hf=not args.no_hf_download,
    )
    cfg = TifxyzSnapAuditConfig(
        coord_divisor=args.coord_divisor,
        output_voxel_size_um=args.output_voxel_size_um,
        ray_half_span_work_vox=args.ray_half_span_vox,
        opt_steps=args.opt_steps,
        roi_max_rows=args.roi_max_rows,
        roi_max_cols=args.roi_max_cols,
    )

    out_root.mkdir(parents=True, exist_ok=True)
    diag_dir = out_root / "_vc_cycle_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    leaderboard: list[dict] = []
    for seg_path in seg_dirs:
        surf_in = read_vc3d_tifxyz(seg_path)
        if getattr(args, "seam_gated_v34", False):
            res = repair_tifxyz_seam_gated_v34(surf_in=surf_in, streamer=streamer, m7_predictor=m7, cfg=cfg, device=dev)
            solver_tag = "vc-cycle-sheet/batch-vc3d-dir+seam-gated-v34"
        else:
            res = snap_and_audit_tifxyz(surf_in=surf_in, streamer=streamer, m7_predictor=m7, cfg=cfg, device=dev)
            solver_tag = "vc-cycle-sheet/batch-vc3d-dir"
        out_seg = out_root / seg_path.name
        stem = seg_path.stem if seg_path.name.endswith(".tifxyz") else seg_path.name
        write_vc3d_tifxyz_from_xyz(
            tifxyz_dir=out_seg,
            x=res.x_snapped,
            y=res.y_snapped,
            z=res.z_snapped,
            valid_mask=res.valid_snapped,
            scale_xy=res.in_surface_crop.scale_xy,
            voxel_size_um=args.output_voxel_size_um,
            segment_uuid=stem,
            extra_channels={
                "normal_shift_vx": res.delta_snap_work_vox * float(args.coord_divisor),
                "switch_seam_score": res.switch_seam_score,
                "ridge_lock": res.ridge_after,
            },
            extra_meta={"solver": solver_tag, "coord_divisor": args.coord_divisor},
        )
        spec_check = validate_vc3d_tifxyz_dir(out_seg)
        if not spec_check["ok"]:
            raise RuntimeError(f"Batch-refined segment {out_seg} failed VC3D spec validation: {spec_check}")

        if not args.skip_png:
            _save_u8_fiber_png(diag_dir / f"{stem}_fiber_after.png", res.fiber_after, res.valid_snapped)
            render_tifxyz_snap_audit_panel(res, title_prefix=stem, out_png=diag_dir / f"{stem}_snap_audit.png")

        leaderboard.append({
            "segment_dir": seg_path.name,
            "segment_id": stem,
            "flagged_switch_vertex_frac": res.metrics["flagged_switch_vertex_frac"],
            "needs_switch_review": bool(res.metrics["flagged_switch_vertex_frac"] >= 0.05),
            "mean_ridge_lock_before": res.metrics["mean_ridge_lock_before"],
            "mean_ridge_lock_after": res.metrics["mean_ridge_lock_after"],
            "off_lamina_reduction_pct": res.metrics["off_lamina_reduction_pct"],
            "valid_area_cm2": res.metrics["valid_area_cm2"],
            "metrics": res.metrics,
        })

    leaderboard.sort(key=lambda r: (-float(r["flagged_switch_vertex_frac"]), -float(r["valid_area_cm2"])))
    summary = {
        "mode": "batch-vc3d-dir",
        "in_dir": str(in_root.name),
        "out_dir": str(out_root.name),
        "segments_processed": len(leaderboard),
        "segments_flagged_for_switch_review": sum(1 for r in leaderboard if r["needs_switch_review"]),
        "total_valid_area_cm2": round(sum(float(r["valid_area_cm2"]) for r in leaderboard), 3),
        "mean_ridge_lock_before": round(float(np.mean([r["mean_ridge_lock_before"] for r in leaderboard])), 4),
        "mean_ridge_lock_after": round(float(np.mean([r["mean_ridge_lock_after"] for r in leaderboard])), 4),
        "leaderboard": leaderboard,
    }
    (out_root / "batch_audit_leaderboard.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "leaderboard"}, indent=2))
    return 0


def _cmd_detect_switches(args: argparse.Namespace) -> int:
    dev = _resolve_device(args.device)
    in_path = Path(args.in_tifxyz)
    if args.surface_zarr:
        surf_streamer = OpenScrollZarrStreamer(
            zarr_source=args.surface_zarr,
            cache_dir=args.cache_dir,
            max_workers=args.io_workers,
        )
        ct_streamer = None
        m7 = None
    else:
        if not args.zarr:
            raise ValueError("Provide either `--surface-zarr` (precomputed surface-m7 OME-Zarr) or `--zarr` (raw CT OME-Zarr).")
        surf_streamer = None
        ct_streamer = OpenScrollZarrStreamer(
            zarr_source=args.zarr,
            s3_fallback_url=args.s3_fallback_url,
            cache_dir=args.cache_dir,
            max_workers=args.io_workers,
        )
        m7 = SurfaceM7PurePredictor(
            model_dir=args.m7_model_dir,
            device=dev,
            auto_download_hf=not args.no_hf_download,
        )

    thr = float(args.threshold) if args.threshold is not None else float(SWITCH_OPERATING_THRESHOLDS[args.operating_mode])
    seg_dirs = _discover_vc3d_segments(in_path) if (in_path.is_dir() and not (in_path / "x.tif").is_file()) else [in_path]

    alarms_map: dict[str, list[list[float]]] = {}
    details: dict[str, dict] = {}
    for seg_p in seg_dirs:
        pid = seg_p.stem if seg_p.name.endswith(".tifxyz") else seg_p.name
        res = detect_switches_tifxyz_v34(
            seg_p,
            surface_streamer=surf_streamer,
            ct_streamer=ct_streamer,
            m7_predictor=m7,
            coord_divisor=args.coord_divisor,
            threshold=thr,
            device=dev,
        )
        alarms_map[pid] = res["alarms_xyz"]
        details[pid] = res

    if args.out_alarms_json:
        out_al = Path(args.out_alarms_json)
        out_al.parent.mkdir(parents=True, exist_ok=True)
        out_al.write_text(json.dumps(alarms_map, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.out_candidates_json:
        out_cd = Path(args.out_candidates_json)
        out_cd.parent.mkdir(parents=True, exist_ok=True)
        out_cd.write_text(json.dumps(details, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    summary_out = {
        "mode": "detect-switches",
        "operating_mode": args.operating_mode if args.threshold is None else "custom",
        "threshold": round(thr, 4),
        "patches_processed": len(seg_dirs),
        "total_alarms": sum(len(v) for v in alarms_map.values()),
        "total_scored_candidates": sum(len(v["candidates"]) for v in details.values()),
    }
    print(json.dumps(summary_out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vc-cycle-sheet",
        description="2D Variational Bidirectional Cycle-Consistent Sheet Unwrapper & VC3D .tifxyz Refiner/Auditor",
    )
    sub = p.add_subparsers(dest="subcommand", required=True)

    # Subcommand 1: trace-from-seed
    p1 = sub.add_parser("trace-from-seed", help="Unwrap a 6-15 cm^2 continuous single papyrus sheet from an OME-Zarr scroll")
    p1.add_argument("--zarr", required=True, help="Local OME-Zarr array path or s3:// / https:// open-data URL")
    p1.add_argument("--s3-fallback-url", default=None, help="Optional HTTPS/S3 fallback URL for missing local chunks")
    p1.add_argument("--cache-dir", default=None, help="Optional local chunk cache directory for S3 streaming")
    p1.add_argument("--umbilicus", default=None, help="Optional official umbilicus.json (auto-estimated via IRLS if omitted)")
    p1.add_argument("--m7-model-dir", default="scrollprize_m7_cache", help="Path to scrollprize/surface_m7_nnunet (or 'analytic')")
    p1.add_argument("--no-hf-download", action="store_true", help="Disable automatic Hugging Face model download")
    p1.add_argument("--seed-zyx", nargs=3, type=float, default=None, metavar=("Z", "Y", "X"), help="Seed in output coordinate frame")
    p1.add_argument("--auto-z-work", type=int, default=None, help="Working Z slice for automatic seed selection")
    p1.add_argument("--theta-deg", type=float, default=35.0, help="Preferred polar angle (deg) for automatic seed selection")
    p1.add_argument("--arc-mm", type=float, default=44.0, help="Target physical arc width in mm (default: 44.0)")
    p1.add_argument("--axial-mm", type=float, default=22.0, help="Target physical axial height in mm (default: 22.0 -> 9.68 cm^2)")
    p1.add_argument("--radial-band-vox", type=int, default=96, help="Radial corridor thickness in working voxels (default: 96)")
    p1.add_argument("--coord-divisor", type=float, default=4.0, help="Working Zarr / output .tifxyz voxel ratio (4.0 for L2->L0, 1.0 for L0)")
    p1.add_argument("--output-voxel-size-um", type=float, default=2.4, help="Output .tifxyz voxel size in um (default: 2.4)")
    p1.add_argument("--tifxyz-step-vx", type=float, default=20.0, help="Output .tifxyz grid step in output voxels (20 -> scale=[0.05,0.05])")
    p1.add_argument("--opt-steps", type=int, default=90)
    p1.add_argument("--io-workers", type=int, default=24)
    p1.add_argument("--device", default="auto")
    p1.add_argument("--segment-id", default=None)
    p1.add_argument("--out-tifxyz", required=True, help="Output .tifxyz directory path")
    p1.add_argument("--artifacts-dir", default=None, help="Directory for diagnostic PNG, fiber render, .ply, and JSON metrics")
    p1.set_defaults(func=_cmd_trace_from_seed)

    # Subcommand 2: snap-and-audit-tifxyz
    p2 = sub.add_parser("snap-and-audit-tifxyz", help="Sub-voxel snap an existing VC3D .tifxyz mesh & audit sheet-switch seams")
    p2.add_argument("--in-tifxyz", required=True, help="Input .tifxyz directory path")
    p2.add_argument("--zarr", required=True, help="Local OME-Zarr array path or s3:// / https:// open-data URL")
    p2.add_argument("--s3-fallback-url", default=None)
    p2.add_argument("--cache-dir", default=None)
    p2.add_argument("--m7-model-dir", default="scrollprize_m7_cache")
    p2.add_argument("--no-hf-download", action="store_true")
    p2.add_argument("--coord-divisor", type=float, default=4.0, help="Working Zarr / .tifxyz coordinate ratio (4.0 for L2, 1.0 for L0)")
    p2.add_argument("--output-voxel-size-um", type=float, default=2.4)
    p2.add_argument("--ray-half-span-vox", type=float, default=13.0)
    p2.add_argument("--roi-max-rows", type=int, default=960, help="Max UV rows to process (0 = entire .tifxyz)")
    p2.add_argument("--roi-max-cols", type=int, default=1280, help="Max UV cols to process (0 = entire .tifxyz)")
    p2.add_argument("--opt-steps", type=int, default=80)
    p2.add_argument("--seam-gated-v34", action="store_true", help="Enable Seam-Gated V3.4 5-layer foliated Roof-Duality QPBO selective layer-slip repair")
    p2.add_argument("--seed-rc", nargs=2, type=int, default=None, metavar=("ROW", "COL"), help="Optional anchor (row, col) on the crop grid for V3.4 layer-slip repair")
    p2.add_argument("--io-workers", type=int, default=24)
    p2.add_argument("--device", default="auto")
    p2.add_argument("--segment-id", default=None)
    p2.add_argument("--out-tifxyz", required=True, help="Output refined .tifxyz directory path")
    p2.add_argument("--artifacts-dir", default=None)
    p2.set_defaults(func=_cmd_snap_and_audit)

    # Subcommand 3: batch-vc3d-dir
    p3 = sub.add_parser(
        "batch-vc3d-dir",
        help="Batch-snap & switch-audit an entire VC3D paths/ folder into a drop-in refined paths/ directory",
    )
    p3.add_argument("--in-dir", required=True, help="Input VC3D paths/ folder containing .tifxyz or segment directories")
    p3.add_argument("--zarr", required=True, help="Local OME-Zarr array path or s3:// / https:// open-data URL")
    p3.add_argument("--out-dir", required=True, help="Output drop-in VC3D paths_refined/ folder")
    p3.add_argument("--s3-fallback-url", default=None)
    p3.add_argument("--cache-dir", default=None)
    p3.add_argument("--m7-model-dir", default="scrollprize_m7_cache")
    p3.add_argument("--no-hf-download", action="store_true")
    p3.add_argument("--coord-divisor", type=float, default=4.0)
    p3.add_argument("--output-voxel-size-um", type=float, default=2.4)
    p3.add_argument("--ray-half-span-vox", type=float, default=13.0)
    p3.add_argument("--roi-max-rows", type=int, default=960)
    p3.add_argument("--roi-max-cols", type=int, default=1280)
    p3.add_argument("--opt-steps", type=int, default=80)
    p3.add_argument("--seam-gated-v34", action="store_true", help="Enable Seam-Gated V3.4 selective layer-slip repair across all segments")
    p3.add_argument("--max-segments", type=int, default=0, help="Optional cap on segments processed (0 = all)")
    p3.add_argument("--skip-png", action="store_true", help="Skip diagnostic PNG rendering for maximum throughput")
    p3.add_argument("--io-workers", type=int, default=24)
    p3.add_argument("--device", default="auto")
    p3.set_defaults(func=_cmd_batch_vc3d_dir)

    # Subcommand 4: detect-switches (SwitchBench-compatible V3.4 continuous-score sheet-switch detector)
    p4 = sub.add_parser(
        "detect-switches",
        help="Run V3.4 adaptive-d_wrap sheet-switch detector and export SwitchBench-compatible [x,y,z] alarms + continuous scores",
    )
    p4.add_argument("--in-tifxyz", required=True, help="Single .tifxyz patch directory OR parent directory of multiple patches")
    p4.add_argument("--surface-zarr", default=None, help="Precomputed surface-m7 OME-Zarr path or s3:// / https:// URL")
    p4.add_argument("--zarr", default=None, help="Raw CT OME-Zarr path or s3:// / https:// URL (used if --surface-zarr is omitted)")
    p4.add_argument("--s3-fallback-url", default=None)
    p4.add_argument("--cache-dir", default=None)
    p4.add_argument("--m7-model-dir", default="scrollprize_m7_cache")
    p4.add_argument("--no-hf-download", action="store_true")
    p4.add_argument("--coord-divisor", type=float, default=1.0, help="Patch / Zarr voxel ratio (1.0 for L2 SwitchBench patches, 4.0 for L0->L2)")
    p4.add_argument(
        "--operating-mode",
        choices=list(SWITCH_OPERATING_THRESHOLDS.keys()),
        default="matched-fa",
        help="Preset threshold mode: ultra-low-fa (0.9023), matched-fa (0.8648, <= OneSheet FA), balanced (0.5829), high-recall (0.35)",
    )
    p4.add_argument("--threshold", type=float, default=None, help="Optional explicit confidence threshold in [0, 1]")
    p4.add_argument("--out-alarms-json", default=None, help="Output JSON path in official SwitchBench {'patch_id': [[x,y,z], ...]} format")
    p4.add_argument("--out-candidates-json", default=None, help="Optional output JSON path with full continuous candidate scores & metadata")
    p4.add_argument("--io-workers", type=int, default=24)
    p4.add_argument("--device", default="auto")
    p4.set_defaults(func=_cmd_detect_switches)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
