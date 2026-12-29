"""Parallel Multi-GPU Full Benchmark Suite for the $20,000 Dec 31 Open-Source Submission (`vc-cycle-sheet`).

Strictly uses ONLY already-public Herculaneum scrolls (`PHercParis4`, `PHerc0139`, `PHerc1667`, `PHerc0172`),
raw CT OME-Zarr volumes (local + live AWS Open Data S3), public `umbilicus.json` / self-supervised IRLS,
public `.tifxyz` geometry meshes (`mesh_x, mesh_y, mesh_z, meta_json` ONLY — ZERO ink labels or ink models!),
and the whitelisted public `scrollprize/surface_m7_nnunet` 3D surface detector.

Mode 1 (`trace-from-seed`): 8 Large-Area (`7.6 - 12.0 cm^2`) Single-Sheet Unwraps across 4 Public Scrolls.
Mode 2 (`snap-and-audit-tifxyz`): 9 Real Official Public `.tifxyz` Segments + 6 Ground-Truth Wiggle &
       Sheet-Switch Seam Recovery Benchmarks on Real Herculaneum CT.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from vc_cycle_sheet.cli import main as vc_cli_main
from vc_cycle_sheet.tifxyz_io import read_vc3d_tifxyz
from vc_cycle_sheet.variational_core import (
    TifxyzSnapAuditConfig,
    compute_smooth_quadmesh_normals,
    crop_tifxyz_high_density_roi,
    snap_and_audit_tifxyz,
)
from vc_cycle_sheet.viz import render_tifxyz_snap_audit_panel
from vc_cycle_sheet.zarr_stream import OpenScrollZarrStreamer, SurfaceM7PurePredictor
from vc_cycle_sheet.tifxyz_io import write_vc3d_tifxyz_from_xyz

S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"


def _roc_auc_binary(y_true: np.ndarray, y_score: np.ndarray) -> float:
    yt = y_true.reshape(-1).astype(bool)
    ys = y_score.reshape(-1).astype(np.float64)
    pos = ys[yt]
    neg = ys[~yt]
    if len(pos) == 0 or len(neg) == 0:
        return 1.0
    all_v = np.concatenate([pos, neg])
    order = np.argsort(all_v, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_v) + 1, dtype=np.float64)
    sorted_v = all_v[order]
    i, n = 0, len(sorted_v)
    while i < n:
        j = i + 1
        while j < n and sorted_v[j] == sorted_v[i]:
            j += 1
        if j > i + 1:
            ranks[order[i:j]] = 0.5 * float(i + 1 + j)
        i = j
    r_pos = float(ranks[: len(pos)].sum())
    n_p, n_n = float(len(pos)), float(len(neg))
    return float(np.clip((r_pos - 0.5 * n_p * (n_p + 1.0)) / (n_p * n_n), 0.0, 1.0))


def _mode1_specs(extracted_root: Path, out_root: Path) -> List[Dict[str, Any]]:
    s3_cache_root = out_root / "_s3_chunk_cache"
    p4_zarr = extracted_root / "zarr_volumes/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2"
    p4_s3 = f"{S3_BASE}/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2"
    p4_umb = extracted_root / "gold_24_clean_bundles/scroll_metadata/PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json"

    p139_zarr = extracted_root / "zarr_volumes/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/2"
    p139_s3 = f"{S3_BASE}/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/2"
    p139_umb = extracted_root / "gold_24_clean_bundles/scroll_metadata/PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json"

    p1667_zarr = extracted_root / "zarr_volumes/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2"
    p1667_s3 = f"{S3_BASE}/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2"

    p172_s3 = f"{S3_BASE}/PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr/1"

    return [
        {
            "seg_id": "PHercParis4_secA_10cm2",
            "scroll": "PHercParis4",
            "zarr": str(p4_zarr),
            "s3_fb": p4_s3,
            "cache": str(s3_cache_root / "PHercParis4_L2"),
            "umb": str(p4_umb),
            "seed_zyx": [45911.5, 15125.7, 20959.6],
            "auto_z": None,
            "theta": 0.0,
            "arc_mm": 40.0,
            "axial_mm": 25.0,
            "cdiv": 4.0,
            "vox_um": 2.400,
            "step_vx": 20.0,
        },
        {
            "seg_id": "PHercParis4_secB_12cm2",
            "scroll": "PHercParis4",
            "zarr": str(p4_zarr),
            "s3_fb": p4_s3,
            "cache": str(s3_cache_root / "PHercParis4_L2"),
            "umb": str(p4_umb),
            "seed_zyx": [50692.9, 18636.7, 19781.5],
            "auto_z": None,
            "theta": 0.0,
            "arc_mm": 44.0,
            "axial_mm": 25.0,
            "cdiv": 4.0,
            "vox_um": 2.400,
            "step_vx": 20.0,
        },
        {
            "seg_id": "PHerc0139_secA_10cm2",
            "scroll": "PHerc0139",
            "zarr": str(p139_zarr),
            "s3_fb": p139_s3,
            "cache": str(s3_cache_root / "PHerc0139_L2"),
            "umb": str(p139_umb),
            "seed_zyx": [17676.8, 14038.4, 9406.0],
            "auto_z": None,
            "theta": 0.0,
            "arc_mm": 42.0,
            "axial_mm": 23.5,
            "cdiv": 4.0,
            "vox_um": 2.399,
            "step_vx": 20.0,
        },
        {
            "seg_id": "PHerc0139_secB_12cm2",
            "scroll": "PHerc0139",
            "zarr": str(p139_zarr),
            "s3_fb": p139_s3,
            "cache": str(s3_cache_root / "PHerc0139_L2"),
            "umb": str(p139_umb),
            "seed_zyx": [18327.6, 9150.7, 11203.9],
            "auto_z": None,
            "theta": 0.0,
            "arc_mm": 45.0,
            "axial_mm": 24.5,
            "cdiv": 4.0,
            "vox_um": 2.399,
            "step_vx": 20.0,
        },
        {
            "seg_id": "PHerc1667_secA_9cm2",
            "scroll": "PHerc1667",
            "zarr": str(p1667_zarr),
            "s3_fb": p1667_s3,
            "cache": str(s3_cache_root / "PHerc1667_L2"),
            "umb": None,
            "seed_zyx": [19121.6, 5103.1, 9458.1],
            "auto_z": None,
            "theta": 0.0,
            "arc_mm": 40.0,
            "axial_mm": 22.5,
            "cdiv": 4.0,
            "vox_um": 2.399,
            "step_vx": 20.0,
        },
        {
            "seg_id": "PHerc1667_secB_10cm2",
            "scroll": "PHerc1667",
            "zarr": str(p1667_zarr),
            "s3_fb": p1667_s3,
            "cache": str(s3_cache_root / "PHerc1667_L2"),
            "umb": None,
            "seed_zyx": [20617.4, 4379.0, 9802.7],
            "auto_z": None,
            "theta": 0.0,
            "arc_mm": 42.0,
            "axial_mm": 23.5,
            "cdiv": 4.0,
            "vox_um": 2.399,
            "step_vx": 20.0,
        },
        {
            "seg_id": "PHerc0172_S3_secA_8cm2",
            "scroll": "PHerc0172",
            "zarr": p172_s3,
            "s3_fb": None,
            "cache": str(s3_cache_root / "PHerc0172_L1"),
            "umb": None,
            "seed_zyx": None,
            "auto_z": 4800,
            "theta": 30.0,
            "arc_mm": 38.0,
            "axial_mm": 21.0,
            "cdiv": 2.0,
            "vox_um": 7.910,
            "step_vx": 10.0,
        },
        {
            "seg_id": "PHerc0172_S3_secB_10cm2",
            "scroll": "PHerc0172",
            "zarr": p172_s3,
            "s3_fb": None,
            "cache": str(s3_cache_root / "PHerc0172_L1"),
            "umb": None,
            "seed_zyx": None,
            "auto_z": 6100,
            "theta": 135.0,
            "arc_mm": 44.0,
            "axial_mm": 22.5,
            "cdiv": 2.0,
            "vox_um": 7.910,
            "step_vx": 10.0,
        },
    ]


def run_worker_mode1(extracted_root: Path, out_root: Path, shard_idx: int = 0, num_shards: int = 1, mode1_subdir: str = "mode1_large_area_unwraps") -> None:
    m7_dir = extracted_root / "hf_models/scrollprize__surface_m7_nnunet"
    m1_dir = out_root / mode1_subdir
    m1_dir.mkdir(parents=True, exist_ok=True)
    specs = _mode1_specs(extracted_root, out_root)[shard_idx::num_shards]

    for sp in specs:
        seg_id = sp["seg_id"]
        print(f"[Worker-Mode1 s{shard_idx}] Starting {seg_id} ({sp['scroll']})...", flush=True)
        seg_folder = m1_dir / seg_id
        out_tif = seg_folder / f"{seg_id}.tifxyz"
        argv = [
            "trace-from-seed",
            "--zarr", sp["zarr"],
            "--cache-dir", sp["cache"],
            "--m7-model-dir", str(m7_dir),
            "--no-hf-download",
            "--arc-mm", str(sp["arc_mm"]),
            "--axial-mm", str(sp["axial_mm"]),
            "--radial-band-vox", "64",
            "--coord-divisor", str(sp["cdiv"]),
            "--output-voxel-size-um", str(sp["vox_um"]),
            "--tifxyz-step-vx", str(sp["step_vx"]),
            "--segment-id", seg_id,
            "--out-tifxyz", str(out_tif),
            "--artifacts-dir", str(seg_folder),
            "--device", "cuda",
        ]
        if sp["seed_zyx"] is not None:
            argv.extend(["--seed-zyx", *[str(v) for v in sp["seed_zyx"]]])
        else:
            argv.extend(["--auto-z-work", str(sp["auto_z"]), "--theta-deg", str(sp["theta"])])
        if sp["s3_fb"]:
            argv.extend(["--s3-fallback-url", sp["s3_fb"]])
        if sp["umb"]:
            argv.extend(["--umbilicus", sp["umb"]])

        vc_cli_main(argv)
        rep = json.loads((seg_folder / f"{seg_id}_metrics.json").read_text(encoding="utf-8"))
        rep["scroll_id"] = sp["scroll"]
        (seg_folder / f"{seg_id}_metrics.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(
            f"[Worker-Mode1 s{shard_idx}] DONE {seg_id}: valid_area={rep['metrics']['unwrapped_valid_area_cm2']:.2f} cm^2 | "
            f"lock={rep['metrics']['variational_2d_cycle']['mean_sheet_ridge_lock']:.4f} | "
            f"jumps={rep['metrics']['variational_2d_cycle']['wrap_jump_edges']} | "
            f"wall={rep['metrics']['wall_total_sec']:.1f}s",
            flush=True,
        )


def _materialize_pure_public_tifxyz(npz_path: Path, out_tifxyz_dir: Path) -> Dict[str, Any]:
    z = np.load(npz_path, allow_pickle=True)
    mx = z["mesh_x"].astype(np.float32)
    my = z["mesh_y"].astype(np.float32)
    mz = z["mesh_z"].astype(np.float32)
    meta_orig = json.loads(str(z["meta_json"]))
    spec = json.loads(str(z["spec_json"]))
    valid = np.isfinite(mx) & np.isfinite(my) & np.isfinite(mz) & (mx >= 0.0) & (my >= 0.0) & (mz > 0.0)
    sc = meta_orig.get("scale", [0.05, 0.05])
    out_vox_um = float(spec["voxel_size_um"]) / float(spec["coord_divisor"])
    write_vc3d_tifxyz_from_xyz(
        tifxyz_dir=out_tifxyz_dir,
        x=mx,
        y=my,
        z=mz,
        valid_mask=valid,
        scale_xy=(float(sc[0]), float(sc[1])),
        voxel_size_um=out_vox_um,
        segment_uuid=spec["s3_seg_id"],
    )
    return spec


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


def run_worker_mode2_real(extracted_root: Path, out_root: Path, shard_idx: int = 0, num_shards: int = 1) -> None:
    m7_dir = extracted_root / "hf_models/scrollprize__surface_m7_nnunet"
    seg_npz_dir = extracted_root / "gold_24_clean_bundles/gold_29_segments"
    m2_real_dir = out_root / "mode2_real_public_tifxyz"
    raw_tif_cache = out_root / "_materialized_public_tifxyz"
    s3_cache_root = out_root / "_s3_chunk_cache_m2"
    m2_real_dir.mkdir(parents=True, exist_ok=True)

    for fname in M2_NPZ_NAMES[shard_idx::num_shards]:
        npz_p = seg_npz_dir / fname
        spec_tmp = json.loads(str(np.load(npz_p, allow_pickle=True)["spec_json"]))
        label_name = spec_tmp["label_name"]
        scroll_id = spec_tmp["scroll_id"]
        vol_name = spec_tmp["s3_vol_name"]
        zlv = str(spec_tmp["zarr_level"])
        cdiv = float(spec_tmp["coord_divisor"])
        out_vox_um = float(spec_tmp["voxel_size_um"]) / cdiv

        in_tif = raw_tif_cache / f"{label_name}.tifxyz"
        _materialize_pure_public_tifxyz(npz_p, in_tif)

        zarr_local = extracted_root / f"zarr_volumes/{scroll_id}/volumes/{vol_name}/{zlv}"
        s3_fb = f"{S3_BASE}/{scroll_id}/volumes/{vol_name}/{zlv}"
        case_dir = m2_real_dir / label_name
        out_tif = case_dir / f"{label_name}_snapped.tifxyz"

        print(f"[Worker-Mode2 s{shard_idx}] Snapping & auditing real public .tifxyz: {label_name} ({scroll_id})...", flush=True)
        vc_cli_main([
            "snap-and-audit-tifxyz",
            "--in-tifxyz", str(in_tif),
            "--zarr", str(zarr_local),
            "--s3-fallback-url", s3_fb,
            "--cache-dir", str(s3_cache_root / f"{scroll_id}_{zlv}"),
            "--m7-model-dir", str(m7_dir),
            "--no-hf-download",
            "--coord-divisor", str(cdiv),
            "--output-voxel-size-um", str(out_vox_um),
            "--roi-max-rows", "560",
            "--roi-max-cols", "680",
            "--segment-id", label_name,
            "--out-tifxyz", str(out_tif),
            "--artifacts-dir", str(case_dir),
            "--device", "cuda",
        ])
        rep = json.loads((case_dir / f"{label_name}_metrics.json").read_text(encoding="utf-8"))
        rep["scroll_id"] = scroll_id
        (case_dir / f"{label_name}_metrics.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(
            f"[Worker-Mode2 s{shard_idx}] DONE {label_name}: area={rep['metrics']['valid_area_cm2']:.2f} cm^2 | "
            f"ridge {rep['metrics']['mean_ridge_lock_before']:.4f} -> {rep['metrics']['mean_ridge_lock_after']:.4f} | "
            f"off_lamina_reduction {rep['metrics']['off_lamina_reduction_pct']:.1f}% | wall={rep['metrics']['wall_total_sec']:.1f}s",
            flush=True,
        )


def run_worker_mode2_gt(extracted_root: Path, out_root: Path) -> List[Dict[str, Any]]:
    m7_dir = extracted_root / "hf_models/scrollprize__surface_m7_nnunet"
    seg_npz_dir = extracted_root / "gold_24_clean_bundles/gold_29_segments"
    m2_real_dir = out_root / "mode2_real_public_tifxyz"
    m2_gt_dir = out_root / "mode2_controlled_gt_recovery"
    s3_cache_root = out_root / "_s3_chunk_cache_m2"
    m2_gt_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda")
    m7_pred = SurfaceM7PurePredictor(m7_dir, device=dev, auto_download_hf=False)
    gt_targets = ["pherc0139-w016", "pherc1667-w028", "phercparis4-w01"]
    gt_records: List[Dict[str, Any]] = []

    for label_name in gt_targets:
        rec_match = json.loads((m2_real_dir / label_name / f"{label_name}_metrics.json").read_text(encoding="utf-8"))
        scroll_id = rec_match["scroll_id"]
        npz_p = seg_npz_dir / f"aligned__{label_name}.npz"
        spec_tmp = json.loads(str(np.load(npz_p, allow_pickle=True)["spec_json"]))
        vol_name = spec_tmp["s3_vol_name"]
        zlv = str(spec_tmp["zarr_level"])
        cdiv = float(spec_tmp["coord_divisor"])
        out_vox_um = float(spec_tmp["voxel_size_um"]) / cdiv
        work_um = float(spec_tmp["voxel_size_um"])
        d_wrap_w = float(rec_match["metrics"]["d_wrap_work_vox"])

        clean_surf_full = read_vc3d_tifxyz(m2_real_dir / label_name / f"{label_name}_snapped.tifxyz")
        clean_surf, _ = crop_tifxyz_high_density_roi(clean_surf_full, 440, 560)
        R, C = clean_surf.shape
        vm = clean_surf.valid_mask
        n_zyx, _, _ = compute_smooth_quadmesh_normals(clean_surf.x / cdiv, clean_surf.y / cdiv, clean_surf.z / cdiv, vm)

        streamer = OpenScrollZarrStreamer(
            zarr_source=extracted_root / f"zarr_volumes/{scroll_id}/volumes/{vol_name}/{zlv}",
            s3_fallback_url=f"{S3_BASE}/{scroll_id}/volumes/{vol_name}/{zlv}",
            cache_dir=s3_cache_root / f"{scroll_id}_{zlv}",
            max_workers=24,
        )
        cfg_gt = TifxyzSnapAuditConfig(
            coord_divisor=cdiv,
            output_voxel_size_um=out_vox_um,
            ray_half_span_work_vox=13.0,
            opt_steps=85,
            roi_max_rows=0,
            roi_max_cols=0,
        )

        rr, cc = np.meshgrid(np.arange(R, dtype=np.float32), np.arange(C, dtype=np.float32), indexing="ij")
        gt_wiggle_w = (1.95 * np.sin(2.0 * math.pi * cc / 44.0) * np.cos(2.0 * math.pi * rr / 38.0) + 0.65 * np.sin(2.0 * math.pi * cc / 17.0)).astype(np.float32)
        wig_surf, _ = crop_tifxyz_high_density_roi(clean_surf_full, 440, 560)
        wig_surf.x = np.where(vm, clean_surf.x + gt_wiggle_w * cdiv * n_zyx[2], -1.0).astype(np.float32)
        wig_surf.y = np.where(vm, clean_surf.y + gt_wiggle_w * cdiv * n_zyx[1], -1.0).astype(np.float32)
        wig_surf.z = np.where(vm, clean_surf.z + gt_wiggle_w * cdiv * n_zyx[0], -1.0).astype(np.float32)

        res_wig = snap_and_audit_tifxyz(wig_surf, streamer, m7_pred, cfg_gt, device=dev)
        v_ev = res_wig.valid_snapped & vm
        rmse_before_w = float(np.sqrt(np.mean(gt_wiggle_w[v_ev] ** 2)))
        residual_w = gt_wiggle_w + res_wig.delta_snap_work_vox
        rmse_after_w = float(np.sqrt(np.mean(residual_w[v_ev] ** 2)))
        render_tifxyz_snap_audit_panel(
            res_wig,
            title_prefix=f"{label_name} (Wiggle Recovery: {rmse_before_w*work_um:.1f}µm -> {rmse_after_w*work_um:.1f}µm RMSE)",
            out_png=m2_gt_dir / f"{label_name}_wiggle_recovery.png",
        )

        c_seam = int(round(0.58 * C))
        ramp = np.clip((cc - float(c_seam - 7)) / 14.0, 0.0, 1.0).astype(np.float32)
        gt_switch_w = (ramp * d_wrap_w).astype(np.float32)
        sw_surf, _ = crop_tifxyz_high_density_roi(clean_surf_full, 440, 560)
        sw_surf.x = np.where(vm, clean_surf.x + gt_switch_w * cdiv * n_zyx[2], -1.0).astype(np.float32)
        sw_surf.y = np.where(vm, clean_surf.y + gt_switch_w * cdiv * n_zyx[1], -1.0).astype(np.float32)
        sw_surf.z = np.where(vm, clean_surf.z + gt_switch_w * cdiv * n_zyx[0], -1.0).astype(np.float32)

        res_sw = snap_and_audit_tifxyz(sw_surf, streamer, m7_pred, cfg_gt, device=dev)
        v_sw = res_sw.valid_snapped & vm
        gt_is_switched = (ramp >= 0.50) & v_sw
        sw_region_score = np.abs(res_sw.delta_free_sheet_vox - res_sw.delta_snap_work_vox) / max(4.0, d_wrap_w)
        auc_sw = _roc_auc_binary(gt_is_switched[v_sw], sw_region_score[v_sw])
        pred_sw = sw_region_score[v_sw] >= 0.45
        tp = float((pred_sw & gt_is_switched[v_sw]).sum())
        fp = float((pred_sw & ~gt_is_switched[v_sw]).sum())
        fn = float((~pred_sw & gt_is_switched[v_sw]).sum())
        f1_sw = (2.0 * tp) / max(1.0, 2.0 * tp + fp + fn)

        render_tifxyz_snap_audit_panel(
            res_sw,
            title_prefix=f"{label_name} (Gradual +1-Wrap Switch Audit: AUROC={auc_sw:.4f}, F1={f1_sw:.4f})",
            out_png=m2_gt_dir / f"{label_name}_sheet_switch_audit.png",
        )

        gt_entry = {
            "segment_id": label_name,
            "scroll_id": scroll_id,
            "d_wrap_um": round(d_wrap_w * work_um, 2),
            "wiggle_rmse_before_vox": round(rmse_before_w, 4),
            "wiggle_rmse_after_vox": round(rmse_after_w, 4),
            "wiggle_rmse_before_um": round(rmse_before_w * work_um, 2),
            "wiggle_rmse_after_um": round(rmse_after_w * work_um, 2),
            "wiggle_error_reduction_pct": round(100.0 * (1.0 - rmse_after_w / max(rmse_before_w, 1e-5)), 2),
            "wiggle_ridge_lock_before": res_wig.metrics["mean_ridge_lock_before"],
            "wiggle_ridge_lock_after": res_wig.metrics["mean_ridge_lock_after"],
            "switch_detection_auroc": round(auc_sw, 4),
            "switch_detection_f1": round(f1_sw, 4),
        }
        gt_records.append(gt_entry)
        print(f"[Worker-Mode2-GT] {label_name}: {gt_entry}", flush=True)
    return gt_records


def render_executive_summary_figures(m1: Dict[str, Any], m2: Dict[str, Any], out_root: Path) -> None:
    cases1 = m1["cases"]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.4), dpi=175)
    labels1 = [c["segment_id"].replace("_sec", "\nsec").replace("_S3", "-S3") for c in cases1]
    x = np.arange(len(cases1))
    w = 0.26

    b_lk = [c["metrics"]["intensity_baseline"]["mean_sheet_ridge_lock"] for c in cases1]
    g_lk = [c["metrics"]["greedy_1d_snap"]["mean_sheet_ridge_lock"] for c in cases1]
    v_lk = [c["metrics"]["variational_2d_cycle"]["mean_sheet_ridge_lock"] for c in cases1]
    axes[0].bar(x - w, b_lk, width=w, color="#ff9f1c", label="Intensity Baseline")
    axes[0].bar(x, g_lk, width=w, color="#ff3366", label="1D Row-Wise Greedy")
    axes[0].bar(x + w, v_lk, width=w, color="#19b359", label="2D Variational Cycle (Ours)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels1, fontsize=7.5, rotation=22)
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("Mean surface_m7 Ridge Lock")
    axes[0].set_title("Sub-Voxel Single-Sheet Ridge Lock Across 4 Scrolls", fontsize=10.5, fontweight="bold")
    axes[0].legend(fontsize=8.0)

    b_jp = [c["metrics"]["intensity_baseline"]["wrap_jump_edges"] for c in cases1]
    g_jp = [c["metrics"]["greedy_1d_snap"]["wrap_jump_edges"] for c in cases1]
    v_jp = [c["metrics"]["variational_2d_cycle"]["wrap_jump_edges"] for c in cases1]
    axes[1].bar(x - w, b_jp, width=w, color="#ff9f1c", label="Intensity Baseline")
    axes[1].bar(x, g_jp, width=w, color="#ff3366", label="1D Row-Wise Greedy")
    axes[1].bar(x + w, v_jp, width=w, color="#19b359", label="2D Variational Cycle (Ours)")
    axes[1].set_yscale("symlog", linthresh=1.0)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels1, fontsize=7.5, rotation=22)
    axes[1].set_ylabel("Inter-Wrap Jump Edges (symlog)")
    axes[1].set_title("Inter-Wrap Sheet Switches Across Large-Area Sheets", fontsize=10.5, fontweight="bold")
    axes[1].legend(fontsize=8.0)

    areas = [c["metrics"]["unwrapped_valid_area_cm2"] for c in cases1]
    walls = [c["metrics"]["wall_total_sec"] for c in cases1]
    axes[2].bar(x, areas, width=0.52, color="#2563eb", alpha=0.88, label="Valid Single-Sheet Area (cm²)")
    for bi, (ar, wl) in enumerate(zip(areas, walls)):
        axes[2].text(bi, ar + 0.25, f"{ar:.1f} cm²\n({wl:.0f}s)", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels1, fontsize=7.5, rotation=22)
    axes[2].set_ylim(0.0, max(1.0, max(areas)) * 1.28)
    axes[2].set_ylabel("Valid Unwrapped Area (cm²)")
    axes[2].set_title(f"Total Unwrapped Single-Sheet Area: {sum(areas):.1f} cm²", fontsize=10.5, fontweight="bold")

    fig.suptitle(
        "vc-cycle-sheet Mode 1 Summary: Multi-Scroll Large-Area (7–12 cm²/sheet) Single-Sheet Unwrapping",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_root / "fig_mode1_4scrolls_large_area_summary.png", bbox_inches="tight")
    plt.close(fig)

    real2 = m2["real_public_segments"]
    gt2 = m2["controlled_gt_recovery"]
    fig2, axes2 = plt.subplots(1, 3, figsize=(17.5, 5.3), dpi=175)

    x2 = np.arange(len(real2))
    lbl2 = [r["segment_id"].replace("pherc", "P") for r in real2]
    rb = [r["metrics"]["mean_ridge_lock_before"] for r in real2]
    ra = [r["metrics"]["mean_ridge_lock_after"] for r in real2]
    axes2[0].bar(x2 - 0.18, rb, width=0.35, color="#94a3b8", label="Official Input .tifxyz")
    axes2[0].bar(x2 + 0.18, ra, width=0.35, color="#16a34a", label="Snapped .tifxyz (Ours)")
    axes2[0].set_xticks(x2)
    axes2[0].set_xticklabels(lbl2, fontsize=8.0, rotation=24)
    axes2[0].set_ylim(0.0, 1.05)
    axes2[0].set_ylabel("Mean surface_m7 Ridge Lock")
    axes2[0].set_title("9 Real Official Public .tifxyz: Sub-Voxel Ridge Lock", fontsize=10.3, fontweight="bold")
    axes2[0].legend(fontsize=8.0)

    fg = [r["metrics"]["off_lamina_reduction_pct"] for r in real2]
    axes2[1].bar(x2, fg, width=0.50, color="#0ea5e9")
    axes2[1].axhline(0.0, color="#334155", lw=1.0)
    axes2[1].set_xticks(x2)
    axes2[1].set_xticklabels(lbl2, fontsize=8.0, rotation=24)
    axes2[1].set_ylabel("Off-Lamina Air-Gap Moiré Reduction (%)")
    axes2[1].set_title("Elimination of Off-Lamina Moiré Dropout (%)", fontsize=10.3, fontweight="bold")

    xg = np.arange(len(gt2))
    lblg = [g["segment_id"] for g in gt2]
    eb = [g["wiggle_rmse_before_um"] for g in gt2]
    ea = [g["wiggle_rmse_after_um"] for g in gt2]
    axes2[2].bar(xg - 0.18, eb, width=0.34, color="#ef4444", label="Perturbed Input RMSE (µm)")
    axes2[2].bar(xg + 0.18, ea, width=0.34, color="#16a34a", label="Snapped Output RMSE (µm)")
    for i, g in enumerate(gt2):
        axes2[2].text(
            i,
            max(eb[i], ea[i]) + 1.0,
            f"-{g['wiggle_error_reduction_pct']:.1f}% err\nSwitch AUC={g['switch_detection_auroc']:.3f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )
    axes2[2].set_xticks(xg)
    axes2[2].set_xticklabels(lblg, fontsize=8.5)
    axes2[2].set_ylim(0.0, max(eb) * 1.32)
    axes2[2].set_ylabel("Normal Surface RMSE (µm)")
    axes2[2].set_title("Ground-Truth Wiggle Recovery & Switch Detection", fontsize=10.3, fontweight="bold")
    axes2[2].legend(fontsize=8.0, loc="upper right")

    fig2.suptitle(
        "vc-cycle-sheet Mode 2 Summary: VC3D .tifxyz Sub-Voxel Label Snapping & Sheet-Switch Seam Audit",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    fig2.tight_layout()
    fig2.savefig(out_root / "fig_mode2_tifxyz_snap_and_switch_summary.png", bbox_inches="tight")
    plt.close(fig2)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted-root", type=Path, default=Path("./public_data_cache"))
    ap.add_argument("--out-root", type=Path, default=Path("./benchmark_gallery"))
    ap.add_argument("--worker", choices=["all", "mode1", "mode1_parallel", "mode2_real", "mode2_gt", "finalize"], default="all")
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--mode1-subdir", type=str, default="mode1_large_area_unwraps")
    args = ap.parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)

    if args.worker == "mode1":
        run_worker_mode1(args.extracted_root, args.out_root, args.shard_idx, args.num_shards, args.mode1_subdir)
        return 0
    if args.worker == "mode2_real":
        run_worker_mode2_real(args.extracted_root, args.out_root, args.shard_idx, args.num_shards)
        return 0
    if args.worker == "mode2_gt":
        gt_recs = run_worker_mode2_gt(args.extracted_root, args.out_root)
        (args.out_root / "mode2_gt_records.json").write_text(json.dumps(gt_recs, indent=2) + "\n", encoding="utf-8")
        return 0

    t0 = time.time()
    vis_raw = [g.strip() for g in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if g.strip()]
    if not vis_raw:
        vis_raw = [str(i) for i in range(max(1, torch.cuda.device_count()))]
    n_avail = len(vis_raw)
    print(f"[Coordinator] Available physical GPUs: {vis_raw} (count={n_avail})", flush=True)

    cmd_base = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--extracted-root", str(args.extracted_root),
        "--out-root", str(args.out_root),
        "--mode1-subdir", args.mode1_subdir,
    ]
    if args.worker == "mode1_parallel":
        procs_m1 = [
            subprocess.Popen(cmd_base + ["--worker", "mode1", "--shard-idx", str(i), "--num-shards", str(n_avail)], env={**os.environ, "CUDA_VISIBLE_DEVICES": vis_raw[i]})
            for i in range(n_avail)
        ]
        rcs_m1 = [p.wait() for p in procs_m1]
        if any(r != 0 for r in rcs_m1):
            raise RuntimeError(f"mode1_parallel worker failure: {rcs_m1}")
        print(f"=== MODE1 PARALLEL ({args.mode1_subdir}) COMPLETED ===", flush=True)
        return 0

    if args.worker == "all":
        procs: List[subprocess.Popen] = []
        if n_avail >= 4:
            tasks = [
                (vis_raw[0], ["--worker", "mode1", "--shard-idx", "0", "--num-shards", "2"]),
                (vis_raw[1], ["--worker", "mode1", "--shard-idx", "1", "--num-shards", "2"]),
                (vis_raw[2], ["--worker", "mode2_real", "--shard-idx", "0", "--num-shards", "2"]),
                (vis_raw[3], ["--worker", "mode2_real", "--shard-idx", "1", "--num-shards", "2"]),
            ]
        else:
            g0 = vis_raw[0]
            g1 = vis_raw[1] if n_avail >= 2 else vis_raw[0]
            tasks = [
                (g0, ["--worker", "mode1", "--shard-idx", "0", "--num-shards", "1"]),
                (g1, ["--worker", "mode2_real", "--shard-idx", "0", "--num-shards", "1"]),
            ]

        for g_id, t_args in tasks:
            procs.append(subprocess.Popen(cmd_base + t_args, env={**os.environ, "CUDA_VISIBLE_DEVICES": g_id}))
        rcs = [p.wait() for p in procs]
        if any(r != 0 for r in rcs):
            raise RuntimeError(f"Phase-1 worker failure: rcs={rcs}")

        p_gt = subprocess.Popen(cmd_base + ["--worker", "mode2_gt"], env={**os.environ, "CUDA_VISIBLE_DEVICES": vis_raw[-1]})
        if p_gt.wait() != 0:
            raise RuntimeError("mode2_gt worker failed")

    # Collect Mode 1 & Mode 2 results in canonical order
    specs1 = _mode1_specs(args.extracted_root, args.out_root)
    c1 = [
        json.loads((args.out_root / args.mode1_subdir / sp["seg_id"] / f"{sp['seg_id']}_metrics.json").read_text(encoding="utf-8"))
        for sp in specs1
    ]
    r2 = []
    for fn in M2_NPZ_NAMES:
        ln = fn.replace("aligned__", "").replace(".npz", "")
        r2.append(json.loads((args.out_root / "mode2_real_public_tifxyz" / ln / f"{ln}_metrics.json").read_text(encoding="utf-8")))
    g2 = json.loads((args.out_root / "mode2_gt_records.json").read_text(encoding="utf-8"))

    m1 = {"mode": "mode1_trace_from_seed_8sheets_4scrolls", "cases": c1}
    m2 = {"mode": "mode2_snap_and_audit_tifxyz", "real_public_segments": r2, "controlled_gt_recovery": g2}
    (args.out_root / "mode1_summary.json").write_text(json.dumps(m1, indent=2) + "\n", encoding="utf-8")
    (args.out_root / "mode2_summary.json").write_text(json.dumps(m2, indent=2) + "\n", encoding="utf-8")

    render_executive_summary_figures(m1, m2, args.out_root)

    full_summary = {
        "suite": "vc_cycle_sheet_public_20k_dual_mode_v1",
        "wall_clock_total_sec": round(time.time() - t0, 2),
        "mode1_aggregate": {
            "num_sheets": len(c1),
            "scrolls": sorted({c["scroll_id"] for c in c1}),
            "total_valid_area_cm2": round(sum(c["metrics"]["unwrapped_valid_area_cm2"] for c in c1), 3),
            "mean_valid_area_cm2": round(float(np.mean([c["metrics"]["unwrapped_valid_area_cm2"] for c in c1])), 3),
            "baseline_mean_ridge_lock": round(float(np.mean([c["metrics"]["intensity_baseline"]["mean_sheet_ridge_lock"] for c in c1])), 4),
            "greedy_1d_mean_ridge_lock": round(float(np.mean([c["metrics"]["greedy_1d_snap"]["mean_sheet_ridge_lock"] for c in c1])), 4),
            "variational_2d_mean_ridge_lock": round(float(np.mean([c["metrics"]["variational_2d_cycle"]["mean_sheet_ridge_lock"] for c in c1])), 4),
            "baseline_total_wrap_jumps": int(sum(c["metrics"]["intensity_baseline"]["wrap_jump_edges"] for c in c1)),
            "greedy_1d_total_wrap_jumps": int(sum(c["metrics"]["greedy_1d_snap"]["wrap_jump_edges"] for c in c1)),
            "variational_2d_total_wrap_jumps": int(sum(c["metrics"]["variational_2d_cycle"]["wrap_jump_edges"] for c in c1)),
            "variational_2d_mean_cycle_pass_rate": round(float(np.mean([c["metrics"]["variational_2d_cycle"]["cycle_pass_rate_quarter_wrap"] for c in c1])), 4),
        },
        "mode2_real_public_aggregate": {
            "num_segments": len(r2),
            "scrolls": sorted({r["scroll_id"] for r in r2}),
            "total_audited_area_cm2": round(sum(r["metrics"]["valid_area_cm2"] for r in r2), 3),
            "mean_ridge_lock_before": round(float(np.mean([r["metrics"]["mean_ridge_lock_before"] for r in r2])), 4),
            "mean_ridge_lock_after": round(float(np.mean([r["metrics"]["mean_ridge_lock_after"] for r in r2])), 4),
            "mean_off_lamina_reduction_pct": round(float(np.mean([r["metrics"]["off_lamina_reduction_pct"] for r in r2])), 2),
        },
        "mode2_gt_recovery_aggregate": {
            "num_scrolls": len(g2),
            "mean_wiggle_rmse_before_um": round(float(np.mean([g["wiggle_rmse_before_um"] for g in g2])), 2),
            "mean_wiggle_rmse_after_um": round(float(np.mean([g["wiggle_rmse_after_um"] for g in g2])), 2),
            "mean_wiggle_error_reduction_pct": round(float(np.mean([g["wiggle_error_reduction_pct"] for g in g2])), 2),
            "mean_switch_detection_auroc": round(float(np.mean([g["switch_detection_auroc"] for g in g2])), 4),
            "mean_switch_detection_f1": round(float(np.mean([g["switch_detection_f1"] for g in g2])), 4),
        },
    }
    (args.out_root / "public_20k_full_suite_summary.json").write_text(
        json.dumps(full_summary, indent=2) + "\n", encoding="utf-8"
    )
    print("=== FULL SUITE COMPLETED ===", flush=True)
    print(json.dumps(full_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
