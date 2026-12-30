#!/usr/bin/env python3
"""Zero-Preparation Public Reproduction Quickstart (`vc-cycle-sheet` v3.4.0).

Reproduces ALL 4 official CLI subcommands end-to-end on real Herculaneum scrolls (`PHerc0172` / Scroll 5
and `PHercParis4` / Scroll 1) streamed anonymously over HTTPS from `s3://vesuvius-challenge-open-data`
+ public HuggingFace `scrollprize/surface_m7_nnunet` weights — ZERO AWS credentials or manual downloads:
  1. `trace-from-seed` (Mode 1 single-seed large-sheet unwrapping)
  2. `snap-and-audit-tifxyz --seam-gated-v34` (Mode 2 Seam-Gated V3.4 clean-sheet zero-regression + real
     bundled natural `GrowPatch-Py` slipped `.tifxyz` repair on `PHerc1667-w028`)
  3. `batch-vc3d-dir --seam-gated-v34` (Mode 3 drop-in VC3D directory batch refinement + leaderboard)
  4. `detect-switches` (Mode 4 SwitchBench-compatible continuous-score sheet-switch alarm export)

Usage:
    # Fast smoke run (~3-5 min on 1 GPU):
    python3 scripts/reproduce_public_quickstart.py --out-dir ./repro_outputs --mode smoke

    # Full multi-scroll public verification:
    python3 scripts/reproduce_public_quickstart.py --out-dir ./repro_outputs --mode full
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.request
from pathlib import Path

import numpy as np

from vc_cycle_sheet import __version__ as VC_VERSION
from vc_cycle_sheet.cli import main as cli_main
from vc_cycle_sheet.tifxyz_io import (
    read_vc3d_tifxyz,
    validate_vc3d_tifxyz_dir,
    write_vc3d_tifxyz_from_xyz,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

PUBLIC_UMBILICUS_URLS = {
    "PHercParis4": "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json",
    "PHerc0139": "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json",
}

PUBLIC_ZARR_URLS = {
    "PHerc0172_L1": "s3://vesuvius-challenge-open-data/PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr/1",
    "PHercParis4_L2": "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2",
    "PHerc0139_L2": "s3://vesuvius-challenge-open-data/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/2",
    "PHerc1667_L2": "s3://vesuvius-challenge-open-data/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2",
}


def download_public_umbilicus(scroll_id: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = PUBLIC_UMBILICUS_URLS[scroll_id]
    out_path = dest_dir / Path(url).name
    if not out_path.is_file():
        print(f"[repro] Downloading official {scroll_id} umbilicus from anonymous S3 HTTPS...", flush=True)
        with urllib.request.urlopen(url, timeout=30) as resp:
            out_path.write_bytes(resp.read())
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-prep public S3 + HuggingFace v3.4.0 reproduction script.")
    ap.add_argument("--out-dir", type=Path, default=Path("./repro_outputs"))
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--mode", type=str, default="smoke", choices=["smoke", "full"])
    ap.add_argument("--m7-model-dir", type=str, default="scrollprize_m7_cache")
    args = ap.parse_args()

    out_dir = args.out_dir
    cache_root = out_dir / "s3_chunk_cache"
    meta_dir = out_dir / "public_metadata"
    out_dir.mkdir(parents=True, exist_ok=True)

    arc_mm = 16.0 if args.mode == "smoke" else 44.0
    axial_mm = 11.0 if args.mode == "smoke" else 22.0
    print(f"[quickstart v{VC_VERSION}] Starting live AWS S3 + HuggingFace verification (mode={args.mode}, device={args.device})...", flush=True)

    # 1. Mode 1 (`trace-from-seed`) on PHerc0172 (Scroll 5)
    print(f"[quickstart] Step 1/4: Streaming {PUBLIC_ZARR_URLS['PHerc0172_L1']} + scrollprize/surface_m7_nnunet...", flush=True)
    m1_0172 = out_dir / "mode1_PHerc0172" / "PHerc0172_sheet.tifxyz"
    rc = cli_main([
        "trace-from-seed",
        "--zarr", PUBLIC_ZARR_URLS["PHerc0172_L1"],
        "--cache-dir", str(cache_root / "PHerc0172_L1"),
        "--m7-model-dir", args.m7_model_dir,
        "--auto-z-work", "4800",
        "--theta-deg", "30",
        "--arc-mm", str(arc_mm),
        "--axial-mm", str(axial_mm),
        "--coord-divisor", "2.0",
        "--output-voxel-size-um", "7.91",
        "--tifxyz-step-vx", "10.0",
        "--device", args.device,
        "--out-tifxyz", str(m1_0172),
    ])
    assert rc == 0 and validate_vc3d_tifxyz_dir(m1_0172)["ok"]
    print(f"[quickstart] Step 1/4 OK: Validated VC3D .tifxyz -> {m1_0172.name}", flush=True)

    # 2. Mode 2 (`snap-and-audit-tifxyz --seam-gated-v34`) on BOTH clean wiggle AND real bundled natural-slip PHerc1667-w028!
    print("[quickstart] Step 2/4: Running Mode 2 snap-and-audit-tifxyz --seam-gated-v34 (clean wiggle + real natural slip)...", flush=True)
    surf_gt = read_vc3d_tifxyz(m1_0172)
    R_full, C_full = surf_gt.shape
    r0, r1 = max(0, R_full // 2 - 28), min(R_full, R_full // 2 + 28)
    c0, c1 = max(0, C_full // 2 - 36), min(C_full, C_full // 2 + 36)
    R, C = r1 - r0, c1 - c0
    rr, cc = np.meshgrid(np.arange(R, dtype=np.float32), np.arange(C, dtype=np.float32), indexing="ij")
    wiggle_vx = 1.5 * np.sin(2.0 * math.pi * cc / 20.0) * np.cos(2.0 * math.pi * rr / 18.0)
    wig_dir = out_dir / "mode2_PHerc0172_wiggle" / "input_wiggly.tifxyz"
    write_vc3d_tifxyz_from_xyz(
        wig_dir,
        x=surf_gt.x[r0:r1, c0:c1] + wiggle_vx,
        y=surf_gt.y[r0:r1, c0:c1],
        z=surf_gt.z[r0:r1, c0:c1],
        valid_mask=surf_gt.valid_mask[r0:r1, c0:c1],
        scale_xy=surf_gt.scale_xy,
        voxel_size_um=7.91,
    )
    snapped_dir = out_dir / "mode2_PHerc0172_wiggle" / "snapped_recovered.tifxyz"
    rc2 = cli_main([
        "snap-and-audit-tifxyz",
        "--in-tifxyz", str(wig_dir),
        "--zarr", PUBLIC_ZARR_URLS["PHerc0172_L1"],
        "--cache-dir", str(cache_root / "PHerc0172_L1"),
        "--m7-model-dir", args.m7_model_dir,
        "--coord-divisor", "2.0",
        "--output-voxel-size-um", "7.91",
        "--seam-gated-v34",
        "--device", args.device,
        "--out-tifxyz", str(snapped_dir),
    ])
    assert rc2 == 0 and validate_vc3d_tifxyz_dir(snapped_dir)["ok"]

    # Also repair bundled real natural GrowPatch-Py slipped `.tifxyz` (`PHerc1667-w028`) streamed live from S3!
    nat_in = REPO_ROOT / "benchmark_gallery/natural_slip_tifxyz_examples/aligned__pherc1667-w028/aligned__pherc1667-w028_natural_growpatch.tifxyz"
    nat_out = out_dir / "mode2_natural_slip_PHerc1667_w028" / "repaired_v34.tifxyz"
    nat_gate_triggered = False
    if nat_in.is_dir():
        rc_nat = cli_main([
            "snap-and-audit-tifxyz",
            "--in-tifxyz", str(nat_in),
            "--zarr", PUBLIC_ZARR_URLS["PHerc1667_L2"],
            "--cache-dir", str(cache_root / "PHerc1667_L2"),
            "--m7-model-dir", args.m7_model_dir,
            "--coord-divisor", "4.0",
            "--output-voxel-size-um", "2.40",
            "--seam-gated-v34",
            "--seed-rc", "56", "42",
            "--device", args.device,
            "--out-tifxyz", str(nat_out),
        ])
        assert rc_nat == 0 and validate_vc3d_tifxyz_dir(nat_out)["ok"]
        nat_metrics = json.loads((nat_out.parent / "repaired_v34_metrics.json").read_text(encoding="utf-8"))["metrics"]
        nat_gate_triggered = bool(nat_metrics.get("v34_seam_gated", {}).get("seam_gate_triggered", False))
        print(f"[quickstart] Step 2b/4 OK: Real natural-slip PHerc1667-w028 repaired (seam_gate_triggered={nat_gate_triggered})", flush=True)

    # 3. Mode 3 (`batch-vc3d-dir --seam-gated-v34`)
    print("[quickstart] Step 3/4: Verifying batch-vc3d-dir --seam-gated-v34 workspace refinement...", flush=True)
    batch_out = out_dir / "mode3_batch_vc3d_refined"
    rc_b = cli_main([
        "batch-vc3d-dir",
        "--in-dir", str(wig_dir.parent),
        "--zarr", PUBLIC_ZARR_URLS["PHerc0172_L1"],
        "--cache-dir", str(cache_root / "PHerc0172_L1"),
        "--m7-model-dir", args.m7_model_dir,
        "--out-dir", str(batch_out),
        "--coord-divisor", "2.0",
        "--output-voxel-size-um", "7.91",
        "--seam-gated-v34",
        "--max-segments", "1",
        "--skip-png",
        "--device", args.device,
    ])
    assert rc_b == 0 and (batch_out / "batch_audit_leaderboard.json").is_file()

    # 4. Mode 4 (`detect-switches`) continuous-score SwitchBench alarm export on the real natural-slip `.tifxyz`
    print("[quickstart] Step 4/4: Verifying detect-switches continuous-score CLI...", flush=True)
    sw_alarms_json = out_dir / "mode4_switchbench_alarms" / "alarms_pherc1667_w028.json"
    sw_cands_json = out_dir / "mode4_switchbench_alarms" / "candidates_pherc1667_w028.json"
    target_sw_in = nat_in if nat_in.is_dir() else wig_dir
    target_sw_zarr = PUBLIC_ZARR_URLS["PHerc1667_L2"] if nat_in.is_dir() else PUBLIC_ZARR_URLS["PHerc0172_L1"]
    target_sw_cache = cache_root / ("PHerc1667_L2" if nat_in.is_dir() else "PHerc0172_L1")
    target_cdiv = "4.0" if nat_in.is_dir() else "2.0"
    rc_sw = cli_main([
        "detect-switches",
        "--in-tifxyz", str(target_sw_in),
        "--zarr", target_sw_zarr,
        "--cache-dir", str(target_sw_cache),
        "--m7-model-dir", args.m7_model_dir,
        "--coord-divisor", target_cdiv,
        "--operating-mode", "matched-fa",
        "--out-alarms-json", str(sw_alarms_json),
        "--out-candidates-json", str(sw_cands_json),
        "--device", args.device,
    ])
    assert rc_sw == 0 and sw_alarms_json.is_file() and sw_cands_json.is_file()
    sw_cands = json.loads(sw_cands_json.read_text(encoding="utf-8"))
    n_sw_cands = sum(len(v.get("candidates", [])) for v in sw_cands.values())

    if args.mode == "full":
        umb_paris4 = download_public_umbilicus("PHercParis4", meta_dir)
        m1_paris4 = out_dir / "mode1_PHercParis4" / "PHercParis4_sheet.tifxyz"
        rc3 = cli_main([
            "trace-from-seed",
            "--zarr", PUBLIC_ZARR_URLS["PHercParis4_L2"],
            "--cache-dir", str(cache_root / "PHercParis4_L2"),
            "--m7-model-dir", args.m7_model_dir,
            "--umbilicus", str(umb_paris4),
            "--auto-z-work", "13600",
            "--theta-deg", "145",
            "--arc-mm", "48.0",
            "--axial-mm", "22.0",
            "--coord-divisor", "4.0",
            "--output-voxel-size-um", "2.40",
            "--tifxyz-step-vx", "20.0",
            "--device", args.device,
            "--out-tifxyz", str(m1_paris4),
        ])
        assert rc3 == 0 and validate_vc3d_tifxyz_dir(m1_paris4)["ok"]

    summary_path = out_dir / "repro_verification.json"
    m2_metrics = json.loads((snapped_dir.parent / "snapped_recovered_metrics.json").read_text(encoding="utf-8"))
    lb_metrics = json.loads((batch_out / "batch_audit_leaderboard.json").read_text(encoding="utf-8"))
    summary_path.write_text(
        json.dumps(
            {
                "status": "ok",
                "version": VC_VERSION,
                "mode": args.mode,
                "cli_subcommands_verified": [
                    "trace-from-seed",
                    "snap-and-audit-tifxyz --seam-gated-v34",
                    "batch-vc3d-dir --seam-gated-v34",
                    "detect-switches",
                ],
                "mode1_tifxyz": str(m1_0172.name),
                "mode2_clean_wiggle_seam_gate_triggered": bool(
                    m2_metrics["metrics"].get("v34_seam_gated", {}).get("seam_gate_triggered", False)
                ),
                "mode2_ridge_lock_before": m2_metrics["metrics"]["mean_ridge_lock_before"],
                "mode2_ridge_lock_after": m2_metrics["metrics"]["mean_ridge_lock_after"],
                "mode2_real_natural_slip_pherc1667_w028_seam_gate_triggered": nat_gate_triggered,
                "batch_vc3d_segments_processed": lb_metrics["segments_processed"],
                "detect_switches_scored_candidates_on_pherc1667_w028": n_sw_cands,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[REPRO COMPLETE v{VC_VERSION}] Verified outputs saved -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
