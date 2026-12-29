#!/usr/bin/env python3
"""Zero-Preparation Public Reproduction Quickstart (`vc-cycle-sheet` v3).

Reproduces both Mode 1 (`trace-from-seed`) and Mode 2 (`snap-and-audit-tifxyz`) end-to-end
on real Herculaneum scrolls (`PHercParis4` / Scroll 1 and `PHerc0172` / Scroll 5) streamed
anonymously over HTTPS from `s3://vesuvius-challenge-open-data` + public HuggingFace
`scrollprize/surface_m7_nnunet` weights — ZERO AWS credentials or manual downloads required!

Usage:
    # Fast smoke run (~3-5 min on 1 GPU, ~4 cm^2 patch on PHerc0172 + Mode 2 wiggle snap/audit):
    python3 scripts/reproduce_public_quickstart.py --out-dir ./repro_outputs --mode smoke

    # Full 2-scroll public verification (PHerc0172 auto-umbilicus + PHercParis4 official umbilicus):
    python3 scripts/reproduce_public_quickstart.py --out-dir ./repro_outputs --mode full
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.request
from pathlib import Path

import numpy as np

from vc_cycle_sheet.cli import main as cli_main
from vc_cycle_sheet.tifxyz_io import (
    read_vc3d_tifxyz,
    validate_vc3d_tifxyz_dir,
    write_vc3d_tifxyz_from_xyz,
)

PUBLIC_UMBILICUS_URLS = {
    "PHercParis4": "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHercParis4/representations/umbilicus/20260411134726-umbilicus-20260524235033.json",
    "PHerc0139": "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc0139/representations/umbilicus/20260102150214-umbilicus-20260826112529.json",
}

PUBLIC_ZARR_URLS = {
    "PHerc0172_L1": "s3://vesuvius-challenge-open-data/PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr/1",
    "PHercParis4_L2": "s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2",
    "PHerc0139_L2": "s3://vesuvius-challenge-open-data/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/2",
    "PHerc1667_L2": "s3://vesuvius-challenge-open-data/PHerc1667/volumes/20260318140138-2.399um-0.2m-87keV-masked.zarr/2",
}


def download_public_umbilicus(scroll_id: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = PUBLIC_UMBILICUS_URLS[scroll_id]
    out_path = dest_dir / Path(url).name
    if not out_path.is_file():
        print(f"[repro] Downloading official {scroll_id} umbilicus from anonymous S3 HTTPS...")
        with urllib.request.urlopen(url, timeout=30) as resp:
            out_path.write_bytes(resp.read())
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-prep public S3 + HuggingFace reproduction script.")
    ap.add_argument("--out-dir", type=Path, default=Path("./repro_outputs"))
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--mode", type=str, default="smoke", choices=["smoke", "full"])
    args = ap.parse_args()

    out_dir = args.out_dir
    cache_root = out_dir / "s3_chunk_cache"
    meta_dir = out_dir / "public_metadata"
    out_dir.mkdir(parents=True, exist_ok=True)

    arc_mm = 16.0 if args.mode == "smoke" else 44.0
    axial_mm = 11.0 if args.mode == "smoke" else 22.0
    print(f"[quickstart] Starting live AWS S3 + HuggingFace verification (mode={args.mode}, device={args.device})...", flush=True)

    # 1. Mode 1 (`trace-from-seed`) on PHerc0172 (Scroll 5) with self-supervised Huber-IRLS umbilicus
    print(f"[quickstart] Step 1/2: Streaming {PUBLIC_ZARR_URLS['PHerc0172_L1']} + scrollprize/surface_m7_nnunet...", flush=True)
    m1_0172 = out_dir / "mode1_PHerc0172" / "PHerc0172_sheet.tifxyz"
    rc = cli_main([
        "trace-from-seed",
        "--zarr", PUBLIC_ZARR_URLS["PHerc0172_L1"],
        "--cache-dir", str(cache_root / "PHerc0172_L1"),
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
    print(f"[quickstart] Step 1/2 OK: Validated VC3D .tifxyz -> {m1_0172.name}", flush=True)

    # 2. Mode 2 (`snap-and-audit-tifxyz`) controlled off-lamina wiggle recovery on real PHerc0172 CT
    print("[quickstart] Step 2/2: Running Mode 2 snap-and-audit-tifxyz off-lamina recovery...", flush=True)
    surf_gt = read_vc3d_tifxyz(m1_0172)
    R, C = surf_gt.shape
    rr, cc = np.meshgrid(np.arange(R, dtype=np.float32), np.arange(C, dtype=np.float32), indexing="ij")
    wiggle_vx = 3.0 * np.sin(2.0 * math.pi * cc / 20.0) * np.cos(2.0 * math.pi * rr / 18.0)
    wig_dir = out_dir / "mode2_PHerc0172_wiggle" / "input_wiggly.tifxyz"
    write_vc3d_tifxyz_from_xyz(
        wig_dir,
        x=surf_gt.x + wiggle_vx,
        y=surf_gt.y,
        z=surf_gt.z,
        valid_mask=surf_gt.valid_mask,
        scale_xy=surf_gt.scale_xy,
        voxel_size_um=7.91,
    )
    snapped_dir = out_dir / "mode2_PHerc0172_wiggle" / "snapped_recovered.tifxyz"
    rc2 = cli_main([
        "snap-and-audit-tifxyz",
        "--in-tifxyz", str(wig_dir),
        "--zarr", PUBLIC_ZARR_URLS["PHerc0172_L1"],
        "--cache-dir", str(cache_root / "PHerc0172_L1"),
        "--coord-divisor", "2.0",
        "--output-voxel-size-um", "7.91",
        "--device", args.device,
        "--out-tifxyz", str(snapped_dir),
    ])
    assert rc2 == 0 and validate_vc3d_tifxyz_dir(snapped_dir)["ok"]

    # 3. Mode 3 (`batch-vc3d-dir`) zero-friction VC3D paths/ workspace refinement + switch-seam leaderboard
    print("[quickstart] Step 3/3: Verifying batch-vc3d-dir workspace refinement...", flush=True)
    batch_out = out_dir / "mode3_batch_vc3d_refined"
    rc_b = cli_main([
        "batch-vc3d-dir",
        "--in-dir", str(wig_dir.parent),
        "--zarr", PUBLIC_ZARR_URLS["PHerc0172_L1"],
        "--cache-dir", str(cache_root / "PHerc0172_L1"),
        "--out-dir", str(batch_out),
        "--coord-divisor", "2.0",
        "--output-voxel-size-um", "7.91",
        "--max-segments", "1",
        "--skip-png",
        "--device", args.device,
    ])
    assert rc_b == 0 and (batch_out / "batch_audit_leaderboard.json").is_file()

    if args.mode == "full":
        umb_paris4 = download_public_umbilicus("PHercParis4", meta_dir)
        m1_paris4 = out_dir / "mode1_PHercParis4" / "PHercParis4_sheet.tifxyz"
        rc3 = cli_main([
            "trace-from-seed",
            "--zarr", PUBLIC_ZARR_URLS["PHercParis4_L2"],
            "--cache-dir", str(cache_root / "PHercParis4_L2"),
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
                "version": "3.2.0",
                "mode": args.mode,
                "mode1_tifxyz": str(m1_0172.name),
                "mode2_ridge_lock_before": m2_metrics["metrics"]["mean_ridge_lock_before"],
                "mode2_ridge_lock_after": m2_metrics["metrics"]["mean_ridge_lock_after"],
                "batch_vc3d_segments_processed": lb_metrics["segments_processed"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[REPRO COMPLETE] Verified outputs saved -> {out_dir}")


if __name__ == "__main__":
    main()
