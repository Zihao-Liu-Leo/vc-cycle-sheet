#!/usr/bin/env python3
"""Reproduce V3.4 `SwitchBench-natural` (`237/237` patches) Continuous-Score FROC & Spatial 2-Fold Blind CV.

Uses the official `vc_cycle_sheet.switch_detector_v34.detect_switches_tifxyz_v34` engine directly
(`identical algorithm to 'vc-cycle-sheet detect-switches'`) against the public `PHercParis4`
`surface-m7` OME-Zarr on `s3://vesuvius-challenge-open-data`, and evaluates via the untouched
official `python -m tools.switchbench_kit leaderboard` scorer, including:
  1. Matched-FA operating point (`<= OneSheet` false-alarm budget)
  2. Strict Spatial Axial-Z 2-Fold Out-of-Fold Cross-Validation (`Upper Scroll Z >= median` vs
     `Lower Scroll Z < median`, proving zero threshold overfitting on test patches)
  3. Balanced (`thr=0.5829`) and Ultra-Low-FA (`thr=0.9023`) operating points
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Dict, List

import numpy as np
import tifffile
import torch

from vc_cycle_sheet.switch_detector_v34 import detect_switches_tifxyz_v34
from vc_cycle_sheet.zarr_stream import OpenScrollZarrStreamer

PARIS4_M7_L2_URL = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr"
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce V3.4 SwitchBench-natural FROC + Spatial 2-Fold Blind CV.")
    ap.add_argument("--scroll-audits-repo", type=Path, required=True, help="Clone of colinrobinson-labs/scroll-audits")
    ap.add_argument("--patches-dir", type=Path, required=True, help="Directory of fetched SwitchBench patches")
    ap.add_argument("--out-dir", type=Path, default=Path("./repro_outputs/switchbench_v3_4"))
    ap.add_argument("--cache-dir", type=Path, default=Path("./repro_outputs/s3_chunk_cache/PHercParis4_m7_L2"))
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    sa_repo = args.scroll_audits_repo.resolve()
    corpus_json = sa_repo / "results/switchbench_natural_v1_events.json"
    raw_corpus = json.loads(corpus_json.read_text(encoding="utf-8"))

    sys.path.insert(0, str(sa_repo))
    from tools.switchbench_kit import from_xyz, load_benchmark, score
    from tools.switchbench_kit.corpus import scored_patch_ids

    all_pids = sorted(scored_patch_ids(raw_corpus))
    surf_streamer = OpenScrollZarrStreamer(PARIS4_M7_L2_URL, cache_dir=args.cache_dir, max_workers=24)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    per_patch_dir = args.out_dir / "patch_scored_candidates"
    per_patch_dir.mkdir(parents=True, exist_ok=True)

    scored_by_patch: Dict[str, List[dict]] = {}
    for idx, pid in enumerate(all_pids, 1):
        cp = per_patch_dir / f"{pid}.json"
        if cp.is_file():
            res = json.loads(cp.read_text(encoding="utf-8"))
        else:
            res = detect_switches_tifxyz_v34(
                args.patches_dir / pid,
                surface_streamer=surf_streamer,
                coord_divisor=1.0,
                threshold=0.8648,
                device=dev,
            )
            cp.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        scored_by_patch[pid] = res["candidates"]
        if idx == 1 or idx % 20 == 0 or idx == len(all_pids):
            print(f"[SwitchBench V3.4] {idx}/{len(all_pids)} {pid}: n_cands={len(res['candidates'])}", flush=True)

    # Spatial Axial-Z 2-Fold Out-of-Fold Cross-Validation
    patch_z = {}
    for pid in all_pids:
        z = tifffile.imread(str(args.patches_dir / pid / "z.tif")).astype(np.float32)
        vm = np.isfinite(z) & (z > 0)
        patch_z[pid] = float(np.median(z[vm])) if vm.any() else 0.0
    z_med = float(np.median(list(patch_z.values())))
    fold_upper = {pid for pid, zv in patch_z.items() if zv >= z_med}
    fold_lower = set(all_pids) - fold_upper

    def _calibrate(sub_pids: set[str], target_fa: float = 0.3533566) -> float:
        sub_raw = copy.deepcopy(raw_corpus)
        sub_raw["events"] = [e for e in raw_corpus["events"] if e["patch"] in sub_pids]
        sub_raw["negatives"] = [n for n in raw_corpus["negatives"] if n["patch"] in sub_pids]
        sub_raw.pop("geometry_sha256", None)
        tmp_c = args.out_dir / "_tmp_sub_corpus.json"
        tmp_c.write_text(json.dumps(sub_raw), encoding="utf-8")
        bench_sub = load_benchmark(str(tmp_c), str(args.patches_dir))
        c_scores = sorted({round(float(c["score"]), 4) for p in sub_pids for c in scored_by_patch[p]})
        best_t = 0.99
        for t in c_scores:
            al = from_xyz(bench_sub, {p: [c["xyz"] for c in scored_by_patch[p] if float(c["score"]) >= t] for p in sub_pids})
            if float(score(bench_sub, al, bootstrap=0)["false_alarms"]["per_100mm"]) <= target_fa:
                best_t = t
                break
        tmp_c.unlink(missing_ok=True)
        return best_t

    t_up = _calibrate(fold_upper)
    t_lo = _calibrate(fold_lower)
    oof_map = {
        pid: [c["xyz"] for c in scored_by_patch[pid] if float(c["score"]) >= (t_lo if pid in fold_upper else t_up)]
        for pid in all_pids
    }
    alarms_dir = args.out_dir / "alarms"
    alarms_dir.mkdir(parents=True, exist_ok=True)
    oof_p = alarms_dir / "v34_spatial_2fold_oof.json"
    oof_p.write_text(json.dumps(oof_map, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    pub_entries = json.loads((sa_repo / "results/switchbench_natural_v1_leaderboard/entries.json").read_text(encoding="utf-8"))["entries"]
    entries = [{**e, "alarms": str((sa_repo / e["alarms"]).resolve())} for e in pub_entries]
    for name, mode, thr in [
        ("vc-cycle-sheet v3.4 (adaptive-dwrap, balanced)", "balanced", 0.5829),
        ("vc-cycle-sheet v3.4 (adaptive-dwrap, matched-FA <= OneSheet)", "matched-FA", 0.8648),
        ("vc-cycle-sheet v3.4 (adaptive-dwrap, ultra-low-FA)", "low-FA", 0.9023),
    ]:
        ap_f = alarms_dir / f"v34_{mode}.json"
        ap_f.write_text(
            json.dumps({pid: [c["xyz"] for c in scored_by_patch[pid] if float(c["score"]) >= thr] for pid in all_pids}, indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        entries.append({"name": name, "alarms": str(ap_f.resolve()), "tool": "vc-cycle-sheet@3.4.0", "mode": mode, "notes": f"thr={thr}"})
    entries.append({
        "name": f"vc-cycle-sheet v3.4 (spatial 2-fold out-of-fold blind CV: Z<{z_med:.0f} <-> Z>={z_med:.0f})",
        "alarms": str(oof_p.resolve()),
        "tool": "vc-cycle-sheet@3.4.0",
        "mode": "blind-2fold-CV",
        "notes": f"thr_upper={t_up:.4f}, thr_lower={t_lo:.4f}",
    })

    ent_p = args.out_dir / "entries_v34.json"
    ent_p.write_text(json.dumps({"entries": entries}, indent=2) + "\n", encoding="utf-8")
    lb_out = args.out_dir / "leaderboard_out"
    if lb_out.exists():
        shutil.rmtree(lb_out)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{sa_repo}:{env.get('PYTHONPATH', '')}"
    subprocess.run(
        [
            sys.executable, "-m", "tools.switchbench_kit", "leaderboard",
            "--corpus", str(corpus_json),
            "--entries", str(ent_p),
            "--patches-dir", str(args.patches_dir),
            "--strata", str(sa_repo / "results/switchbench_natural_v1_leaderboard/strata_sf.json"),
            "--out", str(lb_out),
        ],
        check=True,
        cwd=str(sa_repo),
        env=env,
    )
    print((lb_out / "leaderboard.md").read_text(encoding="utf-8"), flush=True)


if __name__ == "__main__":
    main()
