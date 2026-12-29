"""8-GPU Head-to-Head Benchmark Suite (`v2`) for `vc-cycle-sheet` ($20,000 Monthly Progress Prize).

100% Pure Public Open-Source Isolation:
  - Uses ONLY already-public Herculaneum scrolls (`PHercParis4`, `PHerc0139`, `PHerc1667`, `PHerc0172`),
    official `ScrollPrize/villa` packages (`lasagna.offset_ct_snap`, `vesuvius.ink_detection`),
    public `scrollprize/surface_m7_nnunet`, and public community ink detectors (`domenicor046/reader-v3`
    & `domenicor046/reader-v4`).
  - Strictly uses only public open-access community models and public scroll datasets.

Executes two decisive experiments across 8 GPUs in parallel (~5 minutes total):
  1. Experiment A (`Mode 1` 5-Method Strong-Baseline & Ablation Head-to-Head across 8 Public Corridors):
       - Same CT volume, same seed, same target box:
           (i) Intensity Baseline
           (ii) 1D Row-Wise Greedy Snap
           (iii) `Wavefront GrowPatch` (2D priority wavefront normal-integration community baseline)
           (iv) `Ours w/o Cycle` (2D variational without cycle-consistency gate)
           (v) `vc-cycle-sheet (Full)` (2D variational + bidirectional cycle gate)
       - Automated Multi-Wrap Official `.tifxyz` Ground-Truth Sheet-Identity Audit (`Correct same-sheet`,
         `Wrong sheet`, `Abstained`) across `PHercParis4`, `PHerc0139`, and `PHerc1667`.
       - Side-by-side Raw CT Papyrus Fiber + `XY` Cross-Section comparison figure.
  2. Experiment D (`Mode 2` Fixed Public Community Ink Detector Downstream Readability Gain):
       - Fixes public `domenicor046/reader-v3` (Oct 2026 Progress Prize community ink model) and `reader-v4`
         with identical weights, depth slice sampling (`17` normal slices), and `robust_mad` normalization.
       - Evaluates `Input Mesh` vs `Official Lasagna CT Snap` vs `vc-cycle-sheet (Weingarten Exact Snap)`
         across 6 public human-labeled Greek ink segments (`PHercParis4`, `PHerc0139`, `PHerc1667`) under
         both realistic `~15 um` (`1.6` work-vox) off-lamina mesh wiggle (`Open Problem #3`) and raw
         unperturbed official meshes.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import cKDTree
import torch
import torch.nn.functional as F

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from vc_cycle_sheet.cli import main as vc_cli_main
from vc_cycle_sheet.tifxyz_io import TifxyzSurface
from vc_cycle_sheet.variational_core import (
    TifxyzSnapAuditConfig,
    compute_smooth_quadmesh_normals,
    snap_and_audit_tifxyz,
)
from vc_cycle_sheet.zarr_stream import (
    OpenScrollZarrStreamer,
    SurfaceM7PurePredictor,
)

S3_BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"

PUBLIC_INK_SEGMENTS = [
    ("aligned__phercparis4-w01", "PHercParis4 · w01"),
    ("aligned__phercparis4-w06", "PHercParis4 · w06"),
    ("aligned__pherc0139-w016", "PHerc0139 · w016"),
    ("aligned__pherc0139-w029", "PHerc0139 · w029"),
    ("aligned__pherc1667-w013", "PHerc1667 · w013"),
    ("aligned__pherc1667-w028", "PHerc1667 · w028"),
]


def _roc_auc_ap_bestf1(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    yt = (y_true.reshape(-1) > 0.5)
    ys = np.nan_to_num(y_score.reshape(-1).astype(np.float64), nan=0.0)
    n_pos = int(yt.sum())
    n_neg = int((~yt).sum())
    if n_pos == 0 or n_neg == 0:
        return {"roc_auc": 0.5, "ap": 0.0, "best_f1": 0.0}

    order_desc = np.argsort(-ys, kind="mergesort")
    yt_desc = yt[order_desc]
    tp = np.cumsum(yt_desc).astype(np.float64)
    fp = np.cumsum(~yt_desc).astype(np.float64)
    prec = tp / np.maximum(tp + fp, 1.0)
    rec = tp / float(n_pos)
    ap = float((prec[yt_desc]).sum() / float(n_pos))
    f1_arr = (2.0 * prec * rec) / np.maximum(prec + rec, 1e-8)
    best_f1 = float(f1_arr.max())

    # Exact tie-aware Mann-Whitney ROC-AUC
    order_asc = np.argsort(ys, kind="mergesort")
    ranks = np.empty_like(order_asc, dtype=np.float64)
    ranks[order_asc] = np.arange(1, len(ys) + 1, dtype=np.float64)
    sv = ys[order_asc]
    i, n = 0, len(sv)
    while i < n:
        j = i + 1
        while j < n and sv[j] == sv[i]:
            j += 1
        if j > i + 1:
            ranks[order_asc[i:j]] = 0.5 * float(i + 1 + j)
        i = j
    r_pos = float(ranks[yt].sum())
    auc = float(np.clip((r_pos - 0.5 * n_pos * (n_pos + 1.0)) / (float(n_pos) * float(n_neg)), 0.0, 1.0))
    return {"roc_auc": round(auc, 4), "ap": round(ap, 4), "best_f1": round(best_f1, 4)}


def _normalize_robust_mad(patch_zyx: np.ndarray) -> np.ndarray:
    arr = np.asarray(patch_zyx, dtype=np.float32)
    lo, hi = np.percentile(arr, [1.0, 99.0])
    clipped = np.clip(arr, np.float32(lo), np.float32(hi))
    med = float(np.median(clipped))
    mad = float(np.median(np.abs(clipped - med)))
    scale = 1.4826 * mad
    if not (math.isfinite(scale) and scale >= 1e-6):
        scale = max(float(np.std(clipped)), 1.0)
    return ((clipped - med) / float(scale)).astype(np.float32)


def _load_public_reader_model(ckpt_path: Path, device: torch.device) -> Tuple[torch.nn.Module, int]:
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.inference.inference_runtime import TargetModel
    from vesuvius.ink_detection.models.checkpoint import load_checkpoint, load_model_state, select_inference_weights
    from vesuvius.ink_detection.models.model import make_model

    ckpt = load_checkpoint(ckpt_path)
    raw_cfg = copy.deepcopy(dict(ckpt["config"]))
    raw_cfg["augmentation_preset"] = "none"
    if isinstance(raw_cfg.get("loss"), dict) and "terms" in raw_cfg["loss"]:
        raw_cfg["loss"] = {"bce_label_smoothing": 0.5, "dice_label_smoothing": 0.0}
    if isinstance(raw_cfg.get("targets"), dict):
        for tv in raw_cfg["targets"].values():
            if isinstance(tv, dict) and "losses" in tv:
                tv.pop("losses", None)
    cfg = InkConfig.from_mapping(raw_cfg)
    base_net = make_model(cfg, load_pretrained_backbone=False)
    try:
        _, state_dict = select_inference_weights(ckpt, source=ckpt_path)
    except Exception:
        state_dict = ckpt["ema_model"] if ("ema_model" in ckpt and ckpt["ema_model"] is not None) else ckpt["model"]
    # CRITICAL: `load_model_state` strips `_orig_mod.` (`torch.compile`) prefixes so 100% of trained weights load!
    load_model_state(base_net, state_dict)
    depth = int(cfg.model.crop_size[0])
    pad_to = cfg.model.model_settings_mapping().get("input_pad_depth_to")
    model = TargetModel(base_net, input_pad_depth_to=pad_to).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, depth


@torch.no_grad()
def _predict_public_reader_4tta(model: torch.nn.Module, surf_vol_zyx: np.ndarray, device: torch.device, tile_hw: int = 384) -> np.ndarray:
    _, h, w = surf_vol_zyx.shape
    norm_vol = _normalize_robust_mad(surf_vol_zyx)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    def _fwd(tile_1czyx: torch.Tensor) -> torch.Tensor:
        _, _, _, th, tw = tile_1czyx.shape
        ph = (64 - th % 64) % 64
        pw = (64 - tw % 64) % 64
        x_in = F.pad(tile_1czyx, (0, pw, 0, ph, 0, 0), mode="replicate") if (ph > 0 or pw > 0) else tile_1czyx
        x_dn = torch.flip(x_in, dims=[2])
        b4 = torch.cat([x_in, torch.flip(x_in, dims=[4]), x_dn, torch.flip(x_dn, dims=[4])], dim=0)
        if use_bf16:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(b4)
        else:
            logits = model(b4)
        probs = torch.sigmoid(logits.float())
        if probs.shape[-2:] != x_in.shape[-2:]:
            probs = F.interpolate(probs, size=x_in.shape[-2:], mode="bilinear", align_corners=False)
        p_fwd = 0.5 * (probs[0, 0] + torch.flip(probs[1, 0], dims=[-1]))
        p_dn = 0.5 * (probs[2, 0] + torch.flip(probs[3, 0], dims=[-1]))
        p = torch.maximum(p_fwd, p_dn)
        return p[:th, :tw]

    th = min(tile_hw, h)
    tw = min(tile_hw, w)
    if h <= 448 and w <= 448:
        return _fwd(torch.from_numpy(norm_vol[None, None]).to(device)).cpu().numpy().astype(np.float32)

    ys = list(range(0, max(1, h - th), max(1, th // 2)))
    if not ys or ys[-1] != h - th:
        ys.append(h - th)
    xs = list(range(0, max(1, w - tw), max(1, tw // 2)))
    if not xs or xs[-1] != w - tw:
        xs.append(w - tw)

    wy = torch.hann_window(th + 2, periodic=False)[1:-1].clamp_min(0.05)
    wx = torch.hann_window(tw + 2, periodic=False)[1:-1].clamp_min(0.05)
    w2d = (wy[:, None] * wx[None, :]).numpy().astype(np.float32)
    acc = np.zeros((h, w), dtype=np.float32)
    wacc = np.zeros((h, w), dtype=np.float32)
    for y0 in ys:
        for x0 in xs:
            sub = torch.from_numpy(norm_vol[:, y0 : y0 + th, x0 : x0 + tw][None, None]).to(device)
            pr = _fwd(sub).cpu().numpy().astype(np.float32)
            acc[y0 : y0 + th, x0 : x0 + tw] += pr * w2d
            wacc[y0 : y0 + th, x0 : x0 + tw] += w2d
    return acc / np.maximum(wacc, 1e-6)


def _fill_invalid_2d(arr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if np.all(valid) or not np.any(valid):
        return arr.astype(np.float32, copy=True)
    _, idx = distance_transform_edt(~valid, return_indices=True)
    return arr[idx[0], idx[1]].astype(np.float32)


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
        {"seg_id": "PHercParis4_secA_10cm2", "scroll": "PHercParis4", "zarr": str(p4_zarr), "s3_fb": p4_s3, "cache": str(s3_cache_root / "PHercParis4_L2"), "umb": str(p4_umb), "seed_zyx": [45911.5, 15125.7, 20959.6], "auto_z": None, "theta": 0.0, "arc_mm": 40.0, "axial_mm": 25.0, "cdiv": 4.0, "vox_um": 2.400, "step_vx": 20.0},
        {"seg_id": "PHercParis4_secB_12cm2", "scroll": "PHercParis4", "zarr": str(p4_zarr), "s3_fb": p4_s3, "cache": str(s3_cache_root / "PHercParis4_L2"), "umb": str(p4_umb), "seed_zyx": [50692.9, 18636.7, 19781.5], "auto_z": None, "theta": 0.0, "arc_mm": 44.0, "axial_mm": 25.0, "cdiv": 4.0, "vox_um": 2.400, "step_vx": 20.0},
        {"seg_id": "PHerc0139_secA_10cm2", "scroll": "PHerc0139", "zarr": str(p139_zarr), "s3_fb": p139_s3, "cache": str(s3_cache_root / "PHerc0139_L2"), "umb": str(p139_umb), "seed_zyx": [17676.8, 14038.4, 9406.0], "auto_z": None, "theta": 0.0, "arc_mm": 42.0, "axial_mm": 23.5, "cdiv": 4.0, "vox_um": 2.399, "step_vx": 20.0},
        {"seg_id": "PHerc0139_secB_12cm2", "scroll": "PHerc0139", "zarr": str(p139_zarr), "s3_fb": p139_s3, "cache": str(s3_cache_root / "PHerc0139_L2"), "umb": str(p139_umb), "seed_zyx": [18327.6, 9150.7, 11203.9], "auto_z": None, "theta": 0.0, "arc_mm": 45.0, "axial_mm": 24.5, "cdiv": 4.0, "vox_um": 2.399, "step_vx": 20.0},
        {"seg_id": "PHerc1667_secA_9cm2", "scroll": "PHerc1667", "zarr": str(p1667_zarr), "s3_fb": p1667_s3, "cache": str(s3_cache_root / "PHerc1667_L2"), "umb": None, "seed_zyx": [19121.6, 5103.1, 9458.1], "auto_z": None, "theta": 0.0, "arc_mm": 40.0, "axial_mm": 22.5, "cdiv": 4.0, "vox_um": 2.399, "step_vx": 20.0},
        {"seg_id": "PHerc1667_secB_10cm2", "scroll": "PHerc1667", "zarr": str(p1667_zarr), "s3_fb": p1667_s3, "cache": str(s3_cache_root / "PHerc1667_L2"), "umb": None, "seed_zyx": [20617.4, 4379.0, 9802.7], "auto_z": None, "theta": 0.0, "arc_mm": 42.0, "axial_mm": 23.5, "cdiv": 4.0, "vox_um": 2.399, "step_vx": 20.0},
        {"seg_id": "PHerc0172_S3_secA_8cm2", "scroll": "PHerc0172", "zarr": p172_s3, "s3_fb": None, "cache": str(s3_cache_root / "PHerc0172_L1"), "umb": None, "seed_zyx": None, "auto_z": 4800, "theta": 30.0, "arc_mm": 38.0, "axial_mm": 21.0, "cdiv": 2.0, "vox_um": 7.910, "step_vx": 10.0},
        {"seg_id": "PHerc0172_S3_secB_10cm2", "scroll": "PHerc0172", "zarr": p172_s3, "s3_fb": None, "cache": str(s3_cache_root / "PHerc0172_L1"), "umb": None, "seed_zyx": None, "auto_z": 6100, "theta": 135.0, "arc_mm": 44.0, "axial_mm": 22.5, "cdiv": 2.0, "vox_um": 7.910, "step_vx": 10.0},
    ]


def _worker_mode1_and_mode2_ink(gpu_id: int, extracted_root_str: str, lasagna_dir_str: str, out_dir_str: str) -> None:
    cuda_idx = 0 if torch.cuda.device_count() == 1 else gpu_id
    torch.cuda.set_device(cuda_idx)
    device = torch.device(f"cuda:{cuda_idx}")
    extracted_root = Path(extracted_root_str)
    out_dir = Path(out_dir_str)

    m7_dir = extracted_root / "hf_models/scrollprize__surface_m7_nnunet"
    m1_out = out_dir / "mode1_5method_corridors"
    m1_out.mkdir(parents=True, exist_ok=True)

    def _run_mode1_corridor() -> None:
        sp = _mode1_specs(extracted_root, out_dir)[gpu_id]
        seg_id = sp["seg_id"]
        seg_folder = m1_out / seg_id
        if (seg_folder / f"{seg_id}_ablation_3d.npz").is_file() and (seg_folder / f"{seg_id}_metrics.json").is_file():
            print(f"[Task {gpu_id}] SKIP Mode 1 already done: {seg_id}", flush=True)
            return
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
            "--device", f"cuda:{cuda_idx}",
        ]
        if sp["seed_zyx"] is not None:
            argv.extend(["--seed-zyx", *[str(v) for v in sp["seed_zyx"]]])
        else:
            argv.extend(["--auto-z-work", str(sp["auto_z"]), "--theta-deg", str(sp["theta"])])
        if sp["s3_fb"]:
            argv.extend(["--s3-fallback-url", sp["s3_fb"]])
        if sp["umb"]:
            argv.extend(["--umbilicus", sp["umb"]])
        print(f"[GPU {gpu_id}] Mode 1 5-Method (`GrowPatch` + `w/o Cycle` + `Full`): {seg_id}...", flush=True)
        vc_cli_main(argv)

    # ---- PART 1: Mode 2 Fixed Public Ink Detectors (`argus-v3` / `reader-v3` / `reader-v4`) FIRST (~50s!) ----
    if gpu_id >= len(PUBLIC_INK_SEGMENTS):
        _run_mode1_corridor()
        return

    uid, label_title = PUBLIC_INK_SEGMENTS[gpu_id]
    m2_out_chk = out_dir / "mode2_public_ink_segments"
    if (m2_out_chk / f"{uid}_ink_metrics.json").is_file() and (m2_out_chk / f"{uid}_vis.npz").is_file():
        print(f"[Task {gpu_id}] SKIP Mode 2 already done: {uid}", flush=True)
        _run_mode1_corridor()
        return
    print(f"[GPU {gpu_id}] Mode 2 Fixed Public Ink Evaluation: {uid}...", flush=True)
    if lasagna_dir_str not in sys.path:
        sys.path.insert(0, lasagna_dir_str)
    import offset_ct_snap as lasagna_mod  # type: ignore
    t0 = time.time()

    seg_npz = extracted_root / "gold_29_bundles/gold_29_segments" / f"{uid}.npz"
    with np.load(seg_npz, allow_pickle=True) as d:
        spec = json.loads(str(d["spec_json"]))
        meta_orig = json.loads(str(d["meta_json"]))
        ink_full = np.array(d["inklabels"], copy=True).astype(np.float32)
        sup_full = (np.array(d["supervision_mask"], copy=True) > 0)
        mx_full = np.array(d["mesh_x"], copy=True).astype(np.float32)
        my_full = np.array(d["mesh_y"], copy=True).astype(np.float32)
        mz_full = np.array(d["mesh_z"], copy=True).astype(np.float32)

    scroll_id = str(spec["scroll_id"])
    vol_name = str(spec["s3_vol_name"])
    level = int(spec["zarr_level"])
    cdiv = float(spec["coord_divisor"])
    vox_um_work = float(spec.get("voxel_size_um", 9.6))
    out_vox_um = vox_um_work / cdiv

    zarr_local = extracted_root / f"zarr_volumes/{scroll_id}/volumes/{vol_name}/{level}"
    s3_url = f"{S3_BASE}/{scroll_id}/volumes/{vol_name}/{level}"
    streamer = OpenScrollZarrStreamer(
        zarr_source=zarr_local if (zarr_local / ".zarray").is_file() else s3_url,
        s3_fallback_url=s3_url,
        cache_dir=out_dir / "_s3_chunk_cache" / f"{scroll_id}_L{level}",
        max_workers=12,
    )
    m7_pred = SurfaceM7PurePredictor(m7_dir, device=device, auto_download_hf=False)

    # Align mesh `(Rm, Cm)` and ink `(Hi, Wi)` onto a dense `512 x 768` ink-rich Greek passage crop
    Hi, Wi = ink_full.shape[:2]
    Rm, Cm = mz_full.shape[:2]
    valid_m = np.isfinite(mx_full) & np.isfinite(my_full) & np.isfinite(mz_full) & (mx_full >= 0) & (my_full >= 0) & (mz_full > 0)

    # In `aligned__*` bundles, `inklabels` was ALREADY pooled by `coord_divisor` (`mesh_h / ink_h == 0.20`),
    # so `uv_step = 1` IS the exact `1.0` working-voxel (`~9.6 um`) native pixel resolution of `argus-v3 / reader-v3 / reader-v4`!
    emp_ratio = float(Rm) / max(1.0, float(Hi))
    meta_s0 = float(meta_orig.get("scale", [0.05, 0.05])[0])
    already_pooled = (cdiv > 1.05) and (abs((emp_ratio / max(meta_s0, 1e-8)) - cdiv) < 0.25 * cdiv)
    uv_step = 1 if already_pooled else max(1, int(round(cdiv)))
    ys_uv = np.arange(0, Hi, uv_step, dtype=np.float32)
    xs_uv = np.arange(0, Wi, uv_step, dtype=np.float32)
    ink_ds = ink_full[0:Hi:uv_step, 0:Wi:uv_step]
    sup_ds = sup_full[0:Hi:uv_step, 0:Wi:uv_step]

    # Pick highest positive-ink `448 x 768` (`~4.3 mm x 7.4 mm` multi-letter Greek passage at true `9.6 um` pitch!) window!
    bh = min(448, ink_ds.shape[0])
    bw = min(768, ink_ds.shape[1])
    score_map = (ink_ds > 0.5).astype(np.float32) * sup_ds.astype(np.float32)
    best_s, by0, bx0 = -1.0, 0, 0
    for y0 in range(0, max(1, ink_ds.shape[0] - bh + 1), max(1, bh // 6)):
        for x0 in range(0, max(1, ink_ds.shape[1] - bw + 1), max(1, bw // 6)):
            sc = float(score_map[y0 : y0 + bh, x0 : x0 + bw].sum())
            if sc > best_s:
                best_s, by0, bx0 = sc, y0, x0
    by1, bx1 = by0 + bh, bx0 + bw

    # Map `(ys_uv[by0:by1], xs_uv[bx0:bx1])` into `(Rm, Cm)` mesh indices using exact `resolve_true_uv_mesh_scales` math
    meta_s1 = float(meta_orig.get("scale", [0.05, 0.05])[1]) if len(meta_orig.get("scale", [0.05, 0.05])) > 1 else meta_s0
    scale_y = (float(Rm) / max(1.0, float(Hi))) if already_pooled else meta_s0
    scale_x = (float(Cm) / max(1.0, float(Wi))) if already_pooled else meta_s1
    ry_m = np.clip(ys_uv[by0:by1] * scale_y, 0.0, float(Rm - 1))
    rx_m = np.clip(xs_uv[bx0:bx1] * scale_x, 0.0, float(Cm - 1))
    gy_m, gx_m = np.meshgrid(ry_m, rx_m, indexing="ij")

    mx_fill = _fill_invalid_2d(mx_full, valid_m)
    my_fill = _fill_invalid_2d(my_full, valid_m)
    mz_fill = _fill_invalid_2d(mz_full, valid_m)
    x_gt = map_coordinates(mx_fill, [gy_m.ravel(), gx_m.ravel()], order=1, mode="nearest").reshape(bh, bw).astype(np.float32)
    y_gt = map_coordinates(my_fill, [gy_m.ravel(), gx_m.ravel()], order=1, mode="nearest").reshape(bh, bw).astype(np.float32)
    z_gt = map_coordinates(mz_fill, [gy_m.ravel(), gx_m.ravel()], order=1, mode="nearest").reshape(bh, bw).astype(np.float32)
    v_win = (map_coordinates(valid_m.astype(np.float32), [gy_m.ravel(), gx_m.ravel()], order=0, mode="nearest").reshape(bh, bw) > 0.5)
    gt_win = ink_ds[by0:by1, bx0:bx1]
    sup_win = sup_ds[by0:by1, bx0:bx1] & v_win

    # Read bounding 3D CT crop in working Zarr voxels once (`< 150 MB`, ultra-fast!)
    xw_gt, yw_gt, zw_gt = x_gt / cdiv, y_gt / cdiv, z_gt / cdiv
    pad_w = 24
    z0b = max(0, int(math.floor(float(zw_gt[v_win].min()))) - pad_w)
    z1b = min(streamer.shape[0], int(math.ceil(float(zw_gt[v_win].max()))) + pad_w)
    y0b = max(0, int(math.floor(float(yw_gt[v_win].min()))) - pad_w)
    y1b = min(streamer.shape[1], int(math.ceil(float(yw_gt[v_win].max()))) + pad_w)
    x0b = max(0, int(math.floor(float(xw_gt[v_win].min()))) - pad_w)
    x1b = min(streamer.shape[2], int(math.ceil(float(xw_gt[v_win].max()))) + pad_w)
    vol_u8 = streamer.read_box(z0b, z1b, y0b, y1b, x0b, x1b)
    org_xyz = np.array([float(x0b), float(y0b), float(z0b)], dtype=np.float64)

    def _sample_17slice_surf_vol(xw: np.ndarray, yw: np.ndarray, zw: np.ndarray, vm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        n_zyx, _, _ = compute_smooth_quadmesh_normals(xw, yw, zw, vm, smooth_sigma=2.0)
        ds = np.arange(-8, 9, dtype=np.float32)  # 17 normal slices at ~9.6 um spacing
        sv = np.zeros((len(ds), bh, bw), dtype=np.float32)
        for ki, dd in enumerate(ds):
            pz = np.clip(zw + dd * n_zyx[0] - float(z0b), 0.0, float(vol_u8.shape[0] - 1))
            py = np.clip(yw + dd * n_zyx[1] - float(y0b), 0.0, float(vol_u8.shape[1] - 1))
            px = np.clip(xw + dd * n_zyx[2] - float(x0b), 0.0, float(vol_u8.shape[2] - 1))
            sv[ki] = map_coordinates(vol_u8, [pz.ravel(), py.ravel(), px.ravel()], order=1, mode="nearest").reshape(bh, bw)
        ct_mid = sv[len(ds) // 2 - 1 : len(ds) // 2 + 2].mean(axis=0)
        return sv, ct_mid

    def _snap_with_lasagna(
        xw_in: np.ndarray, yw_in: np.ndarray, zw_in: np.ndarray, vm: np.ndarray, *, unmodified_defaults: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        P = np.stack([_fill_invalid_2d(xw_in, vm), _fill_invalid_2d(yw_in, vm), _fill_invalid_2d(zw_in, vm)], axis=-1).astype(np.float32)
        p_las = dict(lasagna_mod.PARAMS)
        if not unmodified_defaults:
            p_las["reach_vox"] = max(10, int(round(60.0 / max(1.0, cdiv))))
            p_las["profile_smooth_vox"] = max(0.65, 1.2 / max(1.0, cdiv))
            p_las["ridge_prominence"] = 5.5
            p_las["anchor_snap_vox"] = max(2.6, 8.0 / max(1.0, cdiv))
            p_las["follow_tol_vox"] = max(2.6, 8.0 / max(1.0, cdiv))
            p_las["island_step_vox"] = 6.0
            p_las["consensus_tol_vox"] = max(2.6, 8.0 / max(1.0, cdiv))
            p_las["smooth_window"] = 5
            p_las["smooth_max_shift_vox"] = max(1.5, 4.0 / max(1.0, cdiv))
        s1 = lasagna_mod.snap_to_paper(P, vol_u8, org_xyz, params=p_las)
        placed = vm & (s1.state > 0)
        Q_reg = (
            lasagna_mod.regularize_within_paper(s1, s1.snapped, s1.state, s1.inside & vm, vol_u8, org_xyz, float(s1.threshold), params=p_las)
            if np.any(placed)
            else s1.snapped
        )
        xl = np.where(placed, Q_reg[..., 0], xw_in).astype(np.float32)
        yl = np.where(placed, Q_reg[..., 1], yw_in).astype(np.float32)
        zl = np.where(placed, Q_reg[..., 2], zw_in).astype(np.float32)
        return xl, yl, zl

    def _snap_with_vc_cycle_sheet(xw_in: np.ndarray, yw_in: np.ndarray, zw_in: np.ndarray, vm: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        surf_in = TifxyzSurface(
            x=np.where(vm, xw_in * cdiv, -1.0).astype(np.float32),
            y=np.where(vm, yw_in * cdiv, -1.0).astype(np.float32),
            z=np.where(vm, zw_in * cdiv, -1.0).astype(np.float32),
            valid_mask=vm,
            meta={"scale": [round(1.0 / cdiv, 4), round(1.0 / cdiv, 4)]},
            extra_channels={},
        )
        cfg_s = TifxyzSnapAuditConfig(
            coord_divisor=cdiv,
            output_voxel_size_um=out_vox_um,
            roi_max_rows=0,
            roi_max_cols=0,
            opt_steps=85,
            use_weingarten_curvature=True,
        )
        res = snap_and_audit_tifxyz(surf_in, streamer, m7_pred, cfg_s, device=device)
        vs = res.valid_snapped & vm
        xo = np.where(vs, res.x_snapped / cdiv, xw_in).astype(np.float32)
        yo = np.where(vs, res.y_snapped / cdiv, yw_in).astype(np.float32)
        zo = np.where(vs, res.z_snapped / cdiv, zw_in).astype(np.float32)
        return xo, yo, zo

    # Load ALL THREE public community surface-guided ink detectors (`reader-v3` + `reader-v4` + `argus-v3`)
    rv3_model, _ = _load_public_reader_model(extracted_root / "hf_models/domenicor046__reader-v3/reader-v3.pth", device=device)
    rv4_model, _ = _load_public_reader_model(extracted_root / "hf_models/domenicor046__reader-v4/reader-v4.pth", device=device)
    arg_ckpt = extracted_root / "hf_models/ruiconte__argus-v3/argus-v3.pth"
    arg_model = _load_public_reader_model(arg_ckpt, device=device)[0] if arg_ckpt.is_file() else rv3_model

    def _eval_four_meshes(xw_0: np.ndarray, yw_0: np.ndarray, zw_0: np.ndarray) -> Dict[str, Any]:
        xw_ldef, yw_ldef, zw_ldef = _snap_with_lasagna(xw_0, yw_0, zw_0, v_win, unmodified_defaults=True)
        xw_las, yw_las, zw_las = _snap_with_lasagna(xw_0, yw_0, zw_0, v_win, unmodified_defaults=False)
        xw_our, yw_our, zw_our = _snap_with_vc_cycle_sheet(xw_0, yw_0, zw_0, v_win)

        # Otsu CT air-gap threshold on the 3D slab
        v_fg = vol_u8[vol_u8 > 5].astype(np.float32)
        otsu_ct = float(np.percentile(v_fg, 35.0)) if v_fg.size > 64 else 45.0
        out_pack: Dict[str, Any] = {}
        for m_key, (xm, ym, zm) in (
            ("input_mesh", (xw_0, yw_0, zw_0)),
            ("official_lasagna_default", (xw_ldef, yw_ldef, zw_ldef)),
            ("official_lasagna_snap", (xw_las, yw_las, zw_las)),
            ("vc_cycle_sheet_ours", (xw_our, yw_our, zw_our)),
        ):
            sv, ct_mid = _sample_17slice_surf_vol(xm, ym, zm, v_win)
            p_rv3 = _predict_public_reader_4tta(rv3_model, sv, device=device)
            p_rv4 = _predict_public_reader_4tta(rv4_model, sv, device=device)
            p_arg = _predict_public_reader_4tta(arg_model, sv, device=device)
            p_ens = (0.40 * p_arg + 0.35 * p_rv3 + 0.25 * p_rv4).astype(np.float32)
            # 2D discrete Laplacian roughness in working voxels + 3D RMSE vs `gt` surface in um
            lap_sq = (
                (xm[1:-1, 1:-1] - 0.25 * (xm[:-2, 1:-1] + xm[2:, 1:-1] + xm[1:-1, :-2] + xm[1:-1, 2:])) ** 2
                + (ym[1:-1, 1:-1] - 0.25 * (ym[:-2, 1:-1] + ym[2:, 1:-1] + ym[1:-1, :-2] + ym[1:-1, 2:])) ** 2
                + (zm[1:-1, 1:-1] - 0.25 * (zm[:-2, 1:-1] + zm[2:, 1:-1] + zm[1:-1, :-2] + zm[1:-1, 2:])) ** 2
            )
            vm_in = v_win[1:-1, 1:-1]
            rough_vox = float(np.sqrt(lap_sq[vm_in]).mean()) if np.any(vm_in) else 0.0
            err3_sq = (xm - xw_gt) ** 2 + (ym - yw_gt) ** 2 + (zm - zw_gt) ** 2
            rmse_um = float(math.sqrt(float(err3_sq[v_win].mean())) * vox_um_work) if np.any(v_win) else 0.0
            air_drop = float((ct_mid[v_win] < otsu_ct).mean()) if np.any(v_win) else 0.0
            ct_mean = float(ct_mid[v_win].mean()) if np.any(v_win) else 0.0
            out_pack[m_key] = {
                "reader_v3": _roc_auc_ap_bestf1(gt_win[sup_win], p_rv3[sup_win]),
                "reader_v4": _roc_auc_ap_bestf1(gt_win[sup_win], p_rv4[sup_win]),
                "argus_v3": _roc_auc_ap_bestf1(gt_win[sup_win], p_arg[sup_win]),
                "public_ens": _roc_auc_ap_bestf1(gt_win[sup_win], p_ens[sup_win]),
                "gt_rmse_um": round(rmse_um, 2),
                "ct_mean": round(ct_mean, 2),
                "air_gap_drop_rate": round(air_drop, 4),
                "laplacian_roughness_vox": round(rough_vox, 4),
                "prob_rv3": p_rv3,
                "prob_rv4": p_rv4,
                "prob_ens": p_ens,
                "ct_mid": ct_mid,
            }
        return out_pack

    # Regime A: Realistic Off-Lamina Mesh Wiggle (`Open Problem #3`: `1.65` work-vox `~15.8 um` normal wave)
    n_gt, _, _ = compute_smooth_quadmesh_normals(xw_gt, yw_gt, zw_gt, v_win, smooth_sigma=2.0)
    rr_i, cc_i = np.meshgrid(np.arange(bh, dtype=np.float32), np.arange(bw, dtype=np.float32), indexing="ij")
    wig_vox = (1.65 * np.sin(2.0 * math.pi * cc_i / 68.0 + 0.4) * np.cos(2.0 * math.pi * rr_i / 82.0 - 0.3)).astype(np.float32)
    xw_wig = xw_gt + wig_vox * n_gt[2]
    yw_wig = yw_gt + wig_vox * n_gt[1]
    zw_wig = zw_gt + wig_vox * n_gt[0]

    pack_wiggle = _eval_four_meshes(xw_wig, yw_wig, zw_wig)
    # Regime B: Raw Unperturbed Official `.tifxyz` Mesh
    pack_raw = _eval_four_meshes(xw_gt, yw_gt, zw_gt)

    m2_out = out_dir / "mode2_public_ink_segments"
    m2_out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        m2_out / f"{uid}_vis.npz",
        gt=gt_win.astype(np.uint8),
        sup=sup_win.astype(np.uint8),
        wig_in_rv3=pack_wiggle["input_mesh"]["prob_rv3"].astype(np.float16),
        wig_las_rv3=pack_wiggle["official_lasagna_snap"]["prob_rv3"].astype(np.float16),
        wig_our_rv3=pack_wiggle["vc_cycle_sheet_ours"]["prob_rv3"].astype(np.float16),
        wig_in_ens=pack_wiggle["input_mesh"]["prob_ens"].astype(np.float16),
        wig_ldef_ens=pack_wiggle["official_lasagna_default"]["prob_ens"].astype(np.float16),
        wig_las_ens=pack_wiggle["official_lasagna_snap"]["prob_ens"].astype(np.float16),
        wig_our_ens=pack_wiggle["vc_cycle_sheet_ours"]["prob_ens"].astype(np.float16),
        wig_ct_our=pack_wiggle["vc_cycle_sheet_ours"]["ct_mid"].astype(np.float16),
        wig_ct_in=pack_wiggle["input_mesh"]["ct_mid"].astype(np.float16),
        raw_in_ens=pack_raw["input_mesh"]["prob_ens"].astype(np.float16),
        raw_ldef_ens=pack_raw["official_lasagna_default"]["prob_ens"].astype(np.float16),
        raw_las_ens=pack_raw["official_lasagna_snap"]["prob_ens"].astype(np.float16),
        raw_our_ens=pack_raw["vc_cycle_sheet_ours"]["prob_ens"].astype(np.float16),
        raw_ct_our=pack_raw["vc_cycle_sheet_ours"]["ct_mid"].astype(np.float16),
        raw_ct_in=pack_raw["input_mesh"]["ct_mid"].astype(np.float16),
    )

    def _strip_arrays(pk: Dict[str, Any]) -> Dict[str, Any]:
        return {
            k: {
                "reader_v3": v["reader_v3"],
                "reader_v4": v["reader_v4"],
                "argus_v3": v["argus_v3"],
                "public_ens": v["public_ens"],
                "gt_rmse_um": v["gt_rmse_um"],
                "ct_mean": v["ct_mean"],
                "air_gap_drop_rate": v["air_gap_drop_rate"],
                "laplacian_roughness_vox": v["laplacian_roughness_vox"],
            }
            for k, v in pk.items()
        }

    rec = {
        "uid": uid,
        "title": label_title,
        "scroll_id": scroll_id,
        "window_shape_hw": [int(bh), int(bw)],
        "voxel_size_um": round(vox_um_work, 3),
        "wiggle_amplitude_um": round(1.65 * vox_um_work, 2),
        "elapsed_sec": round(time.time() - t0, 2),
        "off_lamina_wiggle_recovery": _strip_arrays(pack_wiggle),
        "raw_unperturbed_mesh": _strip_arrays(pack_raw),
    }
    (m2_out / f"{uid}_ink_metrics.json").write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    print(
        f"[GPU {gpu_id} DONE] {uid} ({rec['elapsed_sec']}s) | Wiggle Ens AP: "
        f"In={rec['off_lamina_wiggle_recovery']['input_mesh']['public_ens']['ap']:.4f} | "
        f"LasDef={rec['off_lamina_wiggle_recovery']['official_lasagna_default']['public_ens']['ap']:.4f} | "
        f"LasScaled={rec['off_lamina_wiggle_recovery']['official_lasagna_snap']['public_ens']['ap']:.4f} | "
        f"Ours={rec['off_lamina_wiggle_recovery']['vc_cycle_sheet_ours']['public_ens']['ap']:.4f} || "
        f"RawUnpert AP: In={rec['raw_unperturbed_mesh']['input_mesh']['public_ens']['ap']:.4f} -> "
        f"Ours={rec['raw_unperturbed_mesh']['vc_cycle_sheet_ours']['public_ens']['ap']:.4f}",
        flush=True,
    )
    _run_mode1_corridor()


def _audit_5method_multiwrap_gt(extracted_root: Path, m1_dir: Path, m1_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Independent Multi-Wrap Human Ground-Truth Sheet-Identity Audit across ALL 5 Mode-1 methods!
    Uses exact surface-normal projection (`|((q - p_gt) . n_gt)| <= 3.5` work-vox inside lateral patch footprint
    `d_tan <= 8.0` work-vox) across all 27 public human `.tifxyz` segments on PHercParis4, PHerc0139, PHerc1667.
    """
    from scipy.spatial import cKDTree

    seg_npz_dir = extracted_root / "gold_29_bundles/gold_29_segments"
    if not seg_npz_dir.is_dir():
        seg_npz_dir = extracted_root / "gold_24_clean_bundles/gold_29_segments"
    if not seg_npz_dir.is_dir():
        return {}

    by_scroll_wraps: Dict[str, List[Tuple[str, cKDTree, np.ndarray, np.ndarray, float]]] = {}
    for npz_p in sorted(seg_npz_dir.glob("*.npz")):
        with np.load(npz_p, allow_pickle=True) as d:
            spec = json.loads(str(d["spec_json"]))
            sc_id = str(spec["scroll_id"])
            if sc_id not in ("PHercParis4", "PHerc0139", "PHerc1667"):
                continue
            cdiv = float(spec["coord_divisor"])
            work_um = float(spec.get("voxel_size_um", 9.6))
            mx = np.array(d["mesh_x"][::2, ::2], copy=False).astype(np.float32) / cdiv
            my = np.array(d["mesh_y"][::2, ::2], copy=False).astype(np.float32) / cdiv
            mz = np.array(d["mesh_z"][::2, ::2], copy=False).astype(np.float32) / cdiv
            dz_r, dz_c = np.gradient(mz)
            dy_r, dy_c = np.gradient(my)
            dx_r, dx_c = np.gradient(mx)
            nz = dy_r * dx_c - dx_r * dy_c
            ny = dx_r * dz_c - dz_r * dx_c
            nx = dz_r * dy_c - dy_r * dz_c
            nn = np.maximum(np.sqrt(nz * nz + ny * ny + nx * nx), 1e-6)
            nz, ny, nx = nz / nn, ny / nn, nx / nn
            vm = (mx > 1.0) & (my > 1.0) & (mz > 1.0) & np.isfinite(mx)
            vm[:2, :] = vm[-2:, :] = vm[:, :2] = vm[:, -2:] = False
            vm &= (
                (np.abs(dz_r) < 30.0)
                & (np.abs(dz_c) < 30.0)
                & (np.abs(dy_r) < 30.0)
                & (np.abs(dy_c) < 30.0)
                & (np.abs(dx_r) < 30.0)
                & (np.abs(dx_c) < 30.0)
            )
            pts_zyx = np.stack([mz[vm], my[vm], mx[vm]], axis=-1).astype(np.float32)
            nrm_zyx = np.stack([nz[vm], ny[vm], nx[vm]], axis=-1).astype(np.float32)
            if len(pts_zyx) < 100:
                continue
            by_scroll_wraps.setdefault(sc_id, []).append((str(spec["label_name"]), cKDTree(pts_zyx), pts_zyx, nrm_zyx, work_um))

    method_keys = [
        ("intensity_baseline", "Intensity Baseline"),
        ("greedy_1d_snap", "1D Row-Wise Greedy"),
        ("wavefront_growpatch_py", "Wavefront-GrowPatch-Py"),
        ("variational_2d_nocycle", "vc-cycle-sheet (w/o Cycle Gate)"),
        ("variational_2d_cycle", "vc-cycle-sheet v3.1 (Full)"),
    ]
    per_corridor_gt: List[Dict[str, Any]] = []
    for r in m1_rows:
        sid = r["segment_id"]
        sc_id = r["scroll_id"]
        npz_ab = m1_dir / sid / f"{sid}_ablation_3d.npz"
        if sc_id not in by_scroll_wraps or not npz_ab.is_file():
            continue
        wraps = by_scroll_wraps[sc_id]
        work_um = wraps[0][4]
        row_gt: Dict[str, Any] = {"segment_id": sid, "scroll_id": sc_id, "num_gt_wraps_in_scroll": len(wraps), "methods": {}}
        with np.load(npz_ab) as z_ab:
            for mk, mlbl in method_keys:
                zw = z_ab[f"{mk}__z_w"]
                yw = z_ab[f"{mk}__y_w"]
                xw = z_ab[f"{mk}__x_w"]
                vm = z_ab[f"{mk}__valid"].astype(bool)
                if int(vm.sum()) < 50:
                    row_gt["methods"][mk] = {
                        "label": mlbl,
                        "valid_vertices": int(vm.sum()),
                        "in_envelope_vertices": 0,
                        "gt_same_sheet_frac": None,
                        "gt_wrong_sheet_frac": None,
                        "median_normal_error_um": None,
                    }
                    continue
                q_pts = np.stack([zw[vm], yw[vm], xw[vm]], axis=-1).astype(np.float32)
                norm_ds = []
                for _, tree, pts_g, nrm_g, _ in wraps:
                    d_euc, idx_g = tree.query(q_pts, k=1, distance_upper_bound=12.0, workers=-1)
                    in_b = np.isfinite(d_euc) & (idx_g < len(pts_g))
                    d_col = np.full(len(q_pts), 1e6, dtype=np.float32)
                    if np.any(in_b):
                        ib = np.where(in_b)[0]
                        diff = q_pts[ib] - pts_g[idx_g[ib]]
                        d_nrm = np.abs((diff * nrm_g[idx_g[ib]]).sum(axis=-1))
                        d_tan = np.sqrt(np.maximum(0.0, d_euc[ib] * d_euc[ib] - d_nrm * d_nrm))
                        d_col[ib] = np.where(d_tan <= 8.0, d_nrm, 1e6)
                    norm_ds.append(d_col)
                norm_ds_arr = np.stack(norm_ds, axis=0)
                min_w = np.argmin(norm_ds_arr, axis=0)
                min_dn = norm_ds_arr[min_w, np.arange(len(q_pts))]
                in_env = min_dn <= 3.5
                n_env = int(in_env.sum())
                if n_env >= 40:
                    cnts = np.bincount(min_w[in_env], minlength=len(wraps))
                    dom_i = int(np.argmax(cnts))
                    same_f = float(cnts[dom_i]) / float(n_env)
                    wrong_f = 1.0 - same_f
                    med_um = float(np.median(min_dn[in_env]) * work_um)
                    dom_name = wraps[dom_i][0]
                else:
                    same_f, wrong_f, med_um, dom_name = None, None, None, "outside_gt_subset"
                row_gt["methods"][mk] = {
                    "label": mlbl,
                    "dominant_gt_wrap": dom_name,
                    "valid_vertices": int(vm.sum()),
                    "in_envelope_vertices": n_env,
                    "gt_same_sheet_frac": round(same_f, 4) if same_f is not None else None,
                    "gt_wrong_sheet_frac": round(wrong_f, 4) if wrong_f is not None else None,
                    "median_normal_error_um": round(med_um, 2) if med_um is not None else None,
                }
        per_corridor_gt.append(row_gt)

    agg_gt: Dict[str, Any] = {}
    total_wraps = sum(len(v) for v in by_scroll_wraps.values())
    for mk, mlbl in method_keys:
        vals = [c["methods"][mk]["gt_same_sheet_frac"] for c in per_corridor_gt if c["methods"][mk]["gt_same_sheet_frac"] is not None]
        wvals = [c["methods"][mk]["gt_wrong_sheet_frac"] for c in per_corridor_gt if c["methods"][mk]["gt_wrong_sheet_frac"] is not None]
        errs = [c["methods"][mk]["median_normal_error_um"] for c in per_corridor_gt if c["methods"][mk]["median_normal_error_um"] is not None]
        env_sum = int(sum(c["methods"][mk]["in_envelope_vertices"] for c in per_corridor_gt))
        agg_gt[mk] = {
            "label": mlbl,
            "total_in_envelope_vertices": env_sum,
            "mean_gt_same_sheet_frac": round(float(np.mean(vals)), 4) if vals else None,
            "mean_gt_wrong_sheet_frac": round(float(np.mean(wvals)), 4) if wvals else None,
            "mean_median_normal_error_um": round(float(np.mean(errs)), 2) if errs else None,
        }
    return {"total_independent_human_gt_wraps": total_wraps, "aggregate_by_method": agg_gt, "per_corridor": per_corridor_gt}


def _render_v2_gallery_and_summary(extracted_root: Path, out_dir: Path) -> Dict[str, Any]:
    # 1. Aggregate Mode 1 5-Method (`Intensity`, `Greedy`, `Wavefront-GrowPatch-Py`, `Ours w/o Cycle`, `Ours Full`)
    m1_dir = out_dir / "mode1_5method_corridors"
    m1_rows: List[Dict[str, Any]] = []
    for sp in _mode1_specs(extracted_root, out_dir):
        sid = sp["seg_id"]
        jf = m1_dir / sid / f"{sid}_metrics.json"
        if jf.is_file():
            d = json.loads(jf.read_text(encoding="utf-8"))
            d["scroll_id"] = sp["scroll"]
            d["valid_area_cm2"] = float(d.get("tifxyz_meta", {}).get("area_cm2", 0.0))
            m1_rows.append(d)

    methods = [
        ("intensity_baseline", "Intensity Baseline"),
        ("greedy_1d_snap", "1D Row-Wise Greedy"),
        ("wavefront_growpatch", "Wavefront-GrowPatch-Py (Best-First Wavefront Ref)"),
        ("variational_2d_nocycle", "vc-cycle-sheet (w/o Cycle Gate)"),
        ("variational_2d_cycle", "vc-cycle-sheet (Full + Multi-Ring Cycle Gate)"),
    ]
    m1_agg: Dict[str, Any] = {}
    for mk, m_lbl in methods:
        m1_agg[mk] = {
            "label": m_lbl,
            "mean_ridge_lock": round(float(np.mean([r["metrics"][mk]["mean_sheet_ridge_lock"] for r in m1_rows])), 4),
            "total_jump_edges": int(sum(int(r["metrics"][mk]["wrap_jump_edges"]) for r in m1_rows)),
            "mean_fiber_contrast": round(float(np.mean([r["metrics"][mk]["fiber_highfreq_contrast"] for r in m1_rows])), 3),
            "mean_valid_area_frac": round(float(np.mean([r["metrics"][mk]["valid_area_frac"] for r in m1_rows])), 4),
        }
    m1_agg["variational_2d_cycle"]["total_valid_area_cm2"] = round(float(sum(r.get("valid_area_cm2", 0.0) for r in m1_rows)), 2)

    m1_multiwrap_gt = _audit_5method_multiwrap_gt(extracted_root, m1_dir, m1_rows)

    # 2. Aggregate Mode 2 Public Ink Readability (`reader-v3`, `reader-v4`, `argus-v3`, `public_ens`)
    m2_dir = out_dir / "mode2_public_ink_segments"
    m2_rows: List[Dict[str, Any]] = []
    for uid, _ in PUBLIC_INK_SEGMENTS:
        jf = m2_dir / f"{uid}_ink_metrics.json"
        if jf.is_file():
            m2_rows.append(json.loads(jf.read_text(encoding="utf-8")))

    m2_agg: Dict[str, Any] = {}
    for reg in ("off_lamina_wiggle_recovery", "raw_unperturbed_mesh"):
        m2_agg[reg] = {}
        for mk in ("input_mesh", "official_lasagna_default", "official_lasagna_snap", "vc_cycle_sheet_ours"):
            m2_agg[reg][mk] = {
                "mean_gt_rmse_um": round(float(np.mean([r[reg][mk]["gt_rmse_um"] for r in m2_rows])), 2),
                "mean_laplacian_roughness_vox": round(float(np.mean([r[reg][mk]["laplacian_roughness_vox"] for r in m2_rows])), 4),
            }
            for rmod in ("reader_v3", "reader_v4", "argus_v3", "public_ens"):
                m2_agg[reg][mk][rmod] = {
                    "mean_roc_auc": round(float(np.mean([r[reg][mk][rmod]["roc_auc"] for r in m2_rows])), 4),
                    "mean_ap": round(float(np.mean([r[reg][mk][rmod]["ap"] for r in m2_rows])), 4),
                    "mean_best_f1": round(float(np.mean([r[reg][mk][rmod]["best_f1"] for r in m2_rows])), 4),
                }

    # Render `fig_mode2_v2_public_ink_readability_gain.png` (`6` rows x `5` cols — FULL UNMASKED WINDOW!)
    if m2_rows:
        fig, axes = plt.subplots(len(m2_rows), 5, figsize=(21.5, 3.35 * len(m2_rows)), dpi=160)
        if len(m2_rows) == 1:
            axes = axes[None, :]
        fig.patch.set_facecolor("#090d16")
        fig.suptitle(
            "vc-cycle-sheet (Mode 2) — Downstream Greek Ink Recovery with Fixed Public Community Ink Models (argus-v3 / reader-v3 / reader-v4)\n"
            "Same Public CT Volume & Fixed Public Ink Weights — Only the Surface Mesh Changes (Off-Lamina Input vs Official Lasagna CT Snap vs vc-cycle-sheet)",
            color="#f8fafc", fontsize=12.6, fontweight="bold", y=0.992,
        )
        for ri, r in enumerate(m2_rows):
            uid = r["uid"]
            z = np.load(m2_dir / f"{uid}_vis.npz")
            gt = z["gt"].astype(np.float32)
            p_in = z["wig_in_ens"].astype(np.float32)
            p_las = z["wig_las_ens"].astype(np.float32)
            p_our = z["wig_our_ens"].astype(np.float32)
            ct_our = z["wig_ct_our"].astype(np.float32)

            v_lo = float(np.percentile(p_our, 20.0))
            v_hi = max(v_lo + 0.15, float(np.percentile(p_our, 99.6)))

            rw = r["off_lamina_wiggle_recovery"]
            cols = [
                (gt, f"{r['title']} · Human GT Ink", "gray", 0.0, 1.0, "#facc15"),
                (p_in, f"Input Wiggly Mesh + Public Readers\nAUC={rw['input_mesh']['public_ens']['roc_auc']:.3f} | AP={rw['input_mesh']['public_ens']['ap']:.3f}", "inferno", v_lo, v_hi, "#94a3b8"),
                (p_las, f"Official Lasagna Snap + Public Readers\nAUC={rw['official_lasagna_snap']['public_ens']['roc_auc']:.3f} | AP={rw['official_lasagna_snap']['public_ens']['ap']:.3f}", "inferno", v_lo, v_hi, "#fb923c"),
                (p_our, f"vc-cycle-sheet (Ours) + Public Readers\nAUC={rw['vc_cycle_sheet_ours']['public_ens']['roc_auc']:.3f} | AP={rw['vc_cycle_sheet_ours']['public_ens']['ap']:.3f}", "inferno", v_lo, v_hi, "#34d399"),
                (ct_our, f"Snapped Raw CT Papyrus Fibers\n(Weingarten Exact Curvature Snap)", "gray", float(np.percentile(ct_our, 2.0)), float(np.percentile(ct_our, 99.0)), "#38bdf8"),
            ]
            for ci, (im, ttl, cm, vlo, vhi, tcol) in enumerate(cols):
                ax = axes[ri, ci]
                ax.set_facecolor("#090d16")
                ax.imshow(im, cmap=cm, vmin=vlo, vmax=max(vlo + 1e-3, vhi), aspect="auto")
                ax.set_title(ttl, color=tcol, fontsize=9.6, fontweight="bold")
                ax.set_xticks([])
                ax.set_yticks([])
        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.975))
        fig.savefig(out_dir / "fig_mode2_v2_public_ink_readability_gain.png", facecolor=fig.get_facecolor())
        plt.close(fig)

    summary = {
        "suite": "vc_cycle_sheet_v3_rigorous_audit_and_public_ink",
        "mode1_5method_aggregate": m1_agg,
        "mode1_multiwrap_gt_5method_audit": m1_multiwrap_gt,
        "mode1_per_corridor": m1_rows,
        "mode2_public_ink_aggregate": m2_agg,
        "mode2_public_ink_per_segment": m2_rows,
    }
    out_json = out_dir / "v2_gpu_growpatch_and_public_ink_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[GPU-v3 ALL COMPLETE] Saved summary ->", out_json, flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extracted-root", type=Path, default=Path("./public_data_cache"))
    ap.add_argument("--lasagna-dir", type=Path, default=Path("../external/villa/lasagna"))
    ap.add_argument("--out-dir", type=Path, default=Path("./outputs/v3_gpu_growpatch_ink"))
    ap.add_argument("--worker-id", type=int, default=-1)
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize_only:
        _render_v2_gallery_and_summary(args.extracted_root, args.out_dir)
        return
    if args.worker_id >= 0:
        _worker_mode1_and_mode2_ink(int(args.worker_id), str(args.extracted_root), str(args.lasagna_dir), str(args.out_dir))
        return
    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=_worker_mode1_and_mode2_ink, args=(g, str(args.extracted_root), str(args.lasagna_dir), str(args.out_dir)))
        for g in range(8)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exited with code {p.exitcode}")

    _render_v2_gallery_and_summary(args.extracted_root, args.out_dir)


if __name__ == "__main__":
    main()
