# `vc-cycle-sheet` (`v3.4.0`): Wavefront-Anchored Seed-to-Sheet Variational Unwrapper & Seam-Gated Foliated `.tifxyz` Layer-Slip Refiner for VC3D

> **Language**: **[English](README.md)** | **[简体中文](README_zh-CN.md)**  
> **Live Links**: **[Interactive Results Showcase (GitHub Pages)](https://zihao-liu-leo.github.io/vc-cycle-sheet/)** · **[Try Live Online Workbench (Hugging Face Space)](https://huggingface.co/spaces/Leo2003818/vc-cycle-sheet)**

**Open-Source Contribution for Herculaneum Scroll Virtual Unwrapping ([MIT License](LICENSE) · [Third-Party Notices](THIRD_PARTY_NOTICES.md))**

`vc-cycle-sheet` (`v3.4.0`) is a standalone, GitHub-ready pure-geometry command-line toolkit and Python library unifying **four official CLI workflows** on closely packed Herculaneum scrolls — **continuous single-sheet papyrus unwrapping from a single seed (`Mode 1: trace-from-seed`)**, **crease-adaptive sub-voxel VC3D `.tifxyz` surface snapping + Seam-Gated V3.4 5-layer foliated Roof-Duality QPBO selective layer-slip repair (`Mode 2: snap-and-audit-tifxyz [--seam-gated-v34]`)**, **one-command VC3D `paths/` workspace batch refinement (`Mode 3: batch-vc3d-dir [--seam-gated-v34]`)**, and **SwitchBench-compatible continuous-score sheet-switch detection (`Mode 4: detect-switches`)** — using **only** raw X-ray CT OME-Zarr volumes (local or streamed directly from `s3://vesuvius-challenge-open-data`) and the public [`scrollprize/surface_m7_nnunet`](https://huggingface.co/scrollprize/surface_m7_nnunet) 3D surface detector.

All summary tables and figures in this README are programmatically generated from [`benchmark_gallery/v3_4_natural_growpatch_repair_summary.json`](benchmark_gallery/v3_4_natural_growpatch_repair_summary.json), [`benchmark_gallery/v3_4_master_benchmark_summary.json`](benchmark_gallery/v3_4_master_benchmark_summary.json), and [`benchmark_gallery/v3_3_master_benchmark_summary.json`](benchmark_gallery/v3_3_master_benchmark_summary.json).

---

## 1A. New in `v3.4.0`: Selective Layer-Slip Repair (`--seam-gated-v34`) — Real Natural `GrowPatch-Py` `.tifxyz` Slips & 24-Window Four-Scroll Holdout Benchmark

### A. Real Natural Single-Seed `GrowPatch-Py` `.tifxyz` Layer-Slip Repair (**Zero Synthetic Injection**)

![Genuine Natural GrowPatch-Py Layer-Slip Selective Repair & Greek Ink Recovery](benchmark_gallery/fig_v3_4_natural_growpatch_slip_ink_recovery.png)

To validate `Seam-Gated V3.4` (`vc_cycle_sheet.seam_gated_v34`) on **100% organic tracer failures with zero synthetic offset and zero injected seam mask**, we run unmodified single-seed `GrowPatch-Py` wavefront tracing (`mesh_step = 4 px` over a pure 6-DOF global scroll cylinder chart) across all **`24` human-annotated Greek ink windows** (`PHercParis4`, `PHerc0139`, `PHerc1667`, `PHerc0814`) using **only** public CT + `scrollprize/surface_m7_nnunet`, and score every exported `.tifxyz` with the **100% frozen public ink reader ensemble** (`ruiconte/argus-v3 + domenicor046/reader-v3 + domenicor046/reader-v4`; full per-window JSON in [`benchmark_gallery/v3_4_natural_growpatch_repair_summary.json`](benchmark_gallery/v3_4_natural_growpatch_repair_summary.json) and VC3D-ready `.tifxyz` before/after pairs in [`benchmark_gallery/natural_slip_tifxyz_examples/`](benchmark_gallery/natural_slip_tifxyz_examples/)):

- **`13 / 24` windows naturally exhibit genuine organic wrap-jumps (`slipped area >= 5%`)** across compressed Herculaneum creases, while **`11 / 24` windows remain clean (`slipped area < 5%`)**, serving as built-in negative controls (`10 / 11` clean windows keep `seam_gate_triggered = False` with **exact `0.00%` coordinate change** relative to `V3.3`; the sole border case `PHerc0139 · w039` at `4.3%` V-crease slip triggers the gate and is reported transparently in [`v3_4_natural_growpatch_repair_summary.json`](benchmark_gallery/v3_4_natural_growpatch_repair_summary.json)).

| Method (`Zero Synthetic Injection`, Frozen Public Ink Ensemble) | All `24` Windows Mean Ink AP | **`13` Natural-Slip Windows (`>=5%`) Mean Ink AP** | `13` Natural-Slip Same-Wrap Purity (`↑`) | `13` Natural-Slip Slipped Area (`↓`) |
|---|---:|---:|---:|---:|
| Natural Single-Seed `GrowPatch-Py` (`.tifxyz` Input) | `84.61%` | `80.99%` | `76.70%` | `21.15%` |
| Official `ScrollPrize/villa` `lasagna.offset_ct_snap` | `63.25%` | `63.17%` | `71.37%` | `24.41%` |
| `vc-cycle-sheet v3.3` (Sub-Voxel Weingarten Snap Only) | `84.42%` | `80.76%` | `76.73%` | `21.09%` |
| **`vc-cycle-sheet v3.4` (`--seam-gated-v34`, Selective Repair)** | **`85.11%`** | **`82.69%` (`+1.70 AP` vs GP / `+1.93 AP` vs V3.3)** | **`80.43%` (`+3.73%`)** | **`17.36%`** |
| **`vc-cycle-sheet v3.4` (`5-Layer Foliated QPBO + Fiber Barcode`)** | **`85.80%`** | **`83.94%` (`+2.95 AP` vs GP / `+3.18 AP` vs V3.3, `9W/1L`)** | **`83.74%` (`+7.04%`)** | **`14.01%`** |
| Human Annotated Sheet Oracle Reference | `89.80%` | `89.91%` | `100.00%` | `0.00%` |

**Representative VC3D `.tifxyz` Before/After Pairs Included in [`benchmark_gallery/natural_slip_tifxyz_examples/`](benchmark_gallery/natural_slip_tifxyz_examples/)**:
- **`PHerc1667 · w028`**: Natural `GrowPatch-Py` slips across `45.2%` of the window (`Purity = 53.2%`, `Ink AP = 35.19%`) → `Seam-Gated V3.4` pulls the slipped right basin back onto the anchor sheet (**`Purity = 82.0%` (`+28.8%`)**, **`Ink AP = 56.24%` (`+21.05 AP`)**, recovering Greek `Α`).
- **`PHercParis4 · w03` (Holdout)**: Natural `GrowPatch-Py` clips the right vertical stroke of Greek `ΘΗ` (`Ink AP = 82.41%`, `Lasagna = 52.11%`) → `Seam-Gated V3.4` restores the slipped top-right stroke (**`Ink AP = 85.01%` (`+2.60 AP`)**, `Letters: 4 → 5`).
- **`PHerc1667 · w029` (Holdout)**: Natural slip `29.3% → 24.2%`, `Purity = 68.2% → 73.0%`, **`Ink AP = 74.23% → 75.92%` (`+1.69 AP`)**.
- **`PHerc1667 · w031` (Holdout)**: Natural slip `8.3% → 3.5%`, **`Purity = 90.8% → 95.7%` (`+4.9%`)**, `Ink AP = 83.21%` vs `Lasagna = 50.95%`.

### B. 24-Window Four-Scroll Controlled Layer-Slip Benchmark & 18-Window Unseen Holdout Generalization

![Four-Scroll 24-Window Unseen Holdout Gallery](benchmark_gallery/fig_v3_4_24window_4scroll_holdout_gallery.png)

Across **`24` Greek ink windows spanning `4` scrolls** (`6` canonical development windows + **`18` strictly unseen zero-shot holdout windows** including cross-scroll `PHerc0814 · 46527`; full data in [`benchmark_gallery/v3_4_master_benchmark_summary.json`](benchmark_gallery/v3_4_master_benchmark_summary.json)):
- **All `24` Windows**: Slipped Input `74.47%` / Official `Lasagna` `59.40%` / `V3.3` `75.29%` → **`Seam-Gated V3.4`: `84.82%` (`+9.53 AP`, `23/24` wins, `0` regressions)**, `Same-Wrap Purity`: `62.66% → 92.85%`.
- **`18` Unseen Zero-Shot Holdouts**: `V3.3` `76.50%` → **`Seam-Gated V3.4`: `86.94%` (`+10.44 AP`, `18/18` wins, `0` regressions)**.
- **Clean Unperturbed Single-Sheet Control (`24/24` Windows)**: **`0 / 24` regressions** (`Seam-Gated V3.4` matches `V3.3` `89.64%` bit-for-bit when no switch seam is present).

---

## 1. Core Problems Addressed (`2026 Open Problems #3, #4, #5 & Rollout Drift`)

1. **Mode 1 (`trace-from-seed`) — Wavefront-Anchored 2D Variational Sheet + Geodesic Wavefront-Trust Horizon + Certified Multi-Ring Cycle Verification**:
   - **Streamline-Guided Polar-Cylindrical Parameterization `(Z, R, S)` + Nyquist-Safe (`97×177 -> 129×241`) Predictor-Corrector Ribbon** supporting both official `umbilicus.json` files and a **self-supervised Huber-IRLS radial gradient-line intersection estimator** (`PHerc1667`, `PHerc0172`).
   - **Wavefront-Anchored 2D Variational PDE (`0` Discrete Jump Edges, `63.24%` Human-GT Same-Sheet Purity)**: Extracts the strictly jump-free (`|Δu| <= 0.34 d_wrap`), seed-connected ridge wavefront skeleton (`gp_core`) with two conservative tear-bridging passes to anchor the 2D variational solver across compressed creases while smoothing sub-voxel wavefront staircasing.
   - **Joint Certified Multi-Ring `A -> B_m -> A` Cycle Gate + Wavefront-Trust Horizon**: Eliminates **`61.42%`** of wrong-wrap bleed vertices across `27` independent human `.tifxyz` wraps (`PHerc0139`, `PHercParis4`, `PHerc1667`), preventing open-loop gradual ramp drift across fused multi-wrap folds.

2. **Mode 2 (`snap-and-audit-tifxyz`) — Crease-Adaptive Exact Weingarten Curvature-Coupled `.tifxyz` Snapping & Sheet-Switch Detection (`Open Problems #3 & #4`)**:
   - Solves a smooth 2D coupled sub-voxel normal-offset field `δ_snap(r, c)` over band-sparse `256³` `surface_m7` blocks (`±13` working voxels at `0.5`-voxel ray step) with **crease-adaptive bending stiffness attenuation** (`preserving sharp scroll folds without corner rounding`) and recto-lamina anchoring.
   - Integrates the **exact Weingarten second-fundamental-form differential form**
     $$\partial_i \delta = -\frac{\mathbf{n}_{\text{CT}}(\mathbf{q}) \cdot (\partial_i \mathbf{p} + \delta\, \partial_i \mathbf{n}_{\text{mesh}})}{\mathbf{n}_{\text{CT}}(\mathbf{q}) \cdot \mathbf{n}_{\text{mesh}}}$$
     to separate genuine tight inner-wrap curvature from abrupt or gradual inter-wrap sheet-switch seams (`switch_seam_score.tif`).

3. **Mode 3 (`batch-vc3d-dir`) — Zero-Friction VC3D `paths/` Workspace Batch Refinement & Switch-Seam Leaderboard**:
   - Point `vc-cycle-sheet batch-vc3d-dir` at any VC3D `paths/` directory (supporting both `*.tifxyz` folders and bare VC3D segment UUID folders containing `x.tif/y.tif/z.tif/meta.json`); reuses a single OME-Zarr streamer and `surface_m7` model to emit a drop-in `paths_refined/` folder plus `batch_audit_leaderboard.json` ranked by `flagged_switch_vertex_frac`.

---

## 1B. Blind Head-to-Head on Public Community Benchmarks (`SwitchBench-natural` & `layerslip-20`)

![Community Benchmarks Head-to-Head](benchmark_gallery/fig_v3_3_community_benchmarks_head_to_head.png)

To verify generalizability on **independent external community benchmarks** using their untouched official scoring harnesses (`zero` access to reference surfaces or event labels during inference; reproducible via `scripts/run_community_benchmarks_v3_3.py`):

### A. `layerslip-20` Long-Range Sheet-Slip Repair Benchmark (`20` Cases Across `PHerc0211`, `0343`, `0841`, `1447`)

Evaluated with the untouched official `layerslip/testset/score.py` ([`benchmark_gallery/layerslip20_official_summary.txt`](benchmark_gallery/layerslip20_official_summary.txt)) using **only** the blind exported `trace/*.npy`, `seed_zyx`, and public `surface-m7-L0-th0.2.zarr` predictions (reporting both the `100%`-area-retaining full transport mode and the cycle-confidence gated mode, which trims `~8.1%` / `10.8%` uncertain seam vertices for higher precision; full per-case forensics including `PHerc0841` in [`v3_4_master_benchmark_summary.json`](benchmark_gallery/v3_4_master_benchmark_summary.json)):

| Method (`20` Cases, `4` Scrolls) | Outer Radius | `F1 @ 3 vox` | `F1 @ 5 vox` | **`F1 @ 6 vox` (Primary)** | `F1 @ 10 vox` | `Precision @ 6` | `Recall @ 6` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Input Trace (Unrepaired) | `650 vox` | `0.42984` | `0.53671` | `0.57295` | `0.66363` | `0.56217` | `0.58912` |
| Published `layerslip` Repair | `650 vox` | `0.45141` | `0.56657` | `0.60557` | `0.70096` | `0.59473` | `0.62200` |
| `vc-cycle-sheet v3.3` (Full Transport + Ridge Lock) | `650 vox` | `0.44556` | `0.56516` | `0.60556` | `0.70025` | `0.59379` | `0.62295` |
| **`vc-cycle-sheet v3.3` (+ Cycle-Confidence Gate)** | **`650 vox`** | **`0.45390`** | **`0.57459`** | **`0.61590`** | **`0.71043`** | **`0.62097`** | **`0.61428`** |
| Input Trace (Unrepaired) | `1450 vox` | `0.26965` | `0.34442` | `0.37089` | `0.43532` | `0.43729` | `0.33085` |
| Published `layerslip` Repair | `1450 vox` | `0.29780` | `0.38198` | `0.41139` | `0.48219` | `0.48687` | `0.36557` |
| `vc-cycle-sheet v3.3` (Full Transport + Ridge Lock) | `1450 vox` | `0.29723` | `0.38225` | `0.41215` | `0.48148` | `0.48714` | `0.36658` |
| **`vc-cycle-sheet v3.3` (+ Cycle-Confidence Gate)** | **`1450 vox`** | **`0.30525`** | **`0.39135`** | **`0.42185`** | **`0.49087`** | **`0.52443`** | **`0.36129`** |

### B. `SwitchBench-natural` (`PHercParis4`, `237` Scored Patches / `213` Real Natural Switches: `89` Abrupt + `122` Gradual)

Evaluated with the untouched official `python3 -m tools.switchbench_kit leaderboard` ([`benchmark_gallery/switchbench_natural_leaderboard.md`](benchmark_gallery/switchbench_natural_leaderboard.md); reproducible via `vc-cycle-sheet detect-switches` and `scripts/run_switchbench_froc_v3_4.py`) across all `237/237` (`100%` coverage) `PHercParis4` patches — including **exact matched false-alarm budget (`<= OneSheet`: `57` vs `58` FAs)** and **strict Spatial Axial-Z 2-Fold Out-of-Fold Blind Cross-Validation** (`calibrating threshold strictly on the opposite scroll half Z < 12801 vs Z >= 12801 with zero in-sample threshold tuning`):

| Method (`Full 237-Patch Coverage`) | Overall Recall (`213`) | Abrupt Recall (`89`) | **Gradual-Drift Recall (`122`)** | False Alarms / `100 mm` (`Count`) | Patch Coverage |
|---|---:|---:|---:|---:|---:|
| **`vc-cycle-sheet v3.4` (`adaptive-dwrap`, balanced)** | **`49.3% (105/213)`** | **`64.0% (57/89)`** | **`38.5% (47/122)`** | **`0.68` (`112`)** | `237/237` |
| **`vc-cycle-sheet v3.4` (Spatial 2-Fold Out-of-Fold Blind CV)** | **`43.2% (92/213)`** | **`62.9% (56/89)`** | **`28.7% (35/122)` (`2.06×` OneSheet)** | **`0.43` (`70`)** | `237/237` |
| **`vc-cycle-sheet v3.4` (`matched-FA <= OneSheet`: `57` vs `58` FAs)** | **`40.8% (87/213)`** | **`58.4% (52/89)`** | **`27.9% (34/122)` (`2.00×` OneSheet)** | **`0.35` (`57`)** | `237/237` |
| **`vc-cycle-sheet v3.4` (`low-FA`: `45` vs `58` FAs)** | **`39.4% (84/213)`** | **`58.4% (52/89)`** | **`25.4% (31/122)` (`1.82×` OneSheet)** | **`0.27` (`45`)** | `237/237` |
| **`vc-cycle-sheet v3.4` (`ultra-low-FA`: `26` vs `58` FAs)** | **`32.9% (70/213)`** | **`49.4% (44/89)`** | **`21.3% (26/122)` (`1.53×` OneSheet)** | **`0.16` (`26`)** | `237/237` |
| `vc-cycle-sheet v3.3` (high-recall audit mode) | `50.7% (108/213)` | `66.3% (59/89)` | `39.3% (48/122)` | `1.46` (`239`) | `237/237` |
| `OneSheet [tuned: cutoff 19 chosen after aggregate scores]` | `35.7% (76/213)` | `66.3% (59/89)` | `13.9% (17/122)` | `0.35` (`58`) | `237/237` |
| `sheet-guard, CT + geometry [tuned: thresholds set on v0 patches]` | `30.5% (65/213)` | `48.3% (43/89)` | `18.0% (22/122)` | `0.38` (`63`) | `237/237` |
| `sheet-guard, CT only [tuned: thresholds set on v0 patches]` | `27.7% (59/213)` | `44.9% (40/89)` | `15.6% (19/122)` | `0.30` (`49`) | `237/237` |
| `sheet-guard, geometry only [tuned: thresholds set on v0 patches]` | `22.1% (47/213)` | `40.4% (36/89)` | `9.0% (11/122)` | `0.49` (`80`) | `237/237` |
| `tifxyz-doctor (any cue)` | `11.7% (25/213)` | `25.8% (23/89)` | `1.6% (2/122)` | `0.43` (`71`) | `237/237` |
| `tifxyz-doctor (coherent-normal-step)` | `11.3% (24/213)` | `24.7% (22/89)` | `1.6% (2/122)` | `0.43` (`70`) | `237/237` |

---

## 2. Installation & Live Public AWS S3 + HuggingFace Quickstart

```bash
pip install -e ".[m7,dev]"
pytest -v tests/test_tifxyz_and_cli.py

# Zero-preparation live S3 + HuggingFace reproduction (verifies trace-from-seed, snap-and-audit-tifxyz, and batch-vc3d-dir):
python3 scripts/reproduce_public_quickstart.py --out-dir ./repro_outputs --mode smoke
```

- **Verified Cleanroom Live Network Execution ([`benchmark_gallery/quickstart_live_s3_hf_verification.json`](benchmark_gallery/quickstart_live_s3_hf_verification.json) & [`benchmark_gallery/quickstart_live_execution.log`](benchmark_gallery/quickstart_live_execution.log))**:
  - Streams `s3://vesuvius-challenge-open-data/PHerc0172/...` anonymously over HTTPS + fetches `scrollprize/surface_m7_nnunet` live from Hugging Face (`status = "ok"`, Mode-2 ridge lock improved `0.7696 -> 0.7878`, VC3D `.tifxyz` spec check `ok = True`).

### Direct CLI Examples (Including VC3D Workspace Batch Mode)

```bash
# 1. Batch-refine & switch-audit an entire VC3D paths/ workspace directory in one pass
vc-cycle-sheet batch-vc3d-dir \
  --in-dir ./vc3d_workspace/paths \
  --zarr s3://vesuvius-challenge-open-data/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/2 \
  --coord-divisor 4.0 --output-voxel-size-um 2.399 \
  --out-dir ./vc3d_workspace/paths_refined

# 2. Unwrap a single papyrus sheet directly from s3://vesuvius-challenge-open-data
vc-cycle-sheet trace-from-seed \
  --zarr s3://vesuvius-challenge-open-data/PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr/1 \
  --cache-dir ./s3_chunk_cache/PHerc0172_L1 \
  --auto-z-work 4800 --theta-deg 30 --arc-mm 44.0 --axial-mm 22.0 \
  --coord-divisor 2.0 --output-voxel-size-um 7.91 --tifxyz-step-vx 10.0 \
  --out-tifxyz ./outputs/PHerc0172_S3_10cm2.tifxyz

# 3. Sub-voxel snap, sheet-switch audit, and Seam-Gated V3.4 selective layer-slip repair on a VC3D .tifxyz segment
vc-cycle-sheet snap-and-audit-tifxyz \
  --in-tifxyz ./benchmark_gallery/natural_slip_tifxyz_examples/aligned__pherc1667-w028/aligned__pherc1667-w028_natural_growpatch.tifxyz \
  --zarr s3://vesuvius-challenge-open-data/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2 \
  --coord-divisor 4.0 --output-voxel-size-um 2.399 \
  --seam-gated-v34 \
  --out-tifxyz ./outputs/pherc1667-w028_repaired.tifxyz

# 4. Export SwitchBench-compatible [x, y, z] sheet-switch alarms + continuous confidence scores
vc-cycle-sheet detect-switches \
  --in-tifxyz ./benchmark_gallery/natural_slip_tifxyz_examples/aligned__pherc1667-w028/aligned__pherc1667-w028_natural_growpatch.tifxyz \
  --zarr s3://vesuvius-challenge-open-data/PHerc1667/volumes/20251217075048-2.399um-0.2m-78keV-masked.zarr/2 \
  --coord-divisor 4.0 --operating-mode matched-fa \
  --out-alarms-json ./outputs/alarms.json --out-candidates-json ./outputs/candidates.json
```

---

## 3. Mode 2 Benchmark: Downstream Greek Ink Readability Gain & Dual Official `villa/lasagna` Comparison

![Downstream Greek Ink Recovery with Fixed Public Readers](benchmark_gallery/fig_mode2_v2_public_ink_readability_gain.png)

![Mode 2 Snap and Audit Summary](benchmark_gallery/fig_mode2_tifxyz_snap_and_switch_summary.png)

Holding the 3D CT volume and **three independent public community ink models** ([`ruiconte/argus-v3`](https://huggingface.co/ruiconte/argus-v3), [`domenicor046/reader-v3`](https://huggingface.co/domenicor046/reader-v3), [`domenicor046/reader-v4`](https://huggingface.co/domenicor046/reader-v4)) **100% frozen** across 6 real Greek ink windows (`PHercParis4 w01/w06`, `PHerc0139 w016/w029`, `PHerc1667 w013/w028`), we compare:
1. **Unrefined Input `.tifxyz`**,
2. **Official `ScrollPrize/villa` `lasagna.offset_ct_snap` (`v0.2.0rc7`, Unmodified Default `PARAMS`)**,
3. **Official `lasagna.offset_ct_snap` (`Resolution-Scaled PARAMS` divided by `coord_divisor`)**, and
4. **`vc-cycle-sheet v3.3` (Crease-Adaptive 2D Coupled + Exact Weingarten Curvature Snap)**.

| Surface Refinement Method | Raw Unperturbed Human `.tifxyz` Mean AP | Off-Lamina Perturbed (`~15.8 µm`) Mean AP | Controlled Wiggle 3D RMSE | Surface Normal Roughness |
|---|---:|---:|---:|---:|
| Unrefined Input Mesh | `0.8340` | `0.8314` | `10.36 µm` | — |
| Official `villa/lasagna` (Default `PARAMS`) | `0.5530` | `0.5451` | — | — |
| Official `villa/lasagna` (Resolution-Scaled) | `0.4977` | `0.5132` | `25.90 µm` | `37.81 µm` |
| **`vc-cycle-sheet v3.3` (Ours)** | **`0.8407`** (`+0.67` AP pts, `4/6` vs Raw, `6/6` vs Lasagna) | **`0.8345`** (`6/6` vs Lasagna) | **`6.69 µm`** | **`1.89 µm`** |

### Per-Window Mode 2 Public-Ensemble Ink AP Breakdown (`argus-v3 + reader-v3 + reader-v4`)

Each window link opens an **8-panel (`2×4`) visual plate** comparing all 4 methods on **both** the unperturbed human `.tifxyz` mesh (top row) and the off-lamina perturbed mesh + snapped CT fibers (bottom row):

| Public Ink Window (`2×4` Raw & Wiggle Plate) | Raw Input AP | Lasagna (Def / Scaled) Raw AP | **`vc-cycle-sheet` Raw AP** | Wiggle Input AP | Lasagna (Def / Scaled) Wiggle AP | **`vc-cycle-sheet` Wiggle AP** |
|---|---:|---:|---:|---:|---:|---:|
| [`phercparis4-w01`](benchmark_gallery/mode2_ink_phercparis4-w01.png) | `0.9717` | `0.7500` / `0.8228` | **`0.9729`** | `0.9660` | `0.7256` / `0.7922` | **`0.9663`** |
| [`phercparis4-w06`](benchmark_gallery/mode2_ink_phercparis4-w06.png) | `0.8757` | `0.7393` / `0.7066` | **`0.8655`** | `0.8716` | `0.7739` / `0.7672` | **`0.8585`** |
| [`pherc0139-w016`](benchmark_gallery/mode2_ink_pherc0139-w016.png) | `0.7020` | `0.3043` / `0.3315` | **`0.7261`** | `0.6871` | `0.3513` / `0.3228` | **`0.6725`** |
| [`pherc0139-w029`](benchmark_gallery/mode2_ink_pherc0139-w029.png) | `0.8050` | `0.4767` / `0.3312` | **`0.8368`** | `0.7803` | `0.4755` / `0.2758` | **`0.8691`** |
| [`pherc1667-w013`](benchmark_gallery/mode2_ink_pherc1667-w013.png) | `0.8683` | `0.4365` / `0.3948` | **`0.8310`** | `0.8732` | `0.3891` / `0.4434` | **`0.8497`** |
| [`pherc1667-w028`](benchmark_gallery/mode2_ink_pherc1667-w028.png) | `0.7813` | `0.6109` / `0.3995` | **`0.8120`** | `0.8102` | `0.5555` / `0.4780` | **`0.7910`** |

Additional raw CT fiber comparison vs Official `lasagna`: [`fig_v2_mode2_lasagna_vs_ours_ct_fibers.png`](benchmark_gallery/fig_v2_mode2_lasagna_vs_ours_ct_fibers.png).

---

## 4. Mode 1 Benchmark: 8 Public Corridors Across 4 Scrolls (`31.75 cm²` Valid Single-Sheet Area, `63.24%` Same-Sheet Purity, `0` Jump Edges)

![Mode 1 Multi-Scroll Summary](benchmark_gallery/fig_mode1_4scrolls_large_area_summary.png)

### 4.1 5-Method Head-to-Head & Wavefront/Cycle-Gate Ablation Across Identical Seeds

| Tracing Method | Mean Valid Coverage | Total Valid Area (`8` Corridors) | Total Inter-Wrap Jump Edges | Mean `surface_m7` Ridge Lock |
|---|---:|---:|---:|---:|
| Intensity Baseline | `98.52%` | — | `36,480` | `0.1824` |
| 1D Row-Wise Greedy Snap | `98.40%` | — | `895,806` | `0.7701` |
| Wavefront GrowPatch-Py | `27.52%` | — | `47,806` | `0.8695` |
| `vc-cycle-sheet` (w/o Cycle/Horizon Gate) | `57.11%` | — | `226` | `0.7046` |
| **`vc-cycle-sheet v3.3` (Full)** | **`40.50%`** | **`31.75 cm²`** | **`0`** | **`0.7178`** |

### 4.2 Per-Corridor Mode 1 Results (`Identical Seeds Across 4 Public Scrolls`)

| Corridor ID | Scroll | Valid Area (`v3.3`) | `v3.3` Valid % | `w/o Gate` Valid % | `GrowPatch-Py` Valid % | `v3.3` Jump Edges | Mean Ridge Lock | Seed Closure Error |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [`PHercParis4_secA_10cm2`](benchmark_gallery/PHercParis4_secA_10cm2_diagnostic.png) | `PHercParis4` | `0.80 cm²` | `8.22%` | `59.63%` | `5.86%` (`4668` jumps) | `0` | `0.6969` | `0.13 vox` |
| [`PHercParis4_secB_12cm2`](benchmark_gallery/PHercParis4_secB_12cm2_diagnostic.png) | `PHercParis4` | `2.40 cm²` | `20.77%` | `50.42%` | `12.53%` (`6353` jumps) | `0` | `0.4957` | `0.16 vox` |
| [`PHerc0139_secA_10cm2`](benchmark_gallery/PHerc0139_secA_10cm2_diagnostic.png) | `PHerc0139` | `6.13 cm²` | `61.42%` | `68.36%` | `44.37%` (`8246` jumps) | `0` | `0.8501` | `0.04 vox` |
| [`PHerc0139_secB_12cm2`](benchmark_gallery/PHerc0139_secB_12cm2_diagnostic.png) | `PHerc0139` | `5.53 cm²` | `50.43%` | `61.33%` | `36.61%` (`1150` jumps) | `0` | `0.8435` | `0.06 vox` |
| [`PHerc1667_secA_9cm2`](benchmark_gallery/PHerc1667_secA_9cm2_diagnostic.png) | `PHerc1667` | `2.87 cm²` | `31.70%` | `39.87%` | `14.01%` (`1121` jumps) | `0` | `0.7942` | `0.98 vox` |
| [`PHerc1667_secB_10cm2`](benchmark_gallery/PHerc1667_secB_10cm2_diagnostic.png) | `PHerc1667` | `2.49 cm²` | `24.75%` | `41.15%` | `11.16%` (`3633` jumps) | `0` | `0.7268` | `0.07 vox` |
| [`PHerc0172_S3_secA_8cm2`](benchmark_gallery/PHerc0172_S3_secA_8cm2_diagnostic.png) | `PHerc0172` | `5.64 cm²` | `67.14%` | `73.17%` | `66.36%` (`13300` jumps) | `0` | `0.7189` | `0.17 vox` |
| [`PHerc0172_S3_secB_10cm2`](benchmark_gallery/PHerc0172_S3_secB_10cm2_diagnostic.png) | `PHerc0172` | `5.90 cm²` | `59.57%` | `62.93%` | `29.27%` (`9335` jumps) | `0` | `0.6166` | `0.02 vox` |

### 4.3 Independent Multi-Wrap Human `.tifxyz` Ground-Truth Sheet-Identity Audit (`27` Official Segments)

Evaluating all 5 methods against **`27` independent human-annotated `.tifxyz` wraps** (`PHerc0139`, `PHercParis4`, `PHerc1667`) via exact surface-normal projection (`|Δn| <= 3.5` working voxels inside each GT patch footprint; Wavefront-Anchored Variational Sheet + Cycle/Horizon Verification eliminates **`61.42%`** of wrong-wrap bleed vertices relative to `w/o Cycle/Horizon Gate`):

| Method | Vertices Inside Human GT Envelope | Wrong-Wrap Bleed Vertices (`↓`) | Mean Same-Sheet Purity (`↑`) | Mean Cross-Wrap Leakage (`↓`) | Median Surface-Normal Error (`↓`) |
|---|---:|---:|---:|---:|---:|
| Intensity Baseline | `863,296` | `471,044` | `34.54%` | `65.46%` | `16.10 µm` |
| 1D Row-Wise Greedy | `1,371,044` | `707,012` | `38.61%` | `61.39%` | `10.80 µm` |
| Wavefront-GrowPatch-Py | `429,936` | `54,744` | `76.65%` | `23.35%` | `11.06 µm` |
| vc-cycle-sheet (w/o Cycle/Horizon Gate) | `930,660` | `351,740` | `51.68%` | `48.32%` | `11.51 µm` |
| vc-cycle-sheet v3.3 (Full) | `588,404` | `135,688` | `63.24%` | `36.76%` | `11.78 µm` |

---

## 5. VC3D `.tifxyz` Specification Compliance & Archive Contents

- Every `.tifxyz` directory generated by `vc-cycle-sheet` passes `validate_vc3d_tifxyz_dir()` (`float32` `x.tif/y.tif/z.tif`, `(-1,-1,-1)` invalid sentinel, `Z > 0` load rule, `uint8` `mask.tif`, `meta.json` with `scale`, `bbox`, `area_cm2`, plus extra diagnostic channels `cycle_error.tif`, `ridge_lock.tif`, `switch_seam_score.tif`).
- Full machine-readable benchmark outputs: [`benchmark_gallery/v3_3_master_benchmark_summary.json`](benchmark_gallery/v3_3_master_benchmark_summary.json).
