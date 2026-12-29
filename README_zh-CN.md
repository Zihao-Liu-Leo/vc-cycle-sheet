# `vc-cycle-sheet` (`v3.3.0`)：面向赫库兰尼姆古卷虚拟展开的波前锚定单种子变分展平与无漂移 VC3D `.tifxyz` 曲面精修工具包

> **语言切换**：**[English](README.md)** | **[简体中文](README_zh-CN.md)**  
> **在线门户**：**[交互式成果与图集展示站 (GitHub Pages)](https://zihao-liu-leo.github.io/vc-cycle-sheet/)** · **[免安装在线实时试用工作台 (Hugging Face Space)](https://huggingface.co/spaces/Leo2003818/vc-cycle-sheet)** · **[MIT 开源许可](LICENSE)** · **[第三方声明](THIRD_PARTY_NOTICES.md)**

`vc-cycle-sheet` (`v3.3.0`) 是一套纯几何、开箱即用的赫库兰尼姆炭化纸莎草卷三维虚拟展开命令行工具与 Python 库，仅依赖原始 X-ray CT OME-Zarr 体数据（支持本地读取或从 `s3://vesuvius-challenge-open-data` 匿名流式直连）与公开三维表面检测模型 [`scrollprize/surface_m7_nnunet`](https://huggingface.co/scrollprize/surface_m7_nnunet)，统一打通三大核心生产环节：

1. **Mode 1（`trace-from-seed`，单种子连续成面）**：波前骨架锚定二维耦合变分片层求解 + 测地信任视界 + 多环 `A -> B_m -> A` 往返闭环门控，在 `4` 卷公开古卷 `8` 条长程走廊上展开 **`31.75 cm²`** 有效单页（**`0` 条离散跨层突跳边**，在 `27` 层独立人工真值 `.tifxyz` 检验中同层纯度达 **`63.24%`**，削减 **`61.42%`** 错层渗漏顶点）。
2. **Mode 2（`snap-and-audit-tifxyz`，已有 `.tifxyz` 亚体素锁脊精修与渐进漂移自检）**：折痕自适应抗弯曲亚体素法向锁定 + 精确 Weingarten 第二基本形式曲率解耦，在冻结 `3` 个公开社区墨迹识别模型集成下，将 `6` 个真实希腊字窗的未扰动原始人工 `.tifxyz` Mean AP 从 `0.8340` 推高至 **`0.8407`**（`4/6` 窗口超越人工精标原图，**`6/6` 窗口全胜两套官方 `ScrollPrize/villa` `lasagna` 参数** `0.5530 / 0.4977`），离层扰动恢复达 **`0.8345`**。
3. **Mode 3（`batch-vc3d-dir`，VC3D 工作区一键批量精修与错层排序）**：直接指向任意 VC3D `paths/` 目录即可输出无缝替换的 `paths_refined/` 与错层风险排行榜 `batch_audit_leaderboard.json`。

本仓库内所有汇总指标均由 [`benchmark_gallery/v3_3_master_benchmark_summary.json`](benchmark_gallery/v3_3_master_benchmark_summary.json) 自动生成并经脚本校验。

---

## 1. 社区公开基准盲测同台对比（`layerslip-20` 与 `SwitchBench-natural`）

![社区公开基准盲测三联对比图](benchmark_gallery/fig_v3_3_community_benchmarks_head_to_head.png)

### 1.1 `layerslip-20` 四卷长程错层重归位基准（`PHerc0211`, `0343`, `0841`, `1447` 共 `20` 例）

仅输入盲测导出的 `trace/*.npy`、`seed_zyx` 与公开 `surface-m7-L0-th0.2.zarr` 预测，直接调用未做任何修改的官方 `layerslip/testset/score.py`（完整原始输出见 [`benchmark_gallery/layerslip20_official_summary.txt`](benchmark_gallery/layerslip20_official_summary.txt)）：

| 方法 | 评测外半径 | `F1@3 vox` | `F1@5 vox` | **`F1@6 vox` (主指标)** | `F1@10 vox` | `Precision@6` | `Recall@6` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原始输入 `trace` | `650 vox` | `0.42984` | `0.53671` | `0.57295` | `0.66363` | `0.56217` | `0.58912` |
| 官方 `layerslip` Repair (SOTA) | `650 vox` | `0.45141` | `0.56657` | `0.60557` | `0.70096` | `0.59473` | `0.62200` |
| **`vc-cycle-sheet v3.3` (Ours)** | `650 vox` | **`0.45390`** | **`0.57459`** | **`0.61590` (`+1.03` pts)** | **`0.71043`** | **`0.62097`** | `0.61428` |
| 原始输入 `trace` | `1450 vox` | `0.26965` | `0.34442` | `0.37089` | `0.43532` | `0.43729` | `0.33085` |
| 官方 `layerslip` Repair (SOTA) | `1450 vox` | `0.29780` | `0.38198` | `0.41139` | `0.48219` | `0.48687` | `0.36557` |
| **`vc-cycle-sheet v3.3` (Ours)** | `1450 vox` | **`0.30525`** | **`0.39135`** | **`0.42185` (`+1.05` pts)** | **`0.49087`** | **`0.52443`** | `0.36129` |

### 1.2 `SwitchBench-natural` 自然跨层错层检测榜单（`PHercParis4`，`237` 评分切片 / `213` 自然错层事件）

直接调用未修改的官方 `python -m tools.switchbench_kit leaderboard`（完整榜单见 [`benchmark_gallery/switchbench_natural_leaderboard.md`](benchmark_gallery/switchbench_natural_leaderboard.md)）：

| 检测器 / 模式 | 总召回率 (`213`) | 突变错层 (`89`) | **渐进漂移 (`122`)** | 误报率 / `100 mm` (`↓`) | 评分切片覆盖率 |
|---|---:|---:|---:|---:|---:|
| **vc-cycle-sheet v3.3 (Weingarten + surface_m7 lamina-phase, high-recall)** | **`50.7%` (`108/213`)** | `66.3%` (`59/89`) | **`39.3%` (`48/122`)** | **`1.46`** | `237/237` |
| **vc-cycle-sheet v3.3 (Weingarten + surface_m7 lamina-phase, default)** | **`38.0%` (`81/213`)** | `56.2%` (`50/89`) | **`24.6%` (`30/122`)** | **`0.81`** | `237/237` |
| OneSheet [tuned: cutoff 19 chosen after aggregate scores] | `35.7%` (`76/213`) | `66.3%` (`59/89`) | `13.9%` (`17/122`) | `0.35` | `237/237` |
| sheet-guard, CT + geometry [tuned: thresholds set on v0 patches] | `30.5%` (`65/213`) | `48.3%` (`43/89`) | `18.0%` (`22/122`) | `0.38` | `237/237` |
| sheet-guard, CT only [tuned: thresholds set on v0 patches] | `27.7%` (`59/213`) | `44.9%` (`40/89`) | `15.6%` (`19/122`) | `0.30` | `237/237` |
| sheet-guard, geometry only [tuned: thresholds set on v0 patches] | `22.1%` (`47/213`) | `40.4%` (`36/89`) | `9.0%` (`11/122`) | `0.49` | `237/237` |
| tifxyz-doctor (any cue) | `11.7%` (`25/213`) | `25.8%` (`23/89`) | `1.6%` (`2/122`) | `0.43` | `237/237` |
| tifxyz-doctor (coherent-normal-step) | `11.3%` (`24/213`) | `24.7%` (`22/89`) | `1.6%` (`2/122`) | `0.43` | `237/237` |
| windcheck [author-intended: patch mode, no cell floor] | `0.5%` (`1/213`) | `1.1%` (`1/89`) | `0.0%` (`0/122`) | `0.00` | `237/237` |
| seamcheck [secondary, added after freeze] | `0.0%` (`0/213`) | `0.0%` (`0/89`) | `0.0%` (`0/122`) | `0.00` | `236/237` |
| windcheck | `0.0%` (`0/213`) | `0.0%` (`0/89`) | `0.0%` (`0/122`) | `0.00` | `28/237` |
| windaudit | `0.0%` (`0/213`) | `0.0%` (`0/89`) | `0.0%` (`0/122`) | `0.00` | `31/237` |
| #1621-style annotation check | `0.0%` (`0/213`) | `0.0%` (`0/89`) | `0.0%` (`0/122`) | `0.00` | `13/237` |
| windaudit [author-intended: attachment 0.45 D] | `0.0%` (`0/213`) | `0.0%` (`0/89`) | `0.0%` (`0/122`) | `0.04` | `48/237` |

---

## 2. 一键安装与 AWS S3 + Hugging Face 真实联网复现

```bash
pip install -e ".[m7,dev]"
pytest -v tests/test_tifxyz_and_cli.py

# 免本地大体积下载：直接流式读取公开 AWS S3 PHerc0172 + HuggingFace surface_m7 端到端冒烟验证
python3 scripts/reproduce_public_quickstart.py --out-dir ./repro_outputs --mode smoke
```

- **洁净环境实测核验记录**：[`benchmark_gallery/quickstart_live_s3_hf_verification.json`](benchmark_gallery/quickstart_live_s3_hf_verification.json) 与 [`benchmark_gallery/quickstart_live_execution.log`](benchmark_gallery/quickstart_live_execution.log)（原生兼容 NVIDIA CUDA、Apple Silicon Metal MPS 及纯 CPU）。

### 常用 CLI 命令示例

```bash
# 1. 一键批量精修并审计整个 VC3D paths/ 工作区目录
vc-cycle-sheet batch-vc3d-dir \
  --in-dir ./vc3d_workspace/paths \
  --zarr s3://vesuvius-challenge-open-data/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/2 \
  --coord-divisor 4.0 --output-voxel-size-um 2.399 \
  --out-dir ./vc3d_workspace/paths_refined

# 2. 从单个种子直接在 AWS S3 古卷上自动展开单张纸莎草曲面 (.tifxyz)
vc-cycle-sheet trace-from-seed \
  --zarr s3://vesuvius-challenge-open-data/PHerc0172/volumes/20241024131838-7.910um-53keV-masked.zarr/1 \
  --cache-dir ./s3_chunk_cache/PHerc0172_L1 \
  --auto-z-work 4800 --theta-deg 30 --arc-mm 44.0 --axial-mm 22.0 \
  --coord-divisor 2.0 --output-voxel-size-um 7.91 --tifxyz-step-vx 10.0 \
  --out-tifxyz ./outputs/PHerc0172_S3_10cm2.tifxyz

# 3. 对单个 VC3D .tifxyz 切片执行折痕自适应亚体素锁脊精修与跨层审计
vc-cycle-sheet snap-and-audit-tifxyz \
  --in-tifxyz ./input_segments/pherc0139-w016.tifxyz \
  --zarr s3://vesuvius-challenge-open-data/PHerc0139/volumes/20260102150214-2.399um-0.2m-78keV-masked.zarr/2 \
  --coord-divisor 4.0 --output-voxel-size-um 2.399 \
  --out-tifxyz ./outputs/pherc0139-w016_snapped.tifxyz
```

---

## 3. Mode 2 基准：下游真实希腊墨迹可读性增益与双参数官方 `villa/lasagna` 对比

![下游公开希腊墨迹可读性对比总图](benchmark_gallery/fig_mode2_v2_public_ink_readability_gain.png)

![Mode 2 亚体素精修与跨层检测汇总图](benchmark_gallery/fig_mode2_tifxyz_snap_and_switch_summary.png)

固定三维 CT 体数据与 `3` 个独立公开墨迹识别模型（`ruiconte/argus-v3`、`domenicor046/reader-v3`、`domenicor046/reader-v4`），在 `6` 个真实希腊字窗上对比原始人工网格、两套官方 `ScrollPrize/villa` `lasagna.offset_ct_snap` 参数及 `vc-cycle-sheet`：

| 曲面精修方法 | 原始未扰动人工 `.tifxyz` Mean AP | 离层扰动 (`~15.8 µm`) 恢复 Mean AP | 受控扰动三维法向 RMSE | 表面法向粗糙度 |
|---|---:|---:|---:|---:|
| 未精修输入网格 | `0.8340` | `0.8314` | `10.36 µm` | — |
| 官方 `villa/lasagna`（默认参数） | `0.5530` | `0.5451` | — | — |
| 官方 `villa/lasagna`（分辨率缩放参数） | `0.4977` | `0.5132` | `25.90 µm` | `37.81 µm` |
| **`vc-cycle-sheet v3.3` (Ours)** | **`0.8407`** (`4/6` 胜原始，`6/6` 全胜 Lasagna) | **`0.8345`** (`6/6` 全胜 Lasagna) | **`6.69 µm`** | **`1.89 µm`** |

逐窗口 `2×4` 高清希腊字对比图集：
- [`phercparis4-w01`](benchmark_gallery/mode2_ink_phercparis4-w01.png) · [`phercparis4-w06`](benchmark_gallery/mode2_ink_phercparis4-w06.png) · [`pherc0139-w016`](benchmark_gallery/mode2_ink_pherc0139-w016.png) · [`pherc0139-w029`](benchmark_gallery/mode2_ink_pherc0139-w029.png) · [`pherc1667-w013`](benchmark_gallery/mode2_ink_pherc1667-w013.png) · [`pherc1667-w028`](benchmark_gallery/mode2_ink_pherc1667-w028.png) · [原始草纸纤维对比 `fig_v2_mode2_lasagna_vs_ours_ct_fibers.png`](benchmark_gallery/fig_v2_mode2_lasagna_vs_ours_ct_fibers.png)

---

## 4. Mode 1 基准：`4` 卷公开古卷 `8` 条长程走廊单页展开与 `27` 层独立人工真值纯度审计

![Mode 1 四卷大面积展开汇总图](benchmark_gallery/fig_mode1_4scrolls_large_area_summary.png)

- **八走廊总有效单页展开面积**：**`31.75 cm²`**（平均有效覆盖率 `40.50%`，累计跨层离散突跳边 **`0` 条**，对比 `GrowPatch-Py` 的 `47,806` 条突跳边与逐行贪心的 `895,806` 条突跳边）。
- **`27` 层独立人工 `.tifxyz` 法向投影单层纯度审计**：同层纯度从无门控消融版的 `51.68%` 大幅提升至 **`63.24%`**，消除 **`61.42%`**（从 `351,740` 降至 `135,688`）的跨层渗漏顶点，中位法向误差 **`11.78 µm`**。
- 八走廊逐段高清诊断与纤维展开图：
  - `PHercParis4`：[SecA 诊断](benchmark_gallery/PHercParis4_secA_10cm2_diagnostic.png) / [纤维](benchmark_gallery/PHercParis4_secA_10cm2_fiber_unwrap.png) · [SecB 诊断](benchmark_gallery/PHercParis4_secB_12cm2_diagnostic.png) / [纤维](benchmark_gallery/PHercParis4_secB_12cm2_fiber_unwrap.png)
  - `PHerc0139`：[SecA 诊断](benchmark_gallery/PHerc0139_secA_10cm2_diagnostic.png) / [纤维](benchmark_gallery/PHerc0139_secA_10cm2_fiber_unwrap.png) · [SecB 诊断](benchmark_gallery/PHerc0139_secB_12cm2_diagnostic.png) / [纤维](benchmark_gallery/PHerc0139_secB_12cm2_fiber_unwrap.png)
  - `PHerc1667`：[SecA 诊断](benchmark_gallery/PHerc1667_secA_9cm2_diagnostic.png) / [纤维](benchmark_gallery/PHerc1667_secA_9cm2_fiber_unwrap.png) · [SecB 诊断](benchmark_gallery/PHerc1667_secB_10cm2_diagnostic.png) / [纤维](benchmark_gallery/PHerc1667_secB_10cm2_fiber_unwrap.png)
  - `PHerc0172`：[SecA 诊断](benchmark_gallery/PHerc0172_S3_secA_8cm2_diagnostic.png) / [纤维](benchmark_gallery/PHerc0172_S3_secA_8cm2_fiber_unwrap.png) · [SecB 诊断](benchmark_gallery/PHerc0172_S3_secB_10cm2_diagnostic.png) / [纤维](benchmark_gallery/PHerc0172_S3_secB_10cm2_fiber_unwrap.png)

---

## 5. VC3D `.tifxyz` 规范兼容性与开源许可

- 所有生成的 `.tifxyz` 目录均通过 `validate_vc3d_tifxyz_dir()` 严格规范自检（`float32` `x.tif/y.tif/z.tif`、`(-1,-1,-1)` 无效哨兵、`uint8` `mask.tif`、`meta.json` 及附加诊断通道 `cycle_error.tif`、`ridge_lock.tif`、`switch_seam_score.tif`），可直接拖入 `VC3D` 查看与继续编辑。
- 代码采用 [MIT License](LICENSE) 开源发布，上游公开权重许可详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
