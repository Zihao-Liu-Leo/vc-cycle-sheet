# Third-Party Data, Models, and License Notices

## 1. `vc-cycle-sheet` Source Code
All original source code in `vc-cycle-sheet` (`vc_cycle_sheet/`, `scripts/`, `tests/`) is released under the **MIT License** (see [`LICENSE`](LICENSE)).

## 2. Herculaneum Scroll CT Volumes & Segmentations (`Vesuvius Challenge Open Data`)
- **Source**: `s3://vesuvius-challenge-open-data` (`PHercParis4` / Scroll 1, `PHerc0139`, `PHerc1667`, `PHerc0172` / Scroll 5) provided by **Scroll Prize, Inc. / Vesuvius Challenge** and partner synchrotron facilities (ESRF / Diamond Light Source).
- **License**: **Creative Commons Attribution-NonCommercial 4.0 International (`CC BY-NC 4.0`)**, subject to the [Vesuvius Challenge Data Terms & Citation Guidelines](https://scrollprize.org/data).
- **Note**: No raw synchrotron scan volumes are redistributed in this archive; CLI commands and quickstart scripts stream open OME-Zarr chunks on demand, and `benchmark_gallery/` contains only compact derived evaluation plots and JSON summaries with full scroll attribution.

## 3. Public 3D Surface & Ink Reference Models (`Hugging Face / ScrollPrize Community`)
- **[`scrollprize/surface_m7_nnunet`](https://huggingface.co/scrollprize/surface_m7_nnunet)**:
  - Public 3D nnU-Net papyrus surface detector released by the Vesuvius Challenge / ScrollPrize community under **Apache License 2.0** (credit to the `surface_m7` authors and ScrollPrize contributors).
- **[`ruiconte/argus-v3`](https://huggingface.co/ruiconte/argus-v3)**, **[`domenicor046/reader-v3`](https://huggingface.co/domenicor046/reader-v3)**, and **[`domenicor046/reader-v4`](https://huggingface.co/domenicor046/reader-v4)** *(used strictly with frozen public weights as downstream surface-quality evaluators in Mode-2 benchmarks)*:
  - Public community surface-guided ink detection checkpoints shared on Hugging Face by Vesuvius Challenge Progress Prize contributors under open-source licenses per their respective model cards.
- **Note**: Model weights are fetched on demand from Hugging Face (`huggingface_hub`) and are never redistributed inside the `vc-cycle-sheet` archive.

## 4. VC3D `.tifxyz` Mesh Specification & Official Reference Baseline
- `.tifxyz` directory specification and official `lasagna.offset_ct_snap` (`v0.2.0rc7`) baseline follow [`ScrollPrize/villa`](https://github.com/ScrollPrize/villa) (`lasagna/tifxyz_format.md` and `lasagna/offset_ct_snap.py`).
