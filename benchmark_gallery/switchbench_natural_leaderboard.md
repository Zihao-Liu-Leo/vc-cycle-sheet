# SwitchBench-natural leaderboard (PHercParis4)

Generated 2026-12-30T05:31:19Z with switchbench_kit 1.0.0. Corpus sha256 `e244a9074017924f...`; matching 1.0 mm; per-patch cap 3; false alarms deduplicated at 0.5 mm.

| Detector | Mode | Recall | 95% CI (Wilson) | False alarms / 100 mm | FA 95% CI (bootstrap) | Patches with a verdict | Scope | Recall: abrupt | Recall: gradual | Tool @ commit |
|---|---|---|---|---|---|---|---|---|---|---|
| vc-cycle-sheet v3.4 (adaptive-dwrap, balanced) | balanced | 49% (105/213) | [43%, 56%] | 0.68 | [0.32, 1.21] | 237/237 | Full | 64% (57/89) | 39% (47/122) | vc-cycle-sheet@3.4.0 |
| vc-cycle-sheet v3.4 (spatial 2-fold out-of-fold blind CV) | blind-2fold-CV | 43% (92/213) | [37%, 50%] | 0.43 | [0.17, 0.81] | 237/237 | Full | 63% (56/89) | 29% (35/122) | vc-cycle-sheet@3.4.0 |
| vc-cycle-sheet v3.4 (adaptive-dwrap, matched-FA <= OneSheet: 57 vs 58 FAs) | matched-FA | 41% (87/213) | [34%, 48%] | 0.35 | [0.16, 0.61] | 237/237 | Full | 58% (52/89) | 28% (34/122) | vc-cycle-sheet@3.4.0 |
| vc-cycle-sheet v3.4 (adaptive-dwrap, low-FA: 45 vs 58 FAs) | low-FA | 39% (84/213) | [33%, 46%] | 0.27 | [0.11, 0.51] | 237/237 | Full | 58% (52/89) | 25% (31/122) | vc-cycle-sheet@3.4.0 |
| OneSheet [tuned: cutoff 19 chosen after aggregate scores] | tuned | 36% (76/213) | [30%, 42%] | 0.35 | [0.15, 0.64] | 237/237 | Full | 66% (59/89) | 14% (17/122) | onesheet@v0.11.0 |
| vc-cycle-sheet v3.4 (adaptive-dwrap, ultra-low-FA: 34 vs 58 FAs) | ultra-low-FA | 33% (70/213) | [27%, 39%] | 0.16 | [0.04, 0.36] | 237/237 | Full | 49% (44/89) | 21% (26/122) | vc-cycle-sheet@3.4.0 |
| sheet-guard, CT + geometry [tuned: thresholds set on v0 patches] | tuned | 31% (65/213) | [25%, 37%] | 0.38 | [0.20, 0.61] | 237/237 | Full | 48% (43/89) | 18% (22/122) | sheet-guard@9990d5c |
| sheet-guard, CT only [tuned: thresholds set on v0 patches] | tuned | 28% (59/213) | [22%, 34%] | 0.30 | [0.14, 0.48] | 237/237 | Full | 45% (40/89) | 16% (19/122) | sheet-guard@9990d5c |
| sheet-guard, geometry only [tuned: thresholds set on v0 patches] | tuned | 22% (47/213) | [17%, 28%] | 0.49 | [0.23, 0.83] | 237/237 | Full | 40% (36/89) | 9% (11/122) | sheet-guard@9990d5c |
| tifxyz-doctor (any cue) | default | 12% (25/213) | [8%, 17%] | 0.43 | [0.15, 0.84] | 237/237 | Full | 26% (23/89) | 2% (2/122) | tifxyz-doctor@5ca0444 |
| tifxyz-doctor (coherent-normal-step) | default | 11% (24/213) | [8%, 16%] | 0.43 | [0.14, 0.83] | 237/237 | Full | 25% (22/89) | 2% (2/122) | tifxyz-doctor@5ca0444 |
| windcheck [author-intended: patch mode, no cell floor] | author-intended | 0% (1/213) | [0%, 3%] | 0.00 | [0.00, 0.00] | 237/237 | Full | 1% (1/89) | 0% (0/122) | windcheck@2b0fb2f |
| seamcheck [secondary, added after freeze] | author-intended | 0% (0/213) | [0%, 2%] | 0.00 | [0.00, 0.00] | 236/237 | Full | 0% (0/89) | 0% (0/122) | seamcheck@6d6bc2d |
| windcheck | default | 0% (0/213) | [0%, 2%] | 0.00 | [0.00, 0.00] | 28/237 | Limited scope | 0% (0/89) | 0% (0/122) | windcheck@2b0fb2f |
| windaudit | default | 0% (0/213) | [0%, 2%] | 0.00 | [0.00, 0.00] | 31/237 | Limited scope | 0% (0/89) | 0% (0/122) | windaudit@aba5633 |
| #1621-style annotation check | default | 0% (0/213) | [0%, 2%] | 0.00 | [0.00, 0.00] | 13/237 | Limited scope | 0% (0/89) | 0% (0/122) | ours (annot.check_1621) |
| windaudit [author-intended: attachment 0.45 D] | author-intended | 0% (0/213) | [0%, 2%] | 0.04 | [0.00, 0.10] | 48/237 | Limited scope | 0% (0/89) | 0% (0/122) | windaudit@aba5633 |

Coverage matters: a detector with few patches with a verdict is limited in scope here, not wrong -- it's flagged **Limited scope** (fewer than half the patches got a verdict) and sorted after full-coverage detectors at the same recall, so a 0% false-alarm rate on a sliver of the corpus doesn't rank above a detector that covered it all. Every row is reproducible with `python -m tools.switchbench_kit score` on the same inputs.
