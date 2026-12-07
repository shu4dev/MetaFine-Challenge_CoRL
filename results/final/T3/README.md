# Task 3 (toggle the red or the blue switch)

Final model **DH-T3**. Two instructions per scene (red, blue), replanning every 25 actions. SR is the official
success rate, which also counts pressing both sliders. Accuracy is the share of single-press episodes that press the
instructed slider (0.5 is chance).

## 1. Stages on held-out set B (test3, 200 scenes, 400 episodes per run)

As in the report (source `cfpo/README.md`). P-T3 and D155-T3 pool two training seeds and three evaluation seeds,
B0-T3 three evaluation seeds.

| Model | SR | Single press, success | Wrong only | Both | None | Accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| B0-T3 | 0.532 | 0.247 | 0.278 | 0.285 | 0.128 | 0.52 |
| Keypoint hint (reference, a color detector gives the slider position) | 0.672 | 0.391 | | | | 0.85 |
| P-T3 | 0.700 | 0.538 | | | | 0.97 |
| P-T3 + 2k steps without correction data (control) | 0.683 | 0.552 | | | | 0.98 |
| D155-T3 | 0.806 | 0.651 | 0.009 | 0.155 | 0.094 | 0.99 |

D155-T3 vs the control +0.123 [+0.090, +0.156]. Training seed 2000 alone, 3 evaluation seeds:
`reports/setB_test3_vs_b0/summary.md` (B0-T3 0.532, P-T3 0.706, D155-T3 0.821). The right-only column of
`compare.py` uses its own outcome split and is not the "single press, success" column above.

## 2. D-T3 and DH-T3 on test4 (200 more held-out scenes, 3 evaluation seeds, 1200 episodes per model)

Source `reports/test4_vs_d/summary.md` (reference D-T3) and `reports/test4_vs_b0/summary.md`.

| Model | SR [95% CI] | dSR vs D-T3 | Approach jerk vs D-T3 | Time vs D-T3 |
| --- | --- | --- | --- | --- |
| B0-T3 | 0.547 [0.511, 0.583] | -0.308 [-0.348, -0.268] | | |
| D155-T3 | 0.812 [0.779, 0.844] | -0.043 [-0.076, -0.013] | | |
| D-T3 | 0.856 [0.826, 0.885] | ref | ref | ref |
| DH-T3 | 0.838 [0.807, 0.867] | -0.018 [-0.047, +0.009] | 23% lower (p = 1.6e-19) | 6.43 vs 6.48 s |

D-T3 (983 correction chunks) vs D155-T3 (155 chunks) +0.043 [+0.012, +0.074].

## 3. Final test set (Jaemin's, 200 scenes, 2 evaluation seeds, 800 episodes per model)

Source Jaemin's `reports/lab/c38ha_test{,_vs_b0}` on the lab server (summarized in
`research/work/integration/RESULTS.md`). This is the pre-registered DH-T3 test.

| Model | SR | dSR | Approach jerk | Time |
| --- | --- | --- | --- | --- |
| B0-T3 | 0.550 | | | |
| D-T3 | 0.873 | +0.323 vs B0-T3 | | |
| **DH-T3** | **0.873** | +0.000 [-0.030, +0.030] vs D-T3, +0.323 [+0.281, +0.364] vs B0-T3 | 35% lower than D-T3 | 6.29 vs 6.25 s |
| Hinge on the whole episode (failed variant) | 0.830 | -0.043 [-0.074, -0.011] vs D-T3 | 12% lower | |

Right-only (only the instructed slider moved) DH-T3 0.785, D-T3 0.784. All three pre-registered claims of DH-T3 vs
D-T3 hold (SR non-inferior, approach jerk at least 20% lower, time at most 5% longer).

## 4. Smoothness over the whole motion without the look pause (test4)

Source `reports/nolook_t3.txt` (per episode `nolook_t3.csv`, script `research/work/figs/nolook.py`). The look pause is
the only stop removed, because the look demos make it on purpose. Everything else, including the descent and the
press, is scored.

| Pair | Units | LDLJ | Jerk change | Roughness | SPARC | Moving time |
| --- | --- | --- | --- | --- | --- | --- |
| DH-T3 vs D-T3 | 375 | -8.19 vs -8.29 (p = 0.011) | 10% lower | 0.0107 vs 0.0118 (p = 6e-23) | -2.08 vs -2.12 (p = 0.08) | 4.30 vs 4.35 s |
| DH-T3 vs B0-T3 | 287 | -8.15 vs -9.70 (p = 7e-41) | 76% lower | 0.0107 vs 0.0126 (p = 2e-23) | -2.07 vs -1.79 (B0 better) | 4.27 vs 3.73 s |
| D-T3 vs B0-T3 | 289 | -8.31 vs -9.70 (p = 6e-39) | 72% lower | 0.0118 vs 0.0128 | -2.13 vs -1.79 | 4.38 vs 3.73 s |

B0-T3 moves for less time because it neither pauses nor re-aims, which also gives it the better SPARC.

## Figures

`rollout_t3.png` shows one test4 scene. DH-T3 told red and told blue (top rows), B0-T3 told red (bottom row, presses
both sliders).
