# official-replan-50: results

Task 3, the first 100 scenes of `dagger/jobs/test3_seeds_200.json` (200 episodes per run), torch seed 0, corallab4 (RTX 3090) at commit f40d692. Merged models: `t3_p` merged on the merged `t3_b0`, `t3_d` on the merged `t3_p` (the calls of `cfpo/share.sh`). Intervals are 95% scene-bootstrap intervals (2000 resamples of the 100 scenes; one resample matrix for all runs, so differences are paired). No run is LOW-SAMPLE (fewest single presses: 94, B0 at 50).

Table R1

| model | n | merged or unmerged | SR [95% CI] | right / wrong / both / none | accuracy [95% CI] | reused or new |
|---|---|---|---|---|---|---|
| B0 (t3_b0) | 25 | merged | 0.520 [0.46, 0.58] | 67 / 53 / 57 / 23 | 0.558 [0.51, 0.61] | reused (weight-space/2026-12-05_015318) |
| B0 (t3_b0) | 50 | merged | 0.395 [0.33, 0.47] | 48 / 46 / 48 / 58 | 0.511 [0.44, 0.58] | new (official-replan-50/2026-12-05_063610) |
| P (t3_p) | 25 | unmerged | 0.685 [0.61, 0.75] | 128 / 4 / 28 / 40 | 0.970 [0.94, 0.99] | reused (weight-space/2026-12-05_014433), not used in any difference |
| P (t3_p) | 25 | merged | 0.725 [0.65, 0.79] | 134 / 3 / 30 / 33 | 0.978 [0.95, 1.00] | new (official-replan-50/2026-12-05_071129) |
| P (t3_p) | 50 | merged | 0.545 [0.47, 0.61] | 113 / 6 / 29 / 52 | 0.950 [0.91, 0.98] | new (official-replan-50/2026-12-05_064311) |
| D (t3_d) | 25 | merged | 0.840 [0.79, 0.89] | 153 / 1 / 27 / 19 | 0.994 [0.98, 1.00] | new (official-replan-50/2026-12-05_070444) |
| D (t3_d) | 50 | merged | 0.650 [0.57, 0.72] | 119 / 1 / 31 / 49 | 0.992 [0.97, 1.00] | new (official-replan-50/2026-12-05_065859) |

Table R2 (merged runs only, paired intervals)

| comparison | SR difference [95% CI] | accuracy difference [95% CI] | none count change |
|---|---|---|---|
| D - B0 at 25 | +0.320 [0.24, 0.39] | +0.435 [0.38, 0.48] | -4 |
| D - B0 at 50 | +0.255 [0.16, 0.35] | +0.481 [0.41, 0.56] | -9 |
| B0: 50 - 25 | -0.125 [-0.21, -0.05] | -0.048 [-0.14, 0.04] | +35 |
| P: 50 - 25 | -0.180 [-0.27, -0.10] | -0.029 [-0.08, 0.02] | +19 |
| D: 50 - 25 | -0.190 [-0.28, -0.10] | -0.002 [-0.02, 0.02] | +30 |

Verdict: PASS. Sanity holds (D at 25: SR 0.840 >= 0.70, accuracy 0.994 >= 0.90); at 50, D - B0 SR is +0.255 [0.16, 0.35] (>= 0.15, interval excludes 0) and D's accuracy is 0.992 (>= 0.90).

The submission must use 50, the harness setting, and D keeps both its colour accuracy (0.992) and most of its SR gain over B0 there (+0.255 against +0.320 at 25), although every model loses 0.125 to 0.190 SR from 25 to 50, mostly as more "none" episodes. The final report should state its Task 3 headline numbers at 50 (D 0.650 against B0 0.395) and present the 25-step numbers as the development setting, with this pair of runs showing that the ranking and the colour fix carry over.
