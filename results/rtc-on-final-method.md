# rtc-on-final-method: results

Merged final method D (`wt-wsp/outputs/cfpo/models/t3_d`, built by plans/official-replan-50.md Step 1) on corallab4 (RTX 3090), the first 100 scenes of `dagger/jobs/test3_seeds_200.json` (200 episodes per arm), torch seed 0, n=10, evaluated from wt-rtc at 20b96dd (`tools/run_eval.py`, `tools/boundary_jerk.py`). RTC: W=1, `inference_delay=0`. Run folders: `eval_runs/rtc-on-final-method/2026-12-05_072631` (control) and `2026-12-05_073216` (W=1). SR intervals are Wilson (boundary_jerk); accuracy intervals are 95% scene bootstraps (2000 resamples, the same scenes for both arms). Neither arm is LOW-SAMPLE (118 and 133 single presses). Completion time is simulated time.

Table R1 (roughness, ratio and completion time: medians over each arm's solved episodes; the n=25 row is plans/official-replan-50.md's D run, reported without a bar)

| n | W | SR [95% CI] | right / wrong / both / none | colour accuracy [95% CI] | boundary | interior | overall | boundary/interior | completion time s |
|---|---|---|---|---|---|---|---|---|---|
| 10 | 0 | 0.655 [0.587, 0.717] | 118 / 0 / 22 / 60 | 1.000 [1.000, 1.000] | 0.0320 | 0.0063 | 0.0115 | 4.53 | 6.20 |
| 10 | 1 | 0.720 [0.654, 0.778] | 132 / 1 / 23 / 44 | 0.992 [0.976, 1.000] | 0.0189 | 0.0058 | 0.0084 | 3.07 | 7.32 |
| 25 | 0 (reference) | 0.840 [0.783, 0.884] | 153 / 1 / 27 / 19 | 0.994 [0.979, 1.000] | 0.0378 | 0.0057 | 0.0086 | 5.63 | 6.10 |

Table R2 (RTC against its control on the episodes both solve; p from the Wilcoxon signed-rank test)

| pair | roughness change | p | pairs | boundary/interior ctrl -> RTC | SR diff [95% CI] | accuracy diff [95% CI] | abs(a) ratio | time change | criteria met |
|---|---|---|---|---|---|---|---|---|---|
| D n=10, W=1 vs control | -40.5% | 7.8e-15 | 103 | 4.71 -> 3.34 | +0.065 [-0.020, +0.150] | -0.008 [-0.024, +0.000] | 0.96 | +14.8% | no: time <= +5% |

Table R3 (the same paired numbers, side by side with the seed-1001 baseline's confirmation from results/rtc-guidance-sweep.md Table R3)

| model | roughness change | p | pairs | boundary/interior ctrl -> RTC | SR diff [95% CI] | accuracy diff [95% CI] | abs(a) ratio | time change | criteria met |
|---|---|---|---|---|---|---|---|---|---|
| D (t3_d) | -40.5% | 7.8e-15 | 103 | 4.71 -> 3.34 | +0.065 [-0.020, +0.150] | -0.008 [-0.024, +0.000] | 0.96 | +14.8% | no: time <= +5% |
| seed-1001 baseline | -35.9% | 5.5e-11 | 78 | 4.99 -> 3.67 | +0.015 [-0.045, +0.075] | +0.017 [-0.049, +0.081] (computed here*) | 0.98 | +0.0% | yes |

*The sweep's results do not report accuracy; this row's accuracy difference is computed with this plan's method from the sweep's run folders `2026-12-05_041914` and `2026-12-05_044041` (counts 59/120 and 56/110, as in its table).

Verdict: PARTIAL. Sanity holds (D's control at n=10: SR 0.655 >= 0.60, accuracy 1.000 >= 0.90); roughness -40.5% (p 7.8e-15), ratio lower, abs(a) 0.96, SR +0.065 and accuracy -0.008 all meet the bar; the one failed criterion is median completion time, +14.8% (> +5%).

Without a bar: 10-step replanning costs D SR against its n=25 run (0.655 control and 0.720 with RTC, against 0.840) at equal colour accuracy (1.000, 0.992, 0.994); with RTC its overall roughness matches n=25 (paired medians over the 124 episodes both solve: 0.0082 against 0.0084).

On the final method the setting smooths chunk switches at least as well as on the baseline (-40.5% against -35.9%) without costing success or colour accuracy, but solved episodes take 14.8% longer, so the report can present it as a smoothing option with that time cost rather than as a free improvement. It should not be recommended as the final policy's setting: the submission runs at the official 50-step replanning, where RTC has no overlap to guide, and even with RTC D at n=10 (SR 0.720) stays below plain D at n=25 (0.840).
