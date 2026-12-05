# rtc-on-final-method-n25: results

Merged final method D (`wt-wsp/outputs/cfpo/models/t3_d`) on corallab4 (RTX 3090), the first 100 scenes of `dagger/jobs/test3_seeds_200.json` (200 episodes per arm), torch seed 0, n=25. The RTC arm (W=1, `inference_delay=0`) ran from wt-rtc at 20b96dd: `eval_runs/rtc-on-final-method/2026-12-05_081201`. The control is plans/official-replan-50.md's D run at 25 (`wt-wsp/eval_runs/official-replan-50/2026-12-05_070444`), reused after the Step 2 check: between f40d692 and 20b96dd only `tools/run_eval.py` differs, and only in code that runs under `--rtc`; the control's config.yaml and seeds.json are identical to wt-rtc's. SR intervals are Wilson; accuracy intervals are 95% scene bootstraps (2000 resamples, the same scenes for both arms). No arm is LOW-SAMPLE. Completion time is simulated time. The n=25, W=1 setting passed the seed-1001 dev sweep (-39.5% roughness, SR -0.045) but was never rerun on test3, so Table R2 has no seed-1001 n=25 test3 row.

Table R1 (roughness, ratio and completion time: medians over each arm's solved episodes)

| n | W | SR [95% CI] | right / wrong / both / none | colour accuracy [95% CI] | boundary | interior | overall | boundary/interior | completion time s |
|---|---|---|---|---|---|---|---|---|---|
| 25 | 0 (control, reused from official-replan-50) | 0.840 [0.783, 0.884] | 153 / 1 / 27 / 19 | 0.994 [0.979, 1.000] | 0.0378 | 0.0057 | 0.0086 | 5.63 | 6.10 |
| 25 | 1 | 0.645 [0.577, 0.708] | 127 / 2 / 28 / 43 | 0.984 [0.961, 1.000] | 0.0220 | 0.0049 | 0.0062 | 3.51 | 6.20 |
| 10 | 0 (reused, parent) | 0.655 [0.587, 0.717] | 118 / 0 / 22 / 60 | 1.000 [1.000, 1.000] | 0.0320 | 0.0063 | 0.0115 | 4.53 | 6.20 |
| 10 | 1 (reused, parent) | 0.720 [0.654, 0.778] | 132 / 1 / 23 / 44 | 0.992 [0.976, 1.000] | 0.0189 | 0.0058 | 0.0084 | 3.07 | 7.32 |

Table R2 (RTC against its same-n control on the episodes both solve; p from the Wilcoxon signed-rank test)

| pair | roughness change | p | pairs | boundary/interior ctrl -> RTC | SR diff [95% CI] | accuracy diff [95% CI] | abs(a) ratio | time change | criteria met |
|---|---|---|---|---|---|---|---|---|---|
| n=25, W=1 vs n=25 control | -42.5% | 3.5e-15 | 114 | 5.56 -> 3.48 | -0.195 [-0.265, -0.120] | -0.009 [-0.034, +0.013] | 0.90 | +1.6% | no: SR drop <= 0.07 |
| n=10, W=1 vs n=10 control (parent) | -40.5% | 7.8e-15 | 103 | 4.71 -> 3.34 | +0.065 [-0.020, +0.150] | -0.008 [-0.024, +0.000] | 0.96 | +14.8% | no: time <= +5% |

Verdict: FAIL. Roughness -42.5% (p 3.5e-15), ratio lower, abs(a) 0.90, time +1.6% and accuracy -0.009 meet the bar, but SR falls by 0.195 [-0.265, -0.120], past the 0.07 of PASS and the 0.12 of PARTIAL (control sanity: SR 0.840, accuracy 0.994).

Without a bar: at n=25, RTC gives the lowest overall roughness of the four arms (0.0062) but also the lowest SR (0.645, with 43 none episodes against the control's 19); at n=10 it gives SR 0.720 and overall roughness 0.0084 at 14.8% longer completion; colour accuracy stays between 0.984 and 1.000 in every arm.

The report should not recommend RTC at W=1 with 25-step replanning for D: it removes 42.5% of the chunk-switch roughness but costs 0.195 SR, almost entirely as extra stalled ("none") episodes. If RTC is recommended at all it is at n=10 (the only setting that met the smoothness and success criteria on D, at a 14.8% time cost), while plain D at n=25 (SR 0.840) remains D's best-performing setting and the submission's official 50-step replanning leaves RTC no overlap to guide.
