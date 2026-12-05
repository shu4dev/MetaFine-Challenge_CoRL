# Results: guidance-strength sweep for real-time chunking at inference (plans/rtc-guidance-sweep.md)

Merged seed-1001 pi0 LoRA on corallab4 (RTX 3090), torch seed 0. RTC uses `inference_delay=0`, a LINEAR schedule and `execution_horizon=n`. Code is tools/run_eval.py from 22fc725 and tools/boundary_jerk.py from 20b96dd.

- **Dev runs.** 100 dev scenes x red/blue (200 episodes per arm). Folders: `eval_runs/rtc-guidance-sweep/2026-12-04_{234615,234751}` and `2026-12-05_{002150,002414}` (n=10, W 0.5 / 1 / 2.5 / 5); `2026-12-05_{010457,010524,012359,012403}` (n=25, W 0.5 / 1 / 2.5 / 5). The runs went two at a time. From 00:03 to 00:44, an unidentified process also held 5 to 7 GB of GPU memory.
- **Controls and W=10.** These come from the parent: `eval_runs/rtc-chunk-boundary/2026-12-04_{221153,223907}` (controls) and `2026-12-04_{222341,225909}` (W=10).
- **Confirmation.** The first 100 scenes of `dagger/jobs/test3_seeds_200.json` (200 episodes), run one arm after the other. Folders: `eval_runs/rtc-guidance-sweep/2026-12-05_041914` (n=10 control, alone on the GPU) and `2026-12-05_044041` (n=10, W=1). The W=1 arm shared the GPU with another session's eval for its last 16 of 27 minutes.

**Table R1.** Each dev arm (W=0 is the control). Roughness = mean over the 7 arm dims of |a[t+1] - 2a[t] + a[t-1]|. Roughness, ratio and completion time are medians over each arm's solved episodes.

| n | W | SR [95% CI] | right / wrong / both / none | boundary | interior | overall | boundary/interior | completion time s |
|---|---|---|---|---|---|---|---|---|
| 25 | 0 | 0.600 [0.531, 0.665] | 54 / 59 / 72 / 15 | 0.0491 | 0.0094 | 0.0119 | 5.63 | 4.50 |
| 25 | 0.5 | 0.555 [0.486, 0.622] | 56 / 51 / 72 / 21 | 0.0387 | 0.0080 | 0.0109 | 4.77 | 4.65 |
| 25 | 1 | 0.555 [0.486, 0.622] | 55 / 50 / 69 / 26 | 0.0293 | 0.0064 | 0.0088 | 3.68 | 4.55 |
| 25 | 2.5 | 0.340 [0.278, 0.408] | 35 / 36 / 40 / 89 | 0.0079 | 0.0094 | 0.0090 | 0.97 | 4.30 |
| 25 | 5 | 0.340 [0.278, 0.408] | 33 / 21 / 41 / 105 | 0.0060 | 0.0101 | 0.0095 | 0.77 | 4.20 |
| 25 | 10 | 0.290 [0.232, 0.356] | 31 / 38 / 32 / 99 | 0.0046 | 0.0092 | 0.0090 | 0.58 | 4.25 |
| 10 | 0 | 0.545 [0.476, 0.613] | 60 / 58 / 54 / 28 | 0.0396 | 0.0092 | 0.0165 | 4.51 | 4.55 |
| 10 | 0.5 | 0.570 [0.501, 0.637] | 65 / 51 / 63 / 21 | 0.0317 | 0.0075 | 0.0126 | 3.98 | 4.78 |
| 10 | 1 | 0.580 [0.511, 0.646] | 62 / 54 / 65 / 19 | 0.0269 | 0.0084 | 0.0127 | 3.08 | 4.60 |
| 10 | 2.5 | 0.405 [0.339, 0.474] | 38 / 40 / 53 / 69 | 0.0113 | 0.0056 | 0.0069 | 1.87 | 4.50 |
| 10 | 5 | 0.415 [0.349, 0.484] | 35 / 32 / 58 / 75 | 0.0077 | 0.0065 | 0.0075 | 1.16 | 4.35 |
| 10 | 10 | 0.450 [0.383, 0.519] | 49 / 34 / 57 / 60 | 0.0062 | 0.0072 | 0.0089 | 0.99 | 4.45 |

**Table R2.** Each RTC arm against its same-n control, on the episodes both arms solve. "Roughness change" is the change in boundary roughness, from paired medians. p is from the Wilcoxon signed-rank test. The SR difference is over all 200 episodes, with a 95% scene bootstrap. |a| ratio is the boundary mean |a| of RTC over the control's. Time change is the change in median completion time.

| pair | roughness change | p | pairs | boundary/interior ctrl -> RTC | SR diff [95% CI] | abs(a) ratio | time change | criteria met |
|---|---|---|---|---|---|---|---|---|
| n=25, W=0.5 | -18.8% | 1.5e-05 | 88 | 5.48 -> 4.76 | -0.045 [-0.120, +0.020] | 0.93 | +3.3% | no: roughness >= 30% lower |
| n=25, W=1 | -39.5% | 2.9e-11 | 86 | 5.49 -> 3.71 | -0.045 [-0.120, +0.030] | 0.84 | +1.7% | yes |
| n=25, W=2.5 | -81.5% | 1.4e-14 | 47 | 5.70 -> 1.03 | -0.260 [-0.340, -0.180] | 0.93 | +0.0% | no: SR drop <= 0.07 |
| n=25, W=5 | -85.3% | 1.2e-09 | 52 | 5.71 -> 0.87 | -0.260 [-0.345, -0.180] | 0.92 | -3.4% | no: SR drop <= 0.07 |
| n=25, W=10 | -89.9% | 5.7e-14 | 45 | 5.70 -> 0.50 | -0.310 [-0.390, -0.230] | 1.06 | -3.4% | no: SR drop <= 0.07 |
| n=10, W=0.5 | -19.6% | 1.5e-06 | 87 | 4.46 -> 4.02 | +0.025 [-0.045, +0.095] | 0.96 | +4.3% | no: roughness >= 30% lower |
| n=10, W=1 | -31.0% | 9.9e-11 | 92 | 4.49 -> 3.01 | +0.035 [-0.025, +0.100] | 0.97 | +1.1% | yes |
| n=10, W=2.5 | -68.7% | 1.1e-10 | 61 | 4.68 -> 1.85 | -0.140 [-0.220, -0.065] | 0.99 | -1.1% | no: SR drop <= 0.07 |
| n=10, W=5 | -79.4% | 7.1e-11 | 57 | 5.36 -> 1.22 | -0.130 [-0.220, -0.040] | 1.07 | -5.5% | no: SR drop <= 0.07 |
| n=10, W=10 | -84.6% | 2.5e-10 | 55 | 4.68 -> 0.91 | -0.095 [-0.185, +0.000] | 1.03 | -4.3% | no: SR drop <= 0.07 |

Two arms meet every criterion. The candidate is n=10, W=1, because it has the highest SR difference (+0.035 against -0.045 for n=25, W=1).

Two results are reported without a bar. First, the dose-response: roughness falls steadily as W grows, but SR holds only up to W=1 and then drops sharply at W=2.5, at both n. Second, no n=10 RTC arm beats the n=25 control on both SR and overall roughness. For example, n=10 at W=1 has SR 0.580 against 0.600, and overall roughness 0.0127 against 0.0121 (86 episodes solved by both).

**Table R3.** Confirmation on the first 100 test3 scenes (200 episodes per arm). The columns are those of Tables R1 and R2.

| n | W | SR [95% CI] | right / wrong / both / none | boundary | interior | overall | boundary/interior | completion time s |
|---|---|---|---|---|---|---|---|---|
| 10 | 0 | 0.500 [0.431, 0.569] | 59 / 61 / 54 / 26 | 0.0377 | 0.0066 | 0.0138 | 4.82 | 4.65 |
| 10 | 1 | 0.515 [0.446, 0.583] | 56 / 54 / 58 / 32 | 0.0253 | 0.0057 | 0.0108 | 3.66 | 4.70 |

| pair | roughness change | p | pairs | boundary/interior ctrl -> RTC | SR diff [95% CI] | abs(a) ratio | time change | criteria met |
|---|---|---|---|---|---|---|---|---|
| n=10, W=1 | -35.9% | 5.5e-11 | 78 | 4.99 -> 3.67 | +0.015 [-0.045, +0.075] | 0.98 | +0.0% | yes |

**Verdict: PASS.** The dev candidate, n=10 with W=1, met every criterion again on 100 fresh scenes:
- Boundary roughness fell 35.9% (p 5.5e-11).
- The boundary/interior ratio fell from 4.99 to 3.67.
- Boundary |a| was 98% of the control's.
- SR rose by 0.015 [-0.045, +0.075] (0.515 against 0.500).
- Median completion time was unchanged (+0.0%).

At inference, RTC with W=1 removes only about a third of the chunk-switch spike (31 to 40% on dev, 36% on fresh scenes) at no cost in success. Every weight that removes most of the spike (W >= 2.5: 69 to 90%) costs 0.095 to 0.31 in SR, through episodes that stall ("none"). Training-time prefix conditioning is therefore still worth a follow-up, as the route to that larger reduction without the stall, and the n=10, W=1 inference arm is the baseline it has to beat.
