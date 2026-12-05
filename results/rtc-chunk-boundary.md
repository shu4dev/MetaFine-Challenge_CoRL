# Results: real-time chunking at inference, chunk-boundary jerk (plans/rtc-chunk-boundary.md)

Merged seed-1001 pi0 LoRA, T3 dev seeds (100 scenes x red/blue = 200 episodes per arm), torch seed 0, corallab4 RTX 3090, code 22fc725, RTC with `inference_delay=0`, `max_guidance_weight=10`, LINEAR schedule, `execution_horizon=n`. Runs: `eval_runs/rtc-chunk-boundary/2026-12-04_{221153,222341,223907,225909}` (n=25 control, n=25 RTC, n=10 control, n=10 RTC). Analysis: `python tools/boundary_jerk.py <the four folders>`.

**Table R1.** Roughness = mean over the 7 arm dims of |a[t+1] - 2a[t] + a[t-1]|. Roughness, ratio, LDLJ, SPARC and time are over each arm's solved episodes; cells give mean / median [IQR]; LDLJ and SPARC are medians.

| arm | SR [95% CI] | right / wrong / both / none | boundary | interior | overall | rebound | boundary/interior | LDLJ | SPARC | completion time s |
|---|---|---|---|---|---|---|---|---|---|---|
| n=25, control | 0.600 [0.531, 0.665] | 54 / 59 / 72 / 15 | 0.0495 / 0.0491 [0.0306, 0.0656] | 0.0098 / 0.0094 [0.0054, 0.0125] | 0.0125 / 0.0119 [0.0082, 0.0153] | 0.0094 / 0.0057 [0.0040, 0.0095] | 6.15 / 5.63 [3.56, 7.78] | -10.40 | -1.76 | 5.09 / 4.50 [4.20, 5.06] |
| n=25, RTC | 0.290 [0.232, 0.356] | 31 / 38 / 32 / 99 | 0.0066 / 0.0046 [0.0028, 0.0065] | 0.0096 / 0.0092 [0.0048, 0.0134] | 0.0093 / 0.0090 [0.0047, 0.0125] | 0.0076 / 0.0033 [0.0024, 0.0056] | 0.74 / 0.58 [0.33, 0.76] | -10.07 | -1.75 | 4.36 / 4.25 [4.10, 4.45] |
| n=10, control | 0.545 [0.476, 0.613] | 60 / 58 / 54 / 28 | 0.0411 / 0.0396 [0.0288, 0.0536] | 0.0105 / 0.0092 [0.0053, 0.0144] | 0.0166 / 0.0165 [0.0111, 0.0199] | 0.0126 / 0.0075 [0.0049, 0.0174] | 4.96 / 4.51 [2.96, 6.47] | -10.44 | -1.79 | 4.97 / 4.55 [4.15, 5.30] |
| n=10, RTC | 0.450 [0.383, 0.519] | 49 / 34 / 57 / 60 | 0.0109 / 0.0062 [0.0046, 0.0164] | 0.0089 / 0.0072 [0.0050, 0.0122] | 0.0095 / 0.0089 [0.0053, 0.0126] | 0.0105 / 0.0057 [0.0040, 0.0113] | 1.39 / 0.99 [0.55, 1.85] | -10.10 | -1.75 | 4.77 / 4.45 [4.20, 4.65] |

**Table R2.** RTC vs control on episodes both arms solve (no pair had T <= n). Boundary change and ratios use the paired medians; Wilcoxon signed-rank; SR difference over all 200 episodes with a 95% scene bootstrap (2000 resamples).

| pair | boundary median ctrl -> RTC | change (paired medians) | change (means) | Wilcoxon p | paired episodes | boundary/interior ctrl -> RTC | SR diff [95% CI] | boundary mean abs(a) RTC / ctrl | completion time change (median) |
|---|---|---|---|---|---|---|---|---|---|
| n=25 | 0.0417 -> 0.0042 | -89.9% | -87.2% | 5.7e-14 | 45 | 5.70 -> 0.50 | -0.310 [-0.390, -0.230] | 1.06 | -3.4% |
| n=10 | 0.0396 -> 0.0061 | -84.6% | -72.9% | 2.5e-10 | 55 | 4.68 -> 0.91 | -0.095 [-0.185, +0.000] | 1.03 | -4.3% |

No bar: n=10 with RTC does not beat the n=25 control on both measures. SR is 0.450 vs 0.600. Overall roughness is lower, 0.0092 vs 0.0111 (paired medians, 69 episodes both solve).

**Verdict (n=25): INCONCLUSIVE.** The sanity check failed: the n=25 control gave SR 0.600, outside 0.535 +- 0.05. Against the Nov 3 L40S reference, 92 episodes succeeded in both runs, 28 succeeded only here and 15 only on Nov 3; 56 of 200 episodes matched in length and outcome. On the criteria alone, the result is FAIL. The only failed condition is "SR not lower by more than 0.07": the drop was -0.310. Boundary roughness fell 89.9% (p 5.7e-14), the boundary/interior ratio fell, boundary |a| was 106% of control, and completion time changed by -3.4%.

Training-time follow-up. RTC at inference (delay 0, guidance 10) almost removes the chunk-switch spike in solved episodes (boundary/interior roughness 5.7 -> 0.5). However, it roughly halves success at n=25, and failures shift to "none" (99 vs 15), so the guidance often holds the arm short of either switch. Training-time prefix conditioning is worth a follow-up only if it keeps that smoothing without the loss in success. Inference-time RTC at these settings is not usable as is.
