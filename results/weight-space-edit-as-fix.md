# weight-space-edit-as-fix: results

Task 3 on corallab4 (RTX 3090) at commit f40d692, 200 episodes per run, n-action-steps 25, torch seed 0. Part A uses scenes 100 to 199 of `dagger/jobs/test3_seeds_200.json` (new file `dagger/jobs/test3_seeds_100_199.json`; none among the first 100), with B0 merged and P and `lang_vision` unmerged on the merged B0, exactly as in the parent. Part B uses the first 100 scenes and merged models: `t3_plv` = `lang_vision` merged on `t3_b0`, `t3_dlv` = the team's D adapter merged on `t3_plv`. Intervals are 95% scene-bootstrap intervals (2000 resamples; paired differences use the same resampled scenes in both runs). Collapse thresholds on the fresh scenes, from their B0: SR < 0.355 or none share > 0.290. No run is LOW-SAMPLE.

Table R1 (A)

| arm | scenes | SR | right / wrong / both / none | accuracy [95% CI] | gain [95% CI] | flags |
|---|---|---|---|---|---|---|
| B0 | 100-199 | 0.505 | 51 / 63 / 58 / 28 | 0.447 [0.39, 0.50] | 0 (by definition) | - |
| P | 100-199 | 0.720 | 130 / 5 / 34 / 31 | 0.963 [0.93, 0.99] | 1 (by definition) | - |
| lang_vision | 100-199 | 0.710 | 91 / 9 / 59 / 41 | 0.910 [0.85, 0.96] | 0.90 [0.79, 1.01] | - |
| B0 (reused) | 0-99 | 0.520 | 67 / 53 / 57 / 23 | 0.558 [0.51, 0.61] | 0 (by definition) | - |
| P (reused) | 0-99 | 0.685 | 128 / 4 / 28 / 40 | 0.970 [0.94, 0.99] | 1 (by definition) | - |
| lang_vision (reused) | 0-99 | 0.765 | 95 / 3 / 72 / 30 | 0.969 [0.93, 1.00] | 1.00 [0.89, 1.13] | - |

Table R2 (A): `lang_vision` - P

| scenes | SR difference [95% CI] | accuracy difference [95% CI] |
|---|---|---|
| 100-199 (fresh) | -0.010 [-0.100, +0.075] | -0.053 [-0.109, +0.003] |
| 0-199 (pooled; includes the scenes the edit was first seen on) | +0.035 [-0.025, +0.095] | -0.027 [-0.064, +0.008] |

Table R3 (B): scenes 0-99, merged models

| model | SR [95% CI] | right / wrong / both / none | accuracy [95% CI] |
|---|---|---|---|
| t3_dlv (D on the merged edit) | 0.615 [0.540, 0.685] | 103 / 3 / 44 / 50 | 0.972 [0.938, 1.000] |
| t3_plv (merged edit) | 0.705 [0.635, 0.770] | 94 / 0 / 62 / 44 | 1.000 [1.000, 1.000] |
| reference D at 25 (official-replan-50/2026-12-05_070444) | 0.840 [0.785, 0.890] | 153 / 1 / 27 / 19 | 0.994 [0.979, 1.000] |

| paired difference | SR difference [95% CI] | accuracy difference [95% CI] |
|---|---|---|
| t3_dlv - D | -0.225 [-0.300, -0.150] | -0.022 [-0.057, +0.008] |
| t3_dlv - t3_plv | -0.090 [-0.170, -0.015] | -0.028 [-0.062, +0.000] |
| t3_plv (merged) - lang_vision (unmerged, 2026-12-05_051948) | -0.060 [-0.135, +0.020] | +0.031 [+0.000, +0.068] |

A: CONFIRMED (not ADVANTAGE). Sanity holds (P accuracy 0.963 >= 0.85, P - B0 = 0.516 >= 0.25, 135 single presses); `lang_vision` has gain 0.90 [0.79, 1.01] (>= 0.8, not flagged) and SR 0.710 against P's 0.720 (lower by 0.010, within 0.05), but the paired SR difference -0.010 [-0.100, +0.075] is not above 0.

B: WORSE. Sanity holds (reference D at 25: SR 0.840, accuracy 0.994, plans/official-replan-50.md); `t3_dlv` - D is -0.225 [-0.300, -0.150] in SR (lower by more than 0.05) with accuracy -0.022 (within 0.03), not LOW-SAMPLE. This tests D as trained on full P plugged onto the edited model; D retrained on the edited model is not tested.

On fresh scenes the edit found by diagnosis does stand in for the trained P update on colour choice (gain 0.90, SR equal to P's), but the higher success it showed on the scenes it was found on did not replicate. It cannot replace P inside the final method without retraining D: D's aim correction adds 0.115 SR on top of merged P (0.725 to 0.840, plans/official-replan-50.md) but removes 0.090 on top of the merged edit (0.705 to 0.615), so the trained adapter does not transfer to the edited base.
