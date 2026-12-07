# Task 1 (grasp the cap or the body of the bottle)

Final model **DH-T1** (decided 2026-12-06). Same pipeline as T3, retrained on Task 1's data. No look demos (the base
camera separates the two parts), aim correction from 251 displaced cap grasps, hinge thresholds from the provided
demos. Replanning every 25 actions.

## Scoring

- Official SR counts a cap instruction as solved only if the gripper closes on the cap.
- **R2** also counts a closed grasp on the bottle neck within 4 cm below the cap as a cap grasp (same rule for every
  model). The report uses R2 for Task 1. R2 was defined after the official results were seen, so both are given.
- R2 replays the recorded actions of failed cap episodes in the simulator (`research/work/t1/rescore/rescore.py`).
  Replays are not bit-exact across machines. Re-replaying about 1,000 episodes on another CPU changed 12% of their R2
  outcomes, and pooled rates moved by at most 0.008.

## 1. Stages on test2 (200 held-out scenes x cap / body, 3 evaluation seeds, 1200 episodes per model)

Source `rescore/r2_ci.txt` and `rescore/report.txt` (scene-bootstrap CIs).

| Model | Official SR | R2 SR [95% CI] | R2 cap | Body |
| --- | --- | --- | --- | --- |
| B0-T1 | 0.363 | 0.471 [0.438, 0.504] | 0.635 | 0.307 |
| P-T1 | 0.336 | 0.461 [0.430, 0.492] | 0.645 | 0.277 |
| D-T1 | 0.427 | 0.594 [0.566, 0.622] | 0.857 | 0.332 |
| **DH-T1** | 0.393 | **0.579 [0.553, 0.605]** | **0.855** | 0.303 |

| Pair (paired, scene bootstrap) | Official | R2 all | R2 cap |
| --- | --- | --- | --- |
| DH-T1 - B0-T1 | +0.030 [-0.010, +0.070] | **+0.108 [+0.072, +0.144]** | +0.220 [+0.170, +0.270] |
| D-T1 - B0-T1 | +0.063 [+0.022, +0.102] | +0.123 [+0.088, +0.158] | +0.222 [+0.175, +0.268] |
| DH-T1 - D-T1 | -0.033 [-0.070, +0.004] | -0.015 [-0.044, +0.015] | -0.002 [-0.038, +0.035] |

Most of the difference between official SR and R2 is neck grasps. The gain over B0-T1 comes from the aim-correction
stage (D-T1 - P-T1 R2 +0.133 [+0.099, +0.167]). On T1 the baseline already goes to the instructed part, so the
preference stage has no choice deficit to fix.

## 2. Pre-registered DH-T1 claims vs D-T1 (test2, `research/work/dh_t1/PLAN.md`)

Source `reports/test2_vs_d/summary.md`.

| Claim | Result | Holds |
| --- | --- | --- |
| SR non-inferior (CI lower bound >= -0.05) | official -0.033 [-0.070, +0.005], R2 -0.015 [-0.044, +0.015] | official no, R2 yes |
| approach jerk at least 20% lower | 15% lower (LDLJ -11.14 vs -11.30, p = 0.31) | no |
| time at most 5% longer | 4.70 vs 4.85 s | yes |

## 3. Smoothness over the whole motion (test2)

Source `reports/nolook_t1.txt`. T1 has no deliberate stop, so nothing is removed.

| Pair | Units | LDLJ | Jerk change | Roughness | Moving time |
| --- | --- | --- | --- | --- | --- |
| DH-T1 vs B0-T1 | 202 | -11.30 vs -10.76 (p = 4e-6) | 68% higher | 0.0240 vs 0.0275 (p = 0.87) | 4.45 vs 4.04 s |
| DH-T1 vs D-T1 | 235 | -11.24 vs -11.39 (p = 0.62) | no difference | 0.0228 vs 0.0232 (p = 0.2) | 4.35 vs 4.43 s |

D-T1 and DH-T1 stop about twice per successful cap approach to re-aim (B0-T1 never does). The extra jerk is this
corrective sub-movement near the cap, not rough actions, so the hinge on action roughness barely sees it
(`research/work/integration/RESULTS.md`, "Where D-T1's extra approach jerk comes from").

## 4. Replication on test3 (200 fresh scenes, 3 evaluation seeds)

Source `rescore/report.txt` and `reports/test3_vs_b0_exploratory_dh2/summary.md`.

| Pair | Official | R2 |
| --- | --- | --- |
| D-T1 - B0-T1 | +0.075 [+0.037, +0.114] | +0.110 [+0.072, +0.148] |

The aim-correction gain over B0-T1 reproduces on fresh scenes. DH-T1 itself was not run on test3.

## 5. Exploratory probes after the DH-T1 result (not pre-registered as model changes, all kept DH-T1 as final)

| Probe | Set | R2 SR vs reference | Approach jerk vs reference | Reading |
| --- | --- | --- | --- | --- |
| DH2-T1, hinge on the speed dip, on the BC and aim passes | test3 | 0.573 vs D-T1 0.590, -0.017 [-0.048, +0.014] | 9% lower | pre-registered claims failed (official SR -0.052) |
| D-T1 executing 50 actions per chunk | test3 | 0.389 vs 0.590, -0.201 [-0.237, -0.165] | 23% lower | fewer replans remove the gain and the jerk together |
| DH-T1 with chunk-seam blending (first 10 actions of each chunk mixed with the old chunk) | test2 | 0.561 vs DH-T1 0.579, -0.018 [-0.051, +0.014] | 34% lower | rule (lower bound >= -0.05 and jerk >= 20% lower) missed by 0.001 |

Summaries in `reports/exploratory/` and `reports/test3_vs_b0_exploratory_dh2/`. Plans and results in
`research/work/{dh2_t1,t1_nas50,t1_blend}/PLAN.md`. The three probes agree that on T1 the success gain and the jerk
come from the same corrective replanning near the cap. Blending at the chunk seam is the only change that lowered the
jerk by a third without a clear R2 loss.

## Figures

`rollout_t1.png` shows one held-out scene ("Grasp the cap of the bottle"). DH-T1 grasps the cap, B0-T1 misses.
