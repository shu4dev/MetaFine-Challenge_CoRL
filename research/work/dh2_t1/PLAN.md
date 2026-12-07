# DH2-T1: D-T1 + a speed-dip hinge on the approach, BC and aim-correction passes

Written 2026-12-05 ~23:30, after DH-T1's verdict and diagnosis and before any DH2-T1 training or evaluation.
Name DH2-T1 is provisional (research/NAMES.md after the user agrees). One attempt only (deadline 12/7).

## Why
DH-T1 (research/work/dh_t1/PLAN.md) failed: its 10-action roughness hinge does not see what makes D-T1's approach
jerky. research/work/integration/RESULTS.md: D-T1's extra jerk is on cap only, near the cap: a sideways re-aim
(detour > 0.1 in 60% of cap approaches vs 13% for B0-T1) and stops (2 per successful cap approach; the demos never stop),
learned from the cap aim-correction chunks, whose BC pass the DH-T1 hinge did not touch. 20% of D-T1's stops start
exactly at a 25-step chunk boundary, which no within-chunk hinge can see (not addressed here; reported).

## Model
- D-T1's training run (start P-T1 `outputs/t1_p/checkpoints/010000`, cap aim pairs `research/work/t1/aim/pairs.json`,
  2k steps, seed 2000, every PREF_* flag as in research/work/dh_t1/run.sh) with:
  1. prior `research/work/dh2_t1/priors/t1_dip_s0.npz` (dip.py, kind hinge_dip): 25-action windows, features
     dip (speed valley depth) and detour (1 - |net joint move| / joint path), thresholds from the T1 demos' approach
     windows (stage 0), coverage 0.9, scale floor 0.02, other stages off;
  2. the hinge on the BC batch (approach windows, as DH-T1) AND on the aim-correction BC pass (windows that end at or
     before the target chunk's first close), train_dh2.py;
  3. lambda 0.045 on both, PRIOR_TMAX 1. Rule: match DH-T3's strength on its model's own rollouts,
     lambda x (mean approach penalty of the D model's held-out rollouts): DH-T3 0.2 x 0.233 = 0.047 (precheck of
     research/work/dh_t1), here 0.047 / 1.037 (D-T1 test2 cap, precheck.txt) = 0.045. Not tuned.
- Output `outputs/t1_dh2`.

## Pre-check (CPU, done, precheck.txt)
Mean penalty / share penalised, approach windows: held-out demos cap 0.010 / 0.078, body 0.021 / 0.072; B0-T1 test2
cap 0.67 / 0.26; D-T1 test2 cap 1.04 / 0.39; body B0-T1 0.48 / 0.17, D-T1 0.54 / 0.16. The dip hinge separates D-T1
from B0-T1 on cap (+56% mean penalty) and not on body, where nothing changed (DH-T1's hinge: +15%). The aim chunks
themselves score 0.39 / 0.38 (detour by design), so the aim hinge pulls against part of the corrective target:
an SR loss is the main risk.

## Evaluation
- Fresh held-out set test3: `research/work/dh2_t1/test3_seeds.json` (200 scenes, planner-solvable for cap and body,
  disjoint from the demos, dev, test and test2), seeds3.py.
- Dev check: dev seeds, torch seed 0. Guard only: dev SR < 0.30 (D-T1 0.455) = broken, test3 not reported.
- Test: DH2-T1, D-T1 and B0-T1 on test3, torch seeds 0, 1, 2, `--n-action-steps 25`. B0-T1 and D-T1 there decide
  nothing about them.
- Tables: `final_study/compare.py --ref d_t1 --time-tol 0.05` (and `--time-tol 0`), default `ldlj_approach`.
  Stops are scored (research/work/integration/PAUSE_RULE.md: T1 demos never stop, so no stop is intentional).

## Claims (as DH-T1, reference D-T1 on test3)
1. SR non-inferior: dSR CI lower bound >= -0.05.
2. Approach jerk down >= 20% (compare.py jerk reduction, approach).
3. Median time up <= 5%.
PASS if all three hold, else FAIL naming the failing claims. Also reported, no verdict: dSR vs B0-T1, cap / body SR,
cap detour share and stops (integration/t1_jerk_source.py, t1_nostop.py measures), whole-episode LDLJ / SPARC.
If PASS, DH2-T1 is T1's combined (RQ1 + RQ2) model. D-T1 stays T1's RQ1 model either way.

## Prediction (before any run)
P(PASS) ~ 0.3. Most likely failure: SR (the aim hinge fights the corrective detour). Second: jerk < 20% (the chunk-
boundary stops remain).

## Result (2026-12-06 08:40, after all runs; rules above unchanged)
Dev guard passed (DH2-T1 dev SR 0.360 >= 0.30). test3, 3 torch seeds, 1200 episodes per model
(reports/test3_tol0.05/summary.md; tol 0 gives the same table).

| claim | result | holds |
| --- | --- | --- |
| 1. dSR vs D-T1, CI lower >= -0.05 | 0.379 vs 0.431, -0.052 [-0.089, -0.016], p = 0.007 | no |
| 2. approach jerk down >= 20% | LDLJ -11.09 vs -11.18 on 229 units, 9% | no |
| 3. median time up <= 5% | 4.70 vs 4.72 s | yes |

**FAIL (claims 1 and 2).** D-T1 stays T1's model for RQ1 and RQ2. The prediction (SR fails first) held.

Also reported, no verdict:
- vs B0-T1 (reports/test3_vsB0): SR +0.023 [-0.017, +0.064], p = 0.28. Approach jerk is 2.6 times B0-T1's (LDLJ -11.08
  vs -10.14).
- By instruction: cap SR B0-T1 0.402, D-T1 0.543, DH2-T1 0.428; body SR 0.310, 0.318, 0.330. The loss is all on cap,
  where D-T1's gain came from.
- Cap motion (diag_test3.txt): approaches with detour > 0.1 near the close are B0-T1 14.5%, D-T1 57.5%, DH2-T1 54.3%.
  Stops per successful cap approach are 0.50, 1.91 and 1.67. The hinge took most of the aim correction's SR gain and
  removed little of the detour and the stops that cause the jerk. The corrective re-aim and its jerk seem to come
  together, so a hinge on the training chunks trades one for the other.
- D-T1 and B0-T1 on test3 reproduce test2: D-T1 0.431 vs B0-T1 0.356 (+0.075 [+0.038, +0.113], p = 0.0001), and
  D-T1's approach jerk is about 3.4 times B0-T1's (LDLJ -11.16 vs -9.93).

## R2 re-scoring (2026-12-06 17:40, after the verdict; T1 is reported with R2 from 12/6, research/NAMES.md)
research/work/t1/rescore/report.txt. R2 counts a neck grasp within 4 cm below the cap as cap.
- SR R2: B0-T1 0.480, D-T1 0.590, DH2-T1 0.573. DH2-T1 - D-T1 -0.017 [-0.048, +0.014] (cap -0.045 [-0.083, -0.005]),
  DH2-T1 - B0-T1 +0.093 [+0.055, +0.132]. With R2 claim 1 would hold; claim 2 (jerk -9%) still does not.
- D-T1 - B0-T1 on test3 with R2: +0.110 [+0.072, +0.148] (cap +0.212).
