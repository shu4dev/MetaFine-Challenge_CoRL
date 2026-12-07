# DH-T1: D-T1 + approach-stage hinge (C38H-A's recipe on T1)

Written 2026-12-05 ~15:50, before any DH-T1 training or evaluation. Names follow research/NAMES.md.

## Model
- DH-T1 = D-T1's training run with one change: Jaemin's stage-wise hinge (final_study/train_cfpo_hinge.py) on the BC
  batch, approach stage only, lambda 0.2, PRIOR_TMAX 1. Start P-T1 (`outputs/t1_p/checkpoints/010000`), cap aim pairs
  (`research/work/t1/aim/pairs.json`, 251 train), 2k steps, seed 2000, every PREF_* flag as in
  `research/work/t1/aim/run_train.sh`. Output `outputs/t1_dh`.
- Prior: `research/work/dh_t1/priors/t1_dh_hinge_stage.npz` = `fit_ctx_prior.py --head hinge --coverage 0.9` on the
  original T1 demos (`demos/CoRL/grasp_part/mixed/lerobot`, no smooth T1 demos exist; T4's choice), then
  `stage_only_prior.py --keep s0` (approach = before the first close; the grasp stage and the fallback are off).
  T1 has no intentional pause, so nothing is exempt for that reason; the approach-only restriction mirrors DH-T3.
- lambda 0.2 is DH-T3's value, not tuned on T1. Not matched with match_lambda.py (its approach-window rise
  rule would give 0.2 x 0.258 / 0.161 = 0.32; recorded, not used).

## Pre-check (CPU, precheck.py, done before training)
Approach windows, mean penalty / share penalised: T1 demos 0.0055 / 0.089, B0-T1 test2 rollouts 0.034 / 0.30,
D-T1 test2 rollouts 0.039 / 0.35. T3 yardstick (DH-T3's prior): demos 0.168 / 0.25, D-T3 test4 0.233 / 0.57.
The hinge bites on T1 rollouts (35% of D-T1's approach windows), but about 6x more weakly than on T3.
compare.py on existing test2 runs: D-T1's approach is rougher than B0-T1's (LDLJ approach -11.32 vs -10.27,
"approach 65%" for B0-T1), so the aim correction added approach jerk that the hinge can target.

## Evaluation
- Dev check: dev seeds (`research/work/t1/dev_seeds.json`), torch seed 0. Guard only, chooses nothing: if dev SR
  < 0.30 (D-T1 dev 0.455) the model is called broken and the test2 runs are not reported as DH-T1's result.
- Test: test2 (`research/work/t1/aim/test2_seeds.json`, 200 scenes x cap/body), torch seeds 0, 1, 2,
  `--n-action-steps 25`, the same as D-T1's test2 runs. Runs listed in `research/work/dh_t1/runs.tsv`.
- Tables: `final_study/compare.py --ref d_t1 --time-tol 0.05` (default `--jerk-cols ldlj_approach`, target 0.20,
  margin 0.05), models B0-T1, P-T1, D-T1, DH-T1 on test2. Strict time rule (`--time-tol 0`) reported too.

## Claims (DH-T3's claims, reference D-T1)
1. SR non-inferior: dSR CI lower bound >= -0.05.
2. Approach jerk down >= 20% (compare.py "jerk reduction", approach).
3. Median time up <= 5%.
Verdict PASS if all three hold, else FAIL with the failing claims named. Also reported, no verdict: dSR vs B0-T1,
cap / body SR, whole-episode LDLJ / SPARC / roughness (T1 has no look pause, so whole episode = unintended motion).
D-T1 stays the T1 RQ1 model either way. If PASS, DH-T1 is T1's combined (RQ1 + RQ2) model, as DH-T3 is on T3.

## Prediction (before any run)
P(PASS) ~ 0.45. Most likely failure: jerk reduction < 20% (the hinge is weaker than on T3).
Second: an SR drop (C38H's failure mode on T3), less likely since the hinge is off at the grasp.

## Result (2026-12-05 20:05, appended after the runs; rules above unchanged)
Dev check: SR 0.445 (>= 0.30, D-T1 dev 0.455), not broken. test2, 3 torch seeds, 1200 episodes per model
(`reports/test2_tol0.05/summary.md`):
- SR: DH-T1 0.393 [0.362, 0.427] vs D-T1 0.427; dSR -0.033 [-0.070, +0.005], p=0.084. Claim 1 FAILS (lower bound < -0.05).
- Approach jerk: LDLJ approach -11.14 vs -11.30 (p=0.31), reduction 15%. Claim 2 FAILS (< 20%, not significant).
- Time: 4.70 vs 4.85 s (p=0.54), down. Claim 3 holds (also under the strict 0% rule).
**Verdict: FAIL (claims 1 and 2).** D-T1 stays T1's model; T1 has no combined RQ1 + RQ2 model.
No-verdict extras: cap / body SR 0.483 / 0.303 (D-T1 0.522 / 0.332); dSR vs B0-T1 +0.030; whole-episode LDLJ -11.51 vs
-11.61, SPARC -2.29 vs -2.31 (both n.s.). The prediction's most likely failure (jerk < 20%) happened, with an SR dip too.

## Diagnostic re-scoring (user request 2026-12-05 21:35, after the verdict; changes no verdict)
`research/work/t1/rescore/rescore.py` with t1_dh added (report.txt; the old rows are unchanged). Failed cap episodes
with a grasp replayed open loop and scored under R2 (cap link held, or neck within 4 cm below the cap grasp point).
- Cap SR, official / R2: DH-T1 0.483 / 0.855, D-T1 0.522 / 0.857. dCap R2 -0.002 [-0.038, +0.035].
- All SR, R2: DH-T1 0.579 vs D-T1 0.594, d -0.015 [-0.044, +0.015]. Body SR (not re-scored) 0.303 vs 0.332.
The official cap drop is the neck-for-cap scoring: DH-T1 closes on the neck just below the cap a little more often,
but its cap grasps land near the cap as often as D-T1's. The verdict stays FAIL (rules use the official check).
