# Fixed results, T3 and T4 (collected 2026-12-05 ~16:50)

Names follow research/NAMES.md. Smoothness rule (user, 12/5): the intentional look pause in T3 is not scored, so for T3
only the approach stage (LDLJ approach, before the look) counts. Transport, whole-episode LDLJ / SPARC and time in T3
include the pause. Jerk reduction = compare.py's median dimensionless-jerk drop in the approach stage.

## T3

### test4 (ours: 200 held-out scenes x red/blue, 3 torch seeds, 1200 episodes per model)
Source: `research/work/integration/t3_test4_vs_b0_tol0.05/summary.md`, `t3_test4_vs_d/summary.md` (compare.py).

| Model | SR [95% CI] | Right-only | dSR vs B0-T3 | LDLJ approach (units both solved) | Approach jerk vs B0-T3 |
|---|---|---|---|---|---|
| B0-T3 | 0.547 [0.511, 0.583] | 0.310 | ref | -6.34 | ref |
| D155-T3 | 0.812 [0.779, 0.844] | 0.774 | +0.265 [+0.227, +0.304] | -5.95 vs -6.27 | -27% |
| D-T3 | 0.856 [0.826, 0.885] | 0.781 | +0.308 [+0.268, +0.347] | -5.95 vs -6.34 (p=1.5e-10) | -32% |

D-T3 vs D155-T3: dSR +0.043 [+0.012, +0.074]. Time 6.52 vs 4.77 s vs B0-T3 includes the look pause (B0-T3 does not look), so it is not scored.
P-T3 has no test4 runs.

### test3 (stage analysis, 3 torch seeds, training seed 2000 only)
Source: `research/work/integration/t3_test3_vs_b0/summary.md`.

| Model | SR | dSR vs B0-T3 | LDLJ approach vs B0-T3 | Approach jerk |
|---|---|---|---|---|
| B0-T3 | 0.532 | ref | -6.19 | ref |
| P-T3 | 0.706 | +0.174 [+0.133, +0.217] | -5.99 vs -6.19 (p=2e-4) | -18% |
| D155-T3 | 0.821 | +0.289 [+0.253, +0.327] | -5.98 vs -6.19 | -19% |

### Jaemin's T3 test set (eval/seeds/test/toggle_switch_table_200.json, 2 torch seeds, 800 episodes, lab-server = home)
Source: `ssh jaemin` ~/cs593/MetaFine-Challenge_CoRL/reports/lab/c38ha_test, c38ha_test_vs_b0.

| Model | SR | dSR vs D-T3 | LDLJ approach vs D-T3 | Approach jerk vs D-T3 | Time vs D-T3 | vs B0-T3: dSR, approach jerk |
|---|---|---|---|---|---|---|
| B0-T3 | 0.550 | | | | | ref |
| D-T3 | 0.873 | ref | | | | +0.323, -38% |
| DH-T3 | 0.873 | +0.000 [-0.030, +0.030] | -5.37 vs -5.79 (p=4e-14) | -35% | 6.29 vs 6.25 s (p=0.87) | +0.323, -56% |
| C38H (whole-episode hinge, failed) | 0.830 | -0.043 [-0.074, -0.011] | -5.64 vs -5.77 | -12% | 6.42 vs 6.22 s | |

DH-T3 meets all three claims vs D-T3 (SR non-inferior, approach jerk >= 20% down, time <= 5% up).

## T4 (all Jaemin's; dev 100 scenes x 3 colours, 1 torch seed, 300 episodes)
Source: `ssh jaemin` reports/lab/t4_p_vs_b0/summary.md.

| Model | SR | Right-only | dSR vs B0 | LDLJ approach | Approach / transport jerk |
|---|---|---|---|---|---|
| B0-T4 (b0 s1000) | 0.517 [0.457, 0.577] | 0.677 | ref | -8.10 | ref |
| P-T4 (CFPO) | 0.530 [0.467, 0.587] | 0.663 | +0.013 [-0.063, +0.087] | -7.90 vs -8.10 (p=0.057) | -4% / -14% |

P-T4: CFPO did not help on T4 (failures are grasps that close too high). Pending on Jaemin's side:
PH-T4 (P recipe + hinge, all stages) training on trossen at 8574/10000 at ~16:45, ~2 h left, then dev eval on home
(his `run_t4_eval2.sh` tmux is up and idle); T4 grasp-correction data (his T4 D stage) being generated.
No T4 test-set runs exist yet.

## T1 (ours: test2, 200 held-out scenes x cap/body, 3 torch seeds, 1200 episodes per model; T1 has no look pause)
Source: `research/work/dh_t1/reports/test2_tol0.05/summary.md`.

| Model | SR [95% CI] | dSR vs D-T1 | LDLJ approach vs D-T1 | Approach jerk vs D-T1 | Time vs D-T1 |
|---|---|---|---|---|---|
| B0-T1 | 0.363 [0.330, 0.398] | -0.063 [-0.102, -0.023] | -10.27 vs -11.32 | 65% lower | 4.33 vs 4.72 s |
| P-T1 | 0.336 [0.306, 0.365] | -0.091 [-0.127, -0.054] | -9.99 vs -11.32 | 73% lower | 4.28 vs 4.78 s |
| D-T1 | 0.427 [0.394, 0.462] | ref | | | |
| DH-T1 | 0.393 [0.362, 0.427] | -0.033 [-0.070, +0.005] | -11.14 vs -11.30 (p=0.31) | 15% lower | 4.70 vs 4.85 s |

DH-T1 FAILS its pre-registered claims (SR lower bound < -0.05, jerk < 20%). D-T1 trades approach smoothness for SR
vs B0-T1; the hinge did not win it back on T1.
Diagnostic re-scoring (R2, neck within 4 cm below the cap counted as cap, upper bound): cap SR DH-T1 0.855 vs D-T1
0.857 (d -0.002 [-0.038, +0.035]); all SR 0.579 vs 0.594 (d -0.015 [-0.044, +0.015]). The SR gap is mostly
neck-vs-cap scoring. Source `research/work/t1/rescore/report.txt`.
vs B0-T1 (`research/work/dh_t1/reports/test2_vs_b0`, rescore report.txt): dSR official D-T1 +0.063 [+0.024, +0.102],
DH-T1 +0.030 [-0.009, +0.069]; cap official DH-T1 +0.063 [+0.003, +0.123]; R2 all D-T1 +0.123, DH-T1 +0.108
[+0.072, +0.144]; R2 cap +0.222 / +0.220. Approach LDLJ vs B0-T1: D-T1 -11.32 vs -10.27, DH-T1 -11.23 vs -10.28
(both much rougher than B0-T1, compare.py "approach -184%" / "-159%"); time 4.72 vs 4.33 s, 4.79 vs 4.36 s.

### Where D-T1's extra approach jerk comes from (diagnostic, `t1_jerk_source.py`, output `t1_jerk_source.txt` / `.csv`)
Hypothesis (12/5): the cap-only aim-correction data put small sideways corrections near the cap into D-T1.
- Cap only: approach LDLJ, cap B0-T1 -8.75, P-T1 -8.85, D-T1 -10.84, DH-T1 -10.81; body -12.14 / -12.10 / -12.04 / -12.05.
  The gap appears at the D stage and only on cap, where the aim data is.
- Near the cap (last 9 cm of TCP path before the close): cap LDLJ -5.99 (B0-T1) vs -7.83 (D-T1); detour (path / straight
  - 1) 0.03 vs 0.14; share of cap episodes with detour > 0.1: 13% vs 60% (successful ones: 6% vs 60%); 23 vs 31 steps.
  Body near segment unchanged (detour 0.14 / 0.18, 25 steps both).
- The aim chunks themselves are not rough in action space (median |2nd diff| 0.0050 vs 0.0050 for the cap demos' last
  30 steps). D-T1 learned a smooth but extra corrective sub-movement (back onto the line, then down), which LDLJ counts
  as jerk. The hinge penalises action roughness, so it barely sees it: DH-T1 detour 0.125, share 57%.
Verdict on the hypothesis: confirmed on location and cause (cap only, near the cap, from the D stage), refined on
mechanism (an extra sideways sub-movement, not rough actions).

### T1 without intentional stops (rule `PAUSE_RULE.md`, fixed before computing; output `t1_nostop.txt`)
- Intentional? The demos never stop inside the approach (planner demos cap 0/100, body 0/100; aim chunks 3/397).
  D-T1 / DH-T1 stop twice per successful cap approach (median, 0.35 s), B0-T1 none. By the rule these stops are not
  intentional (not demonstrated), so they stay in the score.
- Excluded anyway (diagnostic): cut at stops, LDLJ per segment: DH-T1 vs D-T1 -7.55 vs -7.58, reduction +3% (p=0.11);
  D-T1 vs B0-T1 +13%. Stops deleted and the rest joined: D-T1 still ~3x B0-T1's jerk (-11.13 vs -10.04), DH-T1 vs
  D-T1 +14% (p=0.52). The extra jerk is the extra corrective movement, not the standstill.
- RQ2 on T1 fails under every version (DH-T1 vs D-T1: +15% with stops, +3% cut at stops, +14% joined; target 20%).

## T1 RQ2 retry: DH2-T1 (speed-dip hinge on the BC and aim passes), test3, FAIL (2026-12-06)
research/work/dh2_t1/PLAN.md (pre-registered 12/5 23:30). Fresh held-out set test3, 200 scenes x 3 torch seeds.
- SR: B0-T1 0.356, D-T1 0.431, DH2-T1 0.379. DH2-T1 vs D-T1 -0.052 [-0.089, -0.016] (claim 1 fails). vs B0-T1
  +0.023 [-0.017, +0.064].
- Approach jerk vs D-T1: 9% down (claim 2 needs 20%). Time 4.70 vs 4.72 s (claim 3 holds).
- Cap SR 0.543 (D-T1) to 0.428 (DH2-T1), near B0-T1's 0.402. Cap detour > 0.1 share 57.5% to 54.3%, stops per
  successful cap approach 1.91 to 1.67 (B0-T1 14.5%, 0.50).
- Reading: on T1 the aim correction's success gain and its jerk come together. Penalizing the detour and the stops in
  the training chunks removed the gain before it removed the jerk. D-T1 stays T1's final model.
- test3 confirms D-T1 over B0-T1: +0.075 [+0.038, +0.113], p = 0.0001.

## T1 chunk-boundary probe: D-T1 at 50 actions per chunk, test3 (exploratory, 2026-12-06)
research/work/t1_nas50/PLAN.md. SR 0.323 vs 0.431 at 25 steps (-0.108 [-0.143, -0.073]), below B0-T1 0.356. Cap 0.345.
Approach jerk -23%, cap stops 1.91 to 0.89, cap detour 57.5% to 46.0%. Fewer replans remove the jerk and the cap gain
together. Three independent attempts (DH-T1, DH2-T1, fewer replans) agree that on T1 the success gain and the jerk
are the same corrective replanning.

## R2 on test3 (2026-12-06 17:40; T1 reported with R2 from 12/6)
research/work/t1/rescore/report.txt. SR R2 B0-T1 0.480, D-T1 0.590, DH2-T1 0.573, D-T1 at 50 actions 0.389.
D-T1 - B0-T1 +0.110 [+0.072, +0.148]. DH2-T1 - D-T1 -0.017 [-0.048, +0.014] (level), jerk -9% (target not met).
50 actions - D-T1 -0.201 [-0.237, -0.165].
Replay note: replays are not bit-exact across machines (12% of ~1,000 episodes replayed again on the Ryzen CPU
changed their R2 outcome, pooled rates moved <= 0.008). The re-replays were removed (eps_backup_1206/ keeps them),
so the earlier test/test2 numbers are unchanged.

## T1 chunk-seam blending on DH-T1, test2 (exploratory, 2026-12-06 19:16)
research/work/t1_blend/PLAN.md. First 10 arm actions of each new chunk mixed with the old chunk, replanning unchanged.
Official SR 0.244 vs 0.393 (-0.149), cap grasps land on the neck. R2 SR 0.561 vs 0.579, -0.018 [-0.051, +0.014];
cap R2 0.848 vs 0.855. Approach jerk 34% lower, time +1% (p = 0.75). Pre-stated rule (R2 lower bound >= -0.05 and
jerk >= 20% lower) missed by 0.001 on the SR side, so a negative probe. First T1 change that cuts the jerk without a
clear R2 loss.
