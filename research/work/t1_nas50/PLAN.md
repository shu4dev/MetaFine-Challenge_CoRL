# T1 chunk-boundary probe: D-T1 executed with 50 actions per chunk (exploratory)

Written 2026-12-06 ~10:35, after DH2-T1's test3 verdict (research/work/dh2_t1/PLAN.md) and before this run.
Exploratory: chosen after seeing test3 results, so no PASS/FAIL claim. Reported as such.

## Why
20% of D-T1's approach stops start exactly at a 25-step chunk boundary (research/work/integration/RESULTS.md).
No training-time hinge sees a boundary. Executing 50 of the 50 predicted actions halves the boundaries.
Cost: half as many replans, so less correction (SR may drop).

## Run
D-T1 `outputs/t1_aimD/checkpoints/002000/merged_model` on test3 (`research/work/dh2_t1/test3_seeds.json`),
torch seeds 0, 1, 2, `--n-action-steps 50`, all else as the 25-step runs. Model name in tables: d_t1_n50.
Reference: D-T1 at 25 steps on test3 (research/work/dh2_t1/runs.tsv). Same compare.py, ldlj_approach, tol 0.05.

## Reported (same three measures as the DH claims, no verdict)
dSR vs D-T1 (CI), approach jerk change, median time; vs B0-T1 too; cap / body SR, cap detour and stops
(research/work/dh2_t1/diag_test3.py measures). A result here would motivate chunk blending, not change D-T1.

## Result (2026-12-06 11:30, exploratory, no verdict)
reports/test3/summary.md, diag_test3.txt. test3, 3 torch seeds, 1200 episodes.
- SR: D-T1 at 50 steps 0.323 [0.292, 0.352] against D-T1 at 25 steps 0.431, -0.108 [-0.143, -0.073], p = 0.0001.
  It is also below B0-T1 at 25 steps (0.356). Cap 0.345 (D-T1 0.543, B0-T1 0.402), body 0.300 (0.318, 0.310).
- Approach jerk 23% lower than D-T1 at 25 steps (LDLJ -10.79 vs -11.05, 202 units), time 4.45 vs 4.65 s.
- Cap: detour > 0.1 near the close 46.0% (D-T1 57.5%, B0-T1 14.5%), stops per successful cap approach 0.89
  (D-T1 1.91, B0-T1 0.50), median cap approach LDLJ -8.77 (D-T1 -10.70, B0-T1 -8.64).
- Reading: halving the replans removes about half the stops and most of the cap jerk, and with them the whole cap gain.
  T1's success gain comes from replanning near the cap, and that replanning is the jerk. Same conclusion as DH-T1 and
  DH2-T1 from a third, training-free direction. D-T1 at 25 steps stays the T1 model.

## R2 re-scoring (2026-12-06 17:40)
SR R2 0.389 vs D-T1 0.590 (-0.201 [-0.237, -0.165]), cap -0.383. Worse than with the official score: the neck grasps
that R2 recovers for D-T1 are the corrected cap grasps, which the 50-action runs lose.
