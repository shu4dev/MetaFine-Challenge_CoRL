# T1 smoothness without intentional stops (rule fixed 2026-12-05 ~22:30, before computing any pause-free metric)

Decision (user, 12/5 ~22:25): as the T3 look pause is not scored, a stop in T1 is not scored either, if it is
intentional. The pre-registered DH-T1 verdict (research/work/dh_t1/PLAN.md, `ldlj_approach` with stops) stays on
record as it was; the numbers below are reported beside it under the user's rule.

## Intentional
A stop counts as intentional if the demonstrations the model learned from stop there too: the planner demos
(`demos/CoRL/grasp_part/mixed/lerobot`) and the aim-correction chunks (`research/work/t1/aim/dataset_ctl`).
Checked from actions: a demo stop = >= 3 consecutive approach steps with every arm action |a| <= 0.01
(final_study/stages.py MOTION_EPS). Reported: share of demos with a stop in the approach, and where (steps before close).

## Stop in a rollout (TCP speed, approach = before the first close)
v_t = |tcp_{t+1} - tcp_t| / dt; peak = max v over the approach. A stop = a maximal run of >= 3 steps (0.15 s) with
v < 0.05 x peak. Steps before the first v > 0.2 x peak (start-up) are not part of the approach movement.

## Metric
`ldlj_approach_nostop`: the approach movement cut at its stops into segments, stop steps removed, LDLJ per segment
(final_study/analysis.py `_path_metrics`, segments < 6 steps skipped), episode value = mean over segments (as
`ldlj_approach_all`). Same pairing and test as compare.py (`paired_motion`: units both solved, Wilcoxon, scene
bootstrap), jerk reduction = 1 - exp(-(LDLJ_model - LDLJ_ref)), target 20%. Also reported, no verdict:
`ldlj_approach_joined` (stop steps deleted, the rest joined as one path), stop count and stop time per approach.
Models: B0-T1, P-T1, D-T1, DH-T1 on test2 (3 torch seeds); references D-T1 (RQ2 claim) and B0-T1.
