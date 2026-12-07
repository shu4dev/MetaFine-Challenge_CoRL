# T1 chunk-seam blending on DH-T1 (exploratory, inference only)

Written 2026-12-06 ~17:50, after the DH2-T1 and 50-action results (research/work/dh2_t1, research/work/t1_nas50) and
before this run. Exploratory: the idea was chosen after seeing T1 results and test2 was already used, so no verdict.
It does not change the final model DH-T1 (research/NAMES.md).

## Why
On T1 the success gain and the approach jerk both come from replanning near the cap. Replanning less (50 actions)
removed the jerk and the gain together. 20% of D-T1's approach stops start at a 25-step chunk seam. Blending keeps the
replanning rate and only smooths the seam: the first K = 10 arm actions of each new chunk are mixed with the old
chunk's predictions for the same steps, old weight 10/11 down to 1/11 (blend.py). Gripper not mixed.

## Run
DH-T1 `outputs/t1_dh/checkpoints/002000/merged_model`, test2 (`research/work/t1/aim/test2_seeds.json`), torch seeds
0, 1, 2, `--n-action-steps 25 --blend 10`, all else as research/work/dh_t1/run.sh. Name in tables: dh_t1_blend10.
Reference: DH-T1's own test2 runs (research/work/dh_t1/runs.tsv). One setting only (K = 10, not tuned).

## Reported
- compare.py --ref dh_t1 (tol 0.05): dSR, approach jerk change, time; also against B0-T1.
- R2 rescore (research/work/t1/rescore, the scoring the report uses for T1): SR and cap SR, paired vs DH-T1.
- Read as worth a sentence in the report if R2 SR CI lower bound >= -0.05 vs DH-T1 AND approach jerk >= 20% lower.
  Otherwise reported as a negative probe.

## Smoke (2 test2 scenes, before the run; not a result)
Mean largest arm-target step at a 25-step seam vs elsewhere: DH-T1 plain 0.266 vs 0.066 (seams are 4x larger),
with --blend 10 0.066 vs 0.063. The flag works as intended.

## Result (2026-12-06 19:16, 3 seeds x 400 test2 episodes)
reports/test2/summary.md, rescore_report.log (research/work/t1/rescore/report.txt).
- Official SR 0.244 vs DH-T1 0.393, -0.149 [-0.183, -0.116]. Cap 0.215 (DH-T1 0.483). Most of the loss is cap
  grasps that land on the neck.
- R2 SR 0.561 vs DH-T1 0.579, -0.018 [-0.051, +0.014], p = 0.29. Cap R2 0.848 vs 0.855, -0.007 [-0.047, +0.035].
  Body 0.273 vs 0.303.
- Approach jerk vs DH-T1 34% lower on 167 units (LDLJ -10.90 vs -11.31, p = 1.2e-9). Time 4.75 vs 4.70 s (p = 0.75).
- Rule above: jerk part met (34% >= 20%). SR part not met, the CI lower bound -0.051 is 0.001 below -0.05.
  So it is reported as a negative probe, not as a smoother T1 model. The bound sits inside the replay noise
  (pooled R2 rates move <= 0.008 between machines), which is a reason to rerun on a fresh set, not to pass it here.
- Reading: smoothing only the seam keeps the replanning, so R2 success stays close to DH-T1 while a third of the
  approach jerk goes. Blending lowers the grasp a little, so under the official cap rule it loses heavily.
