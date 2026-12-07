# Task 4 (put the named cube in the left box, the others in the right box)

All T4 work is Jaemin's. Source his `final_study/README.md` (sections "Task 4", "One look rule", "T4 C38H-A",
"T4 last attempt", "T4 P + motion-gated blending"), with the per-run tables in `reports/lab/t4_*` on the lab server.
The episode files are on the lab server under Jaemin's account and are not copied here.

**DH-T4** is the T3 recipe moved to T4. It is not identical to DH-T3.

| Stage | DH-T3 | DH-T4 |
| --- | --- | --- |
| Look demos | yes | no (cubes are about 23 px apart in the base camera, more than one SigLIP patch) |
| Preference loss (P) | yes | yes |
| Correction stage | aim correction, 983 chunks | grasp correction (grasp pose moved 25 to 35 mm up or sideways, then back) |
| Hinge | approach only, thresholds from smooth demos | every stage, thresholds from the organizers' demos, lambda 0.2 |

Evaluation is the dev set only (100 scenes x 3 colors, 1 torch seed, 300 episodes per model). Nothing was tuned on
these scenes except the grasp-correction offsets, which come from a failure diagnosis on them. No test-set runs exist.

## 1. Models vs B0-T4 (dev 300)

| Model | SR | Right cube in left box | Wrong cube | Left box empty | Choice accuracy (right / placed) |
| --- | --- | --- | --- | --- | --- |
| B0-T4 | 0.517 | 0.677 | 0.13 | 0.19 | 0.835 |
| P-T4 | 0.530 | 0.663 | 0.03 | 0.31 | 0.961 |
| PH-T4 (P recipe + hinge) | 0.527 | 0.643 | 0.03 | 0.32 | |
| **DH-T4** | 0.477 | 0.650 | 0.03 | 0.32 | 0.951 |

- DH-T4 vs B0-T4, SR -0.040 [-0.107, +0.030], right-cube rate -0.027 [-0.093, +0.040].
- Choice accuracy DH-T4 vs B0-T4 +0.116 [+0.062, +0.169], P-T4 vs B0-T4 +0.126 [+0.076, +0.176]. Post hoc
  (computed after the results, scene bootstrap).
- Pre-registered claim (right-cube rate up, CI above 0) fails for P-T4, PH-T4 and DH-T4.

## 2. Why success does not rise

From Jaemin's replay diagnosis (`final_study/diagnose_t4.py`, B0-T4 and P-T4 episodes).

- An empty left box is a grasp failure, not a choice failure. In 98% (B0) and 99% (P) of these episodes the first
  close is at the instructed cube.
- The main cause is closing too high. Of the near closes that grasp nothing, the gripper is more than 2 cm above the
  cube center in 219 of 285 (B0) and 177 of 221 (P). At the right height a close grasps in 95 to 100% of cases.
- P-T4 sends 19 of B0-T4's 40 wrong-cube episodes to the right cube, and then fails to grasp it.
- The grasp-correction data did not carry over. The held-out pairs preferred the corrected grasp in 94 to 100% of
  cases, but the left box stayed empty in 0.32 of DH-T4's episodes (P-T4 0.31).

## 3. Smoothness (dev 300)

| Pair | Roughness | Approach jerk (all approaches) | Transport jerk | Time |
| --- | --- | --- | --- | --- |
| DH-T4 vs P-T4 (pre-registered) | -6% (0.0145 vs 0.0155, p = 0.0006) | 10% lower (p = 0.32) | 14% lower (p = 0.021) | 25.55 vs 25.95 s |
| DH-T4 vs B0-T4 | -9% (0.0145 vs 0.0160, p = 1.4e-5) | 6% lower (first approach 33% lower, p = 0.003) | 4% higher | +1.9% (n.s.) |

The claim (approach and transport jerk each at least 20% lower than P-T4) fails. T4 has no smooth demos, so the hinge
thresholds come from the organizers' demos and the hinge almost never fires (held-out penalty on the demos 0.0037,
against 0.158 on T3). B0-T4 and P-T4, neither smoothed, already differ by 4% and 12% in jerk, so only the roughness
reduction is clearly above noise.

## 4. Last attempts after the DH-T4 result (dev screens, all failed, not tested further)

| Arm | What | Result vs reference |
| --- | --- | --- |
| P-LV | P-T4's update kept only in the language and vision weights (Brian's `tools/edit_lora.py`) | accuracy +0.132 vs B0-T4, but SR 0.400 vs 0.517 |
| PH2 | P-T4 + 2k steps with a stronger hinge (refit thresholds) | SR 0.543 vs P-T4 0.530, jerk 11% / 14% lower (target 20%) |
| P + gated chunk blending | execution only, no training | chunk-switch roughness -70%, but SR 0.453 vs 0.530 |

## Reading

On T4 the pipeline does what it does on T3 for the choice (wrong cubes 0.13 to 0.03), but the bottleneck is grasp
precision, which the T4 correction stage did not fix. This matches T1 and T3, where the success gain also came from the
correction stage. T4 is reported as a negative transfer result.
