# Model names (fixed 2026-12-05, user request)

A model name is STAGE-TASK. The stages are the same pipeline on both tasks (B0 = BC baseline, P = B0 + CFPO,
D = P + aim-correction BC, the final stage), but each task has its own data and training, so the name carries the task.
These names are used in the final report, the shared READMEs on trossen and every reply from now on.
Run IDs, output folders and shared folder names stay as they were. The iteration records (research/iterations/)
keep the names used at the time, so read them through this table.

| Name | What | Run ID | Shared folder (trossen ~/workspace/models) | Old names |
|---|---|---|---|---|
| B0-T3 | BC baseline, 20k (trained by Josh) | `b0` | `cfpo_t3/models/b0` | B0 |
| P-T3 | B0-T3 + 10k BC + CFPO | `t3_c27@ts2000` (2nd seed `t3_c27`) | `cfpo_t3/models/p_s2000` (`p_s1000`) | P, C27 |
| D155-T3 | P-T3 + 2k aim-correction BC, 155 chunks (earlier version) | `t3_aimpilot_D` (2nd seed `t3_aimpilot_D2`) | `cfpo_t3/models/d_s2000` (`d_s1000`) | D, pilot D |
| D-T3 | P-T3 + 2k aim-correction BC, 983 chunks | `t3_c38` | `cfpo_t3/models/c38_s2000` | C38 |
| **DH-T3 (final)** | D-T3's recipe (P-T3 + 2k aim BC, 983 chunks, seed 2000) + Jaemin's stage hinge, approach stage only, lambda 0.2 (RQ1 + RQ2 combined; trained and evaluated by Jaemin) | Jaemin's `cfpo_c38ha_s2000` | trossen `~/workspace/jaemin/MetaFine-Challenge_CoRL/outputs/cfpo/t3_c38ha/dh/merged_model` | C38H-A |
| P-T3 + 2k (control) | P-T3 + 2k BC, no corrective data | `t3_aimpilot_N` | | N |
| Keypoint hint (T3 reference) | BC with a color detector's slider position in the prompt | `t3_bckp` | | bckp |
| B0-T1 | BC baseline, 20k | `t1_b0` | `cfpo_t1/models/b0` | B0 |
| P-T1 | B0-T1 at 10k + 10k BC + CFPO | `t1_p` | `cfpo_t1/models/p` | P |
| D-T1 | P-T1 + 2k cap aim-correction BC, 251 chunks | `t1_aimD` | `cfpo_t1/models/aimd` | aimD |
| **DH-T1 (final)** | D-T1's recipe + the same approach-stage hinge. test2, T1 scored with R2 (neck within 4 cm below the cap counts as cap): SR vs B0-T1 +0.108 [+0.072, +0.144], vs D-T1 -0.015 [-0.044, +0.015] (no difference); approach jerk -15% vs D-T1, n.s. Pre-registered claim vs D-T1 failed (research/work/dh_t1/PLAN.md) | `t1_dh` | `outputs/t1_dh/checkpoints/002000/merged_model` | |
| B0-T4 | T4 BC baseline, 20k (Jaemin) | Jaemin's `b0_s1000` | HF `t4_b0` (10k: `t4_b0_10k`) | |
| P-T4 | B0-T4 at 10k + 10k BC + CFPO (Jaemin) | Jaemin's `cfpo/t4/p` | HF `t4_p` | |
| PH-T4 | P-T4 recipe + hinge, every stage (Jaemin) | Jaemin's `cfpo/t4/ph` | | |
| DH-T4 | P-T4 + 2k grasp-correction BC + hinge, every stage, lambda 0.2 (Jaemin). Dev 300 only: SR 0.477 vs B0-T4 0.517, choice accuracy 0.951 vs 0.835; pre-registered claims failed | Jaemin's `cfpo_c38ha` on T4 | HF `t4_dh` | |

DH = D + Hinge (the name of Jaemin's `dh` stage in cfpo/run.sh). Names approved by the user 2026-12-05.
Final models changed by the user 2026-12-06: DH-T3 and DH-T1 (same recipe on both tasks); T1 is reported with R2 scoring, not the official SR.

Not yet renamed (waiting for the user's go): `cfpo/README.md`, the team doc and the viewer still call D155-T3 "D" and
name D155-T3 / P-T1 as the final models.

T4 names added 2026-12-07 (user used DH-T4); DH-T3 and DH-T1 adapters added to the HF store as `t3_dh` and `t1_dh`.
