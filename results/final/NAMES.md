# Model names

A name is STAGE-TASK (B0 baseline, P preference, D correction, DH correction + hinge). The full history of names is
in `research/NAMES.md`. "HF adapter" is the folder under `cfpo/adapters/` in the private Hugging Face store
`cs593-metafine/checkpoints`. `bash cfpo/share.sh fetch-models [t3|t1|t4|all]` downloads the adapters and merges
them in order on top of `lerobot/pi0_base`.

| Name | What | HF adapter (merged on) | Run / output on the training machine | Trained by |
| --- | --- | --- | --- | --- |
| B0-T3 | BC baseline, 20k steps | `t3_b0` (pi0_base) | `outputs/lora_pi0_toggle_switch_table_s1000` | Josh's recipe |
| P-T3 | B0-T3 + 10k steps of BC + preference loss on look demos, training seed 2000 | `t3_p` (t3_b0) | `outputs/t3_c27@ts2000` | Dongheon |
| D155-T3 | P-T3 + 2k steps of aim-correction BC, 155 chunks | `t3_d` (t3_p) | `outputs/t3_aimpilot_D` | Dongheon |
| D-T3 | P-T3 + 2k steps of aim-correction BC, 983 chunks | `t3_c38` (t3_p) | `outputs/t3_c38` | Dongheon |
| **DH-T3 (final)** | D-T3's recipe + approach-stage hinge, lambda 0.2 | `t3_dh` (t3_p) | Jaemin's `outputs/cfpo/t3_c38ha/dh` | Jaemin |
| B0-T1 | BC baseline, 20k steps (its 10k checkpoint is P-T1's base) | `t1_b0` / `t1_b0_10k` (pi0_base) | `outputs/t1_b0` | Dongheon |
| P-T1 | B0-T1 at 10k + 10k steps of BC + preference loss | `t1_p` (t1_b0_10k) | `outputs/t1_p` | Dongheon |
| D-T1 | P-T1 + 2k steps of cap aim-correction BC, 251 chunks | `t1_aimd` (t1_p) | `outputs/t1_aimD` | Dongheon |
| **DH-T1 (final)** | D-T1's recipe + approach-stage hinge, lambda 0.2 | `t1_dh` (t1_p) | `outputs/t1_dh` | Dongheon (Jaemin's hinge) |
| B0-T4 | BC baseline, 20k steps (its 10k checkpoint is P-T4's base) | `t4_b0` / `t4_b0_10k` (pi0_base) | Jaemin's `outputs/t4/b0_s1000` | Jaemin |
| P-T4 | B0-T4 at 10k + 10k steps of BC + preference loss | `t4_p` (t4_b0_10k) | Jaemin's `outputs/cfpo/t4/p` | Jaemin |
| PH-T4 | P-T4's recipe + hinge on every stage (not uploaded) | | Jaemin's `outputs/cfpo/t4/ph` | Jaemin |
| **DH-T4** | P-T4 + 2k steps of grasp-correction BC + hinge on every stage | `t4_dh` (t4_p) | Jaemin's `outputs/cfpo/t4_c38ha/dh` | Jaemin |

DH-T3 and DH-T1 are the final models (decided 2026-12-06). DH-T4 is the same recipe on T4 and failed its
pre-registered claims. The T4 names were added on 2026-12-07.
