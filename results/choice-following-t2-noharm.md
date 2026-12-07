# choice-following-t2-noharm: results

T2 (grasp_move_mug, K = 3). B0 = the 20k BC baseline, merged on lerobot/pi0_base 26b99b9. P = the 10k baseline plus 10k steps of `bash cfpo/run.sh t2 p` (seed 1000, `PREF_HELD_AT=1,2000,4000,6000,8000,10000`, code f799d12). Both models were evaluated on corallab4 (RTX 3090) at f799d12 on the 200 scenes of `eval/seeds/grasp_move_mug_200.json` x 3 instructions = 600 episodes each, with n-action-steps 25 and torch seed 0. Runs: B0 `eval_runs/t2-noharm/2026-12-05_093914`, P `eval_runs/t2-noharm/2026-12-05_203046`. Episodes are scored as in round 1 (`tools/choice_report.py`). w = true_wrong / committed. Intervals are 95% scene-bootstrap intervals (2000 resamples of the 200 scenes, rng seed 0); B0 and P use the same resampled scenes, so the differences are paired.

Table R1

| model | instruction | SR [95% CI] | commitment rate | right / true_wrong / off_axis_success / ungrasped_bump / none | w [95% CI] |
|---|---|---|---|---|---|
| B0 | all | 0.907 [0.882, 0.930] | 0.917 | 544 / 6 / 3 / 1 / 50 | 0.011 [0.004, 0.020] (6/550) |
| B0 | left | 0.875 [0.830, 0.920] | 0.885 | 175 / 2 / 0 / 1 / 23 | 0.011 [0.000, 0.028] (2/177) |
| B0 | right | 0.920 [0.880, 0.955] | 0.925 | 184 / 1 / 0 / 0 / 15 | 0.005 [0.000, 0.016] (1/185) |
| B0 | forward | 0.925 [0.885, 0.960] | 0.940 | 185 / 3 / 3 / 0 / 12 | 0.016 [0.000, 0.037] (3/188) |
| P | all | 0.930 [0.900, 0.957] | 0.932 | 558 / 1 / 2 / 2 / 41 | 0.002 [0.000, 0.005] (1/559) |
| P | left | 0.895 [0.850, 0.935] | 0.895 | 179 / 0 / 0 / 1 / 21 | 0.000 [0.000, 0.000] (0/179) |
| P | right | 0.955 [0.925, 0.980] | 0.960 | 191 / 1 / 0 / 0 / 8 | 0.005 [0.000, 0.016] (1/192) |
| P | forward | 0.940 [0.905, 0.970] | 0.940 | 188 / 0 / 2 / 1 / 12 | 0.000 [0.000, 0.000] (0/188) |

"right" includes off_axis_success, and "none" includes ungrasped_bump. Raw classifier confusions (rows: instructed left / right / forward; columns: classified left, right, forward, none): B0 181 2 0 17 / 1 186 0 13 / 4 2 183 11; P 181 1 0 18 / 1 193 0 6 / 2 1 186 11.

Table R2: paired P - B0

| quantity | P - B0 [95% CI] |
|---|---|
| SR | +0.023 [-0.008, +0.052] |
| commitment rate | +0.015 [-0.017, +0.043] |
| w | -0.009 [-0.018, 0.000] |

Table R3: pair counts and held-pair accuracy (share of the 40 held pairs with W < 0)

| ordered pair (own -> other) | left -> right | left -> forward | right -> left | right -> forward | forward -> left | forward -> right | all |
|---|---|---|---|---|---|---|---|
| training / held pairs | 91 / 9 | 91 / 9 | 91 / 5 | 91 / 5 | 91 / 6 | 91 / 6 | 546 / 40 |

| step | 1 (baseline, before any update) | 2000 | 4000 | 6000 | 8000 | 10000 |
|---|---|---|---|---|---|---|
| held-pair accuracy (W mean) | 40/40 (-2.153) | 40/40 (-3.457) | 40/40 (-4.161) | 40/40 (-3.800) | 40/40 (-4.392) | 40/40 (-4.349) |

**Verdict: NO HARM (PASS).** Sanity holds: B0 SR 0.907 (>= 0.80), commitment 0.917 (>= 0.85), P trained to step 10000. For P - B0, SR is +0.023 [-0.008, +0.052] (bar: not below -0.05), commitment +0.015 [-0.017, +0.043] (bar: not below -0.05), and w -0.009 [-0.018, 0.000] (bar: not above +0.02). No gain is claimed: the plan does not test one, and B0 has only 6 wrong choices.

On T3, where the baseline chose the wrong colour in about half of its single presses (accuracy 0.517), the preference stage with aim correction raised accuracy to 0.988 and SR from 0.532 to 0.806. On T1 it changed neither (SR 0.342 to 0.359, accuracy 0.729 to 0.727), because T1 fails at the grasp. On T2, where the baseline already follows the direction word (w = 6/550 = 0.011), the same stage on a three-option task left the policy unharmed on every bar. The stage therefore helps where a choice deficit exists and costs nothing measurable where none does.

## Run record and deviations
- **Where each artifact was produced:**
  - corallab4: the 20k B0 merge (09:30-09:31 EST Dec 5, 49 s, peak RSS 21.3 GB), the 200 seeds (5 min; the first 100 equal `grasp_move_mug_100.json`), the B0 evaluation (09:39-10:27, alone) and the P evaluation (20:30-21:15).
  - Brev box `metafine-t2p`: P's training and its merge.
  - The adapter, `pref.csv`, `pref.csv.held*` and all training logs are on the Mac in `outputs/cfpo/t2/p/`. The exact merged P model (model.safetensors sha256 92da4545...) was copied box -> Mac -> corallab4 with checksums.
- **Box:**
  - Type `massedcompute_L40S` (1x L40S 46 GB, 12 vCPU, 70 GB RAM), $1.18/h, not stoppable. Brian created it about 11:09 EST after `excesssupply_RTX4090` could not be created: my create returned "not a recognized type", and the permission check denied my retry.
  - Ready at 11:15:59. Copies and setup took 11:16-11:23; package versions are identical to corallab4.
  - The 10k start model, merged there on pi0_base from the hub, is byte-identical to corallab4's (sha256 7427ba9d...).
  - Smoke passed 11:23-11:30. Training ran 11:30:50-20:01:59, merge 20:02:59, `dagger/lora.py` ok.
- **Speeds:**
  - Box: 2.86 s/step over steps 99-309; 3.06 s/step averaged over all 10k steps including the held reads (8:30:26).
  - corallab4: 4.2 s/step alone (steps 251-751), then 4.6-5.9 s/step once an evaluation that is not ours (`wt-retry`) shared its GPU from about 11:38.
- **corallab4 run stopped:** the same training on corallab4 (launched 10:24:35 beside the B0 evaluation) was stopped at 11:51:29 at step 1061, once the box had been measured faster. Its folder was kept as `outputs/cfpo/t2/p_corallab4_stopped`; its step-1 held read (W -2.155, 40/40) matches the box's.
- **Deviation, order of plans (decision D16, option C):** plan R could not start because the T3 data tarball was never uploaded to `cs593-metafine/artifacts`. Plan N Step 3's condition "starts only after plan R" was waived, since plan R was not running and so caused no RAM conflict. B0's evaluation ran alone before the training, and the `t2.env` line (f799d12) was committed before the merge, so both evaluations ran at f799d12.
- **Deviation, training machine:** P was trained on the Brev L40S instead of corallab4, by Brian's decision of Dec 5 11:05.
- **Unchanged:** every command, seed, step count and bar is as locked. No fixes were needed. Nothing is missing from the plan.
