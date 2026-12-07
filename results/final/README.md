# Final results: the DH pipeline on Tasks 3, 1 and 4

This folder collects the fixed results of the DH pipeline for the final report (due 2026-12-07), so that every team
member can read them in one place. Every number is copied from an existing report (`compare.py` summaries, the R2
rescore report, Jaemin's `final_study/README.md`). Nothing here was recomputed for this folder, except the T3 test4
table with DH-T3 in it (`T3/reports/test4_vs_d`), which runs the same `compare.py` on runs that already existed.

Model names follow [NAMES.md](NAMES.md). The models are LoRA adapters in the team's private Hugging Face store
(`cs593-metafine/checkpoints`, folder `cfpo/adapters/`). `bash cfpo/share.sh fetch-models [t3|t1|t4|all]`
downloads and merges them.

## The pipeline

Every stage continues from the one before. The stages are the same on every task, and each task has its own data.

| Stage | What it adds | Question | Who |
| --- | --- | --- | --- |
| B0 | pi0 + LoRA (r 16), behavior cloning on the organizers' demos, 20k steps | baseline | Josh (recipe), per task |
| P | 10k steps of BC plus the counterfactual preference loss (CFPO), on look demos for T3 | RQ1, follow the word | Dongheon |
| D | 2k steps of BC on correction demos (T3 and T1 aim correction, T4 grasp correction) | RQ1, precision | Dongheon (T3, T1), Jaemin (T4) |
| DH | D plus the stage-wise smoothness hinge, on the approach (T3, T1) or every stage (T4) | RQ2, smoothness | Jaemin (hinge), Dongheon (T1 run) |

The look pause (T3 only) is used when the base camera cannot tell the two targets apart. It is a deliberate stop and
is not scored for smoothness. On T1 and T4 there is no look pause.

## Headline results

| Task | Scenes | B0 | DH | DH vs B0 | Pre-registered verdict for DH |
| --- | --- | --- | --- | --- | --- |
| T3 toggle the red or blue switch | final test set, 200 scenes, 800 episodes per model | SR 0.550 | SR 0.873 | +0.323 [+0.281, +0.364] | met (SR vs D-T3 +0.000, approach jerk -35%, time unchanged) |
| T1 grasp the cap or the body | test2, 200 scenes, 1200 episodes per model | R2 SR 0.471 | R2 SR 0.579 | +0.108 [+0.072, +0.144] | not met (jerk -15% vs D-T1, target 20%) |
| T4 put the named cube in the left box | dev, 100 scenes x 3 colors, 300 episodes, 1 seed | SR 0.517 | SR 0.477 | -0.040 [-0.107, +0.030] | not met |

- T3 is the main result. The choice accuracy among single presses goes from chance (0.52) to 0.99, and on the whole
  motion without the look pause (test4, 3 seeds) DH-T3 has 76% lower dimensionless jerk than B0-T3 and 10% lower
  than D-T3. Jerk changes are 1 - exp(-d), d the paired median LDLJ difference.
- T1 is scored with R2 (a grasp on the bottle neck within 4 cm below the cap counts as a cap grasp). R2 was chosen
  after the results were seen, and the official numbers are reported beside it in [T1/README.md](T1/README.md).
- T4 is a negative result. The choice accuracy among placed cubes rises from 0.835 to 0.951 (+0.116
  [+0.062, +0.169]), but failed grasps of the right cube rise from 0.19 to 0.32, so success does not rise.

## One pattern across the three tasks

| | T3 | T1 | T4 |
| --- | --- | --- | --- |
| Choice deficit in B0 | large (accuracy 0.52) | small | medium (accuracy 0.835) |
| Choice after P / DH | 0.99 | already high | 0.95 |
| Precision correction | aim, worked | cap aim, worked | grasp, did not work |
| SR, DH vs B0 | +0.323 | +0.108 (R2) | -0.040 (n.s.) |
| Smoothness, DH vs B0 | jerk -76% | jerk +68% (re-aim stops) | roughness -9%, jerk mixed |

The preference loss fixes the choice where B0 has a choice deficit. Success follows only where the correction stage
fixes the precise motion. The smoothness hinge works where smooth reference demos exist (T3) and is weak where it is
fit to the organizers' demos (T4) or where the roughness is an extra corrective movement and not rough actions (T1).

## Caveats

- Every model is one training seed, except the T3 D155 stage (two seeds) in the set B table.
- T4 has no test-set runs. Its grasp-correction offsets were chosen from a diagnosis on the same dev scenes.
- T1 R2 and T4 choice accuracy are post-hoc metrics. The pre-registered metrics are reported next to them.
- Replays for the R2 rescore are not bit-exact across machines (pooled R2 rates move by at most 0.008).
- The scene sets differ between tasks and between some tables. Compare models only within one table.

## Folders

- [T3/README.md](T3/README.md) stages on set B, D-T3 and DH-T3 on test4 and on the final test set, smoothness.
- [T1/README.md](T1/README.md) official and R2 scores on test2, the test3 replication, smoothness, exploratory probes.
- [T4/README.md](T4/README.md) Jaemin's T4 results (B0, P, PH, DH and the last attempts).
- [NAMES.md](NAMES.md) names, run IDs and Hugging Face adapter names.

## Other team results (not part of this pipeline)

- Brian, issue branches #46 to #51 on the team fork: weight-space edit of P (language and vision update), RTC at
  chunk switches, official 50-step replanning, retry on stall, and the T2 three-way preference check
  (`results/*.md` on those branches).
- Josh, the T3 LoRA baseline recipe, smooth (spline) demos, paired demos, target view and the GMM motion prior
  (midterm report, `gmm_test/` on the `t3-lora-baseline` and `josh_temp` branches).

## Reproduce

- Models without training: `bash cfpo/share.sh fetch-models all` (needs `hf auth login` with read access to
  `cs593-metafine`). Evaluate with `tools/run_eval.py --policy-path outputs/cfpo/models/<adapter> --n-action-steps 25`.
- DH-T3: `cfpo/run.sh t3 dh` with `DH_FROM` set to P-T3 and the approach-only prior
  `final_study/priors/t3_c38ha_hinge_stage.npz` at lambda 0.2 (`final_study/README.md`, "T3 combined").
- DH-T1: `research/work/dh_t1/run.sh` (P-T1 + aim data + `final_study/train_cfpo_hinge.py`, lambda 0.2).
- DH-T4: `cfpo/run.sh t4 dh` with `DH_FROM` set to P-T4 (`final_study/README.md`, "T4 C38H-A").
- T1 R2 rescore: `research/work/t1/rescore/rescore.py run`, then `report`.
- Smoothness without the look pause: `research/work/figs/nolook.py`.
