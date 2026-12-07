# retry-on-stall: results

Task 3, `t3_d` merged, n_action_steps 25, torch seed 0, corallab4 (RTX 3090, beside the T2 training), branch `issue-51-retry-on-stall` at 22c0a4e (issue #51). Control = the parent's run `wt-wsp/eval_runs/official-replan-50/2026-12-05_070444` (scenes 0-99); retry = `eval_runs/retry-on-stall/2026-12-05_113954`. Calibration (Step 2, control files): eps = 5e-4 rad (K = 40 triggers in 30/32 failed, 10/168 successful; 1.5e-3 is the smallest eps catching 32/32, with 15/168), delta_scale = 0.0393 rad per unit command (measured median, p25-p75 0.0390-0.0394), p95 = [0.168, 0.343, 0.099, 0.570, 0.161, 0.677, 0.736]. Smoke (2 failed control scenes, 4 episodes): 3 episodes triggered (first_trigger 123/135/143), the 20 back-off steps moved the tool 200-243 mm (164-197 mm up). Intervals: 95% scene bootstrap, 2000 resamples, paired.

Table R1

| arm | scenes | SR [95% CI] | right / wrong / both / none | colour accuracy [95% CI] | episodes with a trigger | median completion time (solved) |
|---|---|---|---|---|---|---|
| control | 0-99 dev | 0.840 [0.79, 0.89] | 153 / 1 / 27 / 19 | 0.994 [0.98, 1.00] | n/a | 6.10 s |
| retry | 0-99 dev | 0.815 [0.76, 0.86] | 153 / 1 / 27 / 19 | 0.994 [0.98, 1.00] | 45 | 6.05 s |
| control | 100-199 fresh | not run (dev gate missed) | | | | |
| retry | 100-199 fresh | not run (dev gate missed) | | | | |

Table R2 (retry minus control)

| scenes | SR difference [95% CI] | accuracy difference [95% CI] | recovered | broken | triggers in episodes the control solved |
|---|---|---|---|---|---|
| 0-99 dev | -0.025 [-0.08, +0.04] | +0.000 [-0.02, +0.02] | 21 (3 with a trigger) | 26 (23 with a trigger) | 31 |
| 100-199 fresh | not run | | | | |

Table R3 (dev; control failures by the control's final tool z; recovered = retry succeeded)

| freeze height | control failures | recovered | share |
|---|---|---|---|
| above the switch (z > 0.103 m) | 15 | 10 | 0.67 |
| at press height (z <= 0.103 m) | 17 | 11 | 0.65 |

Verdict: FAIL. The dev gate is missed (retry SR 0.815 < 0.870, control 0.840), so Step 5 did not run; verdict from the dev scenes.

Caveat on recovered counts: episodes with no trigger (identical code path) still differ from the control (only 22 of 155 have the same length; 18 recovered and 3 broken among them), so the re-run itself is not bit-reproducible on this GPU and most "recovered" episodes in R3 are run-to-run variation, not the retry. Among the 45 triggered episodes, the retry recovered 3 and broke 23 (31 triggers fell in episodes the control solved; 15 of the broken ones still pressed the right slider but did not register success, consistent with the back-off pulling the arm off the switch during the press or the look pause).

The report should not include retry on stall in the final method; at most mention it as a tested inference-time option that did not help (dev SR -0.025, broken 23 vs recovered 3 among triggered episodes), with the 25-step setting noted and the 50-step submission setting untested.

Deviations: (1) delta_scale is the measured 0.0393 rad/unit, not the controller limit 0.1 (the arm moves 0.039 rad per unit command per control step; the clip at p95 dominates the back-off either way). (2) eps chosen from a fixed grid (1e-5 to 5e-3). (3) The branch was pushed from the Mac (corallab4 has no GitHub credentials), by fetching the corallab4 worktree branch. (4) Code committed before the dev run (so run.json records a clean commit), not only at Step 7. Exact dev command: `env -u LORA_BASE python tools/run_eval.py --task toggle_switch_table --seeds dagger/jobs/test3_seeds_200.json --n-seeds 100 --policy-path /home/shu4/Workspace/MetaFine/wt-wsp/outputs/cfpo/models/t3_d --mode understanding --n-action-steps 25 --torch-seed 0 --tokenizer-path /home/shu4/Workspace/MetaFine/models/paligemma-3b-pt-224 --runs-dir eval_runs/retry-on-stall --retry-on-stall --note "dev retry"`. Files changed: `tools/run_eval.py`, `tools/retry_stall.py` (new), `dagger/jobs/test3_seeds_100_199.json` (checked out, unused).
