# Results: choice following beyond T3, round 1 (choice-following-t2-baseline)

## Table R0: choice following per task (`tools/choice_report.py`)

Committed = exactly one option; `both`, `multi:*` and `none` are not committed. Choice accuracy = right / committed, w = wrong / committed, Wilson 95% intervals.

| task | K | episodes | committed | both or multi | none | commitment rate | choice accuracy [95% CI] | wrong-option share [95% CI] | source file |
|---|---|---|---|---|---|---|---|---|---|
| T1 grasp_part | 2 | 40 | 18 | 0 | 22 | 0.450 | 0.778 [0.548, 0.910] | 0.222 [0.090, 0.452] (4/18) | eval_runs/grasp_part/metafine_report.json |
| T2 grasp_move_mug (a) | 3 | 60 | 58 | 0 | 2 | 0.967 | 0.931 [0.836, 0.973] | 0.069 [0.027, 0.164] (4/58) | eval_runs/grasp_move_mug/metafine_report.json |
| T3 toggle_switch_table | 2 | 40 | 20 | 14 | 6 | 0.500 | 0.550 [0.342, 0.742] | 0.450 [0.258, 0.658] (9/20) | eval_runs/toggle_switch_table/metafine_report.json |
| T4 put_blocks_into_boxes | 3 | 60 | 42 | 0 | 18 | 0.700 | 0.857 [0.722, 0.933] | 0.143 [0.067, 0.278] (6/42) | eval_runs/put_blocks_into_boxes/metafine_report.json |
| T5 insert_letter | 4 | 80 | 4 | 0 | 76 | 0.050 | 1.000 [0.510, 1.000] | 0.000 [0.000, 0.490] (0/4) | eval_runs/insert_letter/metafine_report.json |
| T3 ours, seed 1001 | 2 | 200 | 116 | 63 | 21 | 0.580 | 0.457 [0.369, 0.547] | 0.543 [0.453, 0.631] (63/116) | eval_runs/pi0_toggle_switch_table_s1001/2026-11-03_165217/official/metafine_report.json |
| T3 ours, seed 1002 | 2 | 200 | 109 | 63 | 28 | 0.545 | 0.541 [0.448, 0.632] | 0.459 [0.368, 0.552] (50/109) | eval_runs/pi0_toggle_switch_table_s1002/2026-11-03_085912/official/metafine_report.json |

(a) Classifier diagonal only (the shipped report has no episodes): on "forward" the organizers' run has 19/20 success but 16/20 on the classifier's diagonal (3 left, 1 right), so at least 3 of its 4 "wrong" are off-axis successes.

## Table R1: T2 baseline (pi0 LoRA, 20k steps, 100 held-out scenes x 3 instructions)

Raw classifier confusion (rows instructed, columns classified mug motion):

| instructed | left | right | forward | none | SR |
|---|---|---|---|---|---|
| left | 84 | 3 | 1 | 12 | 0.830 |
| right | 3 | 87 | 0 | 10 | 0.860 |
| forward | 2 | 0 | 91 | 7 | 0.920 |
| all | | | | | 0.870 |

Episode scoring (plan Step 1; right includes off_axis_success, none includes ungrasped_bump):

| instructed | right | true_wrong | off_axis_success | ungrasped_bump | none | committed_clean | commitment rate | w = true_wrong / committed_clean [95% CI] |
|---|---|---|---|---|---|---|---|---|
| left | 83 | 3 (all to right) | 0 | 1 | 14 | 86 | 0.860 | 0.035 [0.012, 0.098] |
| right | 86 | 3 (all to left) | 0 | 0 | 11 | 89 | 0.890 | 0.034 [0.012, 0.094] |
| forward | 92 | 1 (to left) | 1 | 0 | 7 | 93 | 0.930 | 0.011 [0.002, 0.058] |
| all | 261 | 7 | 1 | 1 | 32 | 268 | 0.893 | 0.026 [0.013, 0.053] |

All 7 true_wrong episodes have env stage_id 0: the contact probe (`grasped_ever`) saw a handle grasp, but the env never scored the grasp stage. Run folder: eval_runs/pi0_grasp_move_mug_t2_b0/2026-12-05_133124 (`--runs-dir` added to the Step 7 command so the run sits under eval_runs/; nothing else changed).

**Verdict: FAIL** (T2 is not choice-limited under our recipe): sanity met (SR 0.870 >= 0.80, commitment rate 0.893 >= 0.85), and w = 7/268 = 0.026 [0.013, 0.053] < 0.03.

Round 2: on T2 the only wrong choices are the left/right mirror pair (3 each way) and one forward to left, all without an env-scored grasp, so T2 gives the K-way preference stage almost nothing to fix. If round 2 runs, it belongs on the pairs with a measured deficit: T3 red vs blue (w 0.46 to 0.54 across the organizer run and our seeds 1001 and 1002) and, next, T4 green and red (4/14 and 2/12 wrong among committed).
