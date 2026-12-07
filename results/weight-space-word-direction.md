# weight-space-word-direction: results

Setup: Task 3 (toggle_switch_table), the first 100 scenes of `dagger/jobs/test3_seeds_200.json` with both colours (200 episodes per model), n-action-steps 25, torch seed 0, run on corallab4 (RTX 3090) at commit f40d692.
P and the edited arms are evaluated as unmerged LoRA on the merged B0 (`LORA_BASE=outputs/cfpo/models/t3_b0`); B0 is the merged model. Intervals are 95% scene-bootstrap intervals (2000 resamples over the 100 scenes).
Sanity bar: PASS. P accuracy is 0.970 (>= 0.85), and P - B0 = 0.970 - 0.558 = 0.412 (>= 0.25).

Table R0: the t3_p update (B0 to P) by module group (r 16, lora_alpha 8, scaling 0.5)

| group | modules | update norm | share of squared norm |
|---|---|---|---|
| vision (SigLIP, incl. multi_modal_projector) | 163 | 3.7807 | 10.8% |
| language model (incl. lm_head) | 127 | 9.4096 | 66.8% |
| action expert | 127 | 5.4419 | 22.3% |
| projections | 5 | 0.3081 | 0.1% |
| all | 422 | 11.5127 | 100% |

Table R1: nine models, 200 episodes each

| arm | groups kept | scale | SR | right / wrong / both / none | accuracy [95% CI] | gain [95% CI] | flags |
|---|---|---|---|---|---|---|---|
| B0 | none (merged base) | 0 | 0.520 | 67 / 53 / 57 / 23 | 0.558 [0.51, 0.61] | 0 (by definition) | - |
| P | all | 1 | 0.685 | 128 / 4 / 28 / 40 | 0.970 [0.94, 0.99] | 1 (by definition) | - |
| vision | vision | 1 | 0.550 | 59 / 48 / 65 / 28 | 0.551 [0.50, 0.61] | -0.02 [-0.23, 0.14] | - |
| language | language | 1 | 0.655 | 76 / 19 / 68 / 37 | 0.800 [0.73, 0.87] | 0.59 [0.40, 0.76] | - |
| expert | expert | 1 | 0.280 | 44 / 35 / 25 / 96 | 0.557 [0.47, 0.65] | -0.00 [-0.28, 0.23] | COLLAPSED (SR 0.280 < 0.370; none 0.480 > 0.265) |
| projections | projections | 1 | 0.525 | 67 / 59 / 58 / 16 | 0.532 [0.48, 0.59] | -0.06 [-0.28, 0.11] | - |
| s050 | all | 0.5 | 0.540 | 50 / 38 / 79 / 33 | 0.568 [0.49, 0.65] | 0.02 [-0.20, 0.24] | - |
| s150 | all | 1.5 | 0.510 | 129 / 0 / 17 / 54 | 1.000 [1.00, 1.00] | 1.07 [1.02, 1.17] | COLLAPSED (none 0.270 > 0.265) |
| s200 | all | 2.0 | 0.375 | 105 / 2 / 18 / 75 | 0.981 [0.95, 1.00] | 1.03 [0.95, 1.12] | COLLAPSED (none 0.375 > 0.265) |

No arm is LOW-SAMPLE: the fewest single presses is 79, in expert. Collapse thresholds from B0 are SR < 0.370 or none share > 0.265.

Locate: PARTIAL. No single-group arm reaches a gain of 0.8, so the result is not LOCALIZED. The language arm reaches 0.59 [0.40, 0.76], which is >= 0.5, so it is not NON-LOCALIZED either. Vision (-0.02) and projections (-0.06) revert cleanly to B0 (SR 0.550 and 0.525 against 0.520). The expert arm keeps B0-level accuracy (gain -0.00) but is COLLAPSED (SR 0.280, none 96 of 200). The prediction that the action expert carries the gain is not supported.

Dial: FAIL. Accuracy is non-decreasing over scale 0, 0.5 and 1 (0.558, 0.568, 0.970), but the scale-0.5 gain is 0.02 [-0.20, 0.24], outside the 0.2 to 0.9 bar. Without a bar: scale 1.5 gives accuracy 1.000, SR 0.510, 17 both-presses, COLLAPSED. Scale 2.0 gives accuracy 0.981, SR 0.375, 18 both-presses, COLLAPSED.

For moving the adapter to another task: no single module group carries the colour fix (the language-model update alone recovers about 60% of it, and the expert update alone breaks execution), so a transfer would have to carry at least the language-model and expert updates together, a pairing this plan did not test. The fix also behaves like a threshold, not a dial (half strength gives nothing, and 1.5x or 2x keeps the accuracy but adds "none" failures), so a transferred update should be used at full strength and re-checked for execution.
