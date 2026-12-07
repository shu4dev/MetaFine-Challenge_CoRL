# weight-space-pairs-and-threshold: results

Setup as in the parent: Task 3, the first 100 scenes of `dagger/jobs/test3_seeds_200.json` (200 episodes per arm), n-action-steps 25, torch seed 0, corallab4 at commit f40d692; edited adapters are unmerged LoRA on the merged B0. Intervals are 95% scene-bootstrap intervals (2000 resamples of the 100 scenes), from `python cfpo/util.py gain t3` over all sixteen runs. Collapse thresholds from B0: SR < 0.370 or none share > 0.265. No arm is LOW-SAMPLE (fewest single presses: 63, in no_lang).

Table R1: seven new arms and nine reused parent arms

| arm | groups kept | scale | SR | right / wrong / both / none | accuracy [95% CI] | gain [95% CI] | flags |
|---|---|---|---|---|---|---|---|
| lang_expert | language, expert | 1 | 0.655 | 94 / 17 / 62 / 27 | 0.847 [0.78, 0.91] | 0.70 [0.54, 0.85] | - |
| no_lang | vision, expert, projections | 1 | 0.240 | 25 / 38 / 34 / 103 | 0.397 [0.30, 0.49] | -0.39 [-0.72, -0.14] | COLLAPSED (SR 0.240 < 0.370; none 0.515 > 0.265) |
| lang_vision | language, vision | 1 | 0.765 | 95 / 3 / 72 / 30 | 0.969 [0.93, 1.00] | 1.00 [0.89, 1.13] | - |
| s060 | all | 0.6 | 0.585 | 52 / 28 / 80 / 40 | 0.650 [0.56, 0.74] | 0.22 [-0.03, 0.44] | - |
| s070 | all | 0.7 | 0.615 | 63 / 13 / 76 / 48 | 0.829 [0.76, 0.90] | 0.66 [0.48, 0.83] | - |
| s080 | all | 0.8 | 0.690 | 98 / 9 / 64 / 29 | 0.916 [0.86, 0.96] | 0.87 [0.74, 0.99] | - |
| s090 | all | 0.9 | 0.735 | 127 / 10 / 36 / 27 | 0.927 [0.88, 0.96] | 0.90 [0.78, 1.00] | - |
| B0 (reused) | none (merged base) | 0 | 0.520 | 67 / 53 / 57 / 23 | 0.558 [0.51, 0.61] | 0 (by definition) | - |
| P (reused) | all | 1 | 0.685 | 128 / 4 / 28 / 40 | 0.970 [0.94, 0.99] | 1 (by definition) | - |
| vision (reused) | vision | 1 | 0.550 | 59 / 48 / 65 / 28 | 0.551 [0.50, 0.61] | -0.02 [-0.23, 0.14] | - |
| language (reused) | language | 1 | 0.655 | 76 / 19 / 68 / 37 | 0.800 [0.73, 0.87] | 0.59 [0.40, 0.76] | - |
| expert (reused) | expert | 1 | 0.280 | 44 / 35 / 25 / 96 | 0.557 [0.47, 0.65] | -0.00 [-0.28, 0.23] | COLLAPSED (SR 0.280 < 0.370; none 0.480 > 0.265) |
| projections (reused) | projections | 1 | 0.525 | 67 / 59 / 58 / 16 | 0.532 [0.48, 0.59] | -0.06 [-0.28, 0.11] | - |
| s050 (reused) | all | 0.5 | 0.540 | 50 / 38 / 79 / 33 | 0.568 [0.49, 0.65] | 0.02 [-0.20, 0.24] | - |
| s150 (reused) | all | 1.5 | 0.510 | 129 / 0 / 17 / 54 | 1.000 [1.00, 1.00] | 1.07 [1.02, 1.17] | COLLAPSED (none 0.270 > 0.265) |
| s200 (reused) | all | 2.0 | 0.375 | 105 / 2 / 18 / 75 | 0.981 [0.95, 1.00] | 1.03 [0.95, 1.12] | COLLAPSED (none 0.375 > 0.265) |

Table R2: the scale curve (all groups)

| scale | accuracy | gain [95% CI] | SR | none |
|---|---|---|---|---|
| 0 (B0) | 0.558 | 0 | 0.520 | 23 |
| 0.5 | 0.568 | 0.02 [-0.20, 0.24] | 0.540 | 33 |
| 0.6 | 0.650 | 0.22 [-0.03, 0.44] | 0.585 | 40 |
| 0.7 | 0.829 | 0.66 [0.48, 0.83] | 0.615 | 48 |
| 0.8 | 0.916 | 0.87 [0.74, 0.99] | 0.690 | 29 |
| 0.9 | 0.927 | 0.90 [0.78, 1.00] | 0.735 | 27 |
| 1.0 (P) | 0.970 | 1 | 0.685 | 40 |
| 1.5 | 1.000 | 1.07 [1.02, 1.17] | 0.510 | 54 |
| 2.0 | 0.981 | 1.03 [0.95, 1.12] | 0.375 | 75 |

Combination: PARTIAL. lang_expert misses the bar (gain 0.70 [0.54, 0.85] < 0.8, not flagged); no_lang shows no recovery (gain -0.39 [-0.72, -0.14] < 0.5, COLLAPSED, 63 single presses so not LOW-SAMPLE).

Threshold: GRADED. s070 has gain 0.66 [0.48, 0.83], inside (0.1, 0.9), with 76 single presses (not LOW-SAMPLE); s060, s080 and s090 are not inside, and the largest neighbouring accuracy jump (0.6 to 0.7: +0.179) is below the STEP size of 0.206 (half of P - B0 = 0.412).

Without a bar: lang_vision reaches gain 1.00 [0.89, 1.13] at SR 0.765, so the missing 41% of the language arm comes from vision, not from the expert (lang_expert 0.70). Over 0.6 to 0.9 the colour choice changes while SR rises (0.585 to 0.735) and none stays at 27 to 48; execution degrades only above full strength (none 54 at 1.5, 75 at 2.0).

The claim that the fix is a language-side change the action expert must be adapted to is not supported: the language and vision updates without any expert change recover the full gain at a higher SR than P (0.765 against 0.685), while the expert update without the language update collapses execution and drops accuracy below B0 (0.397). The fix is a vision-language change that B0's unchanged action expert executes, and its strength acts as a graded dial between 0.6 and 0.8 of the full update rather than a step.
