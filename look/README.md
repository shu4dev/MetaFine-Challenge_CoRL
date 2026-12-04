# T3 "look, then choose": an expert the learner can imitate

## Why

The demo planner (`core/skill.py` toggle_switch) reads the instructed slider's position from the simulator and
heads straight for it. The learner cannot see that information at the start of an episode:

- in the base camera the switch is ~40 x 47 px of the 512 px frame and the two slider centres are ~9 px apart, i.e.
  ~4 px at pi0's 224 px input. Both usually fall in the same 14 px SigLIP patch;
- in the wrist camera the switch is still far away.

The planner is a *privileged* expert. Imitating it means producing target-dependent motion from observations that
do not contain the target. The policy compromises by aiming between the sliders and pressing both. The round-1
probes show the same thing: Gemma 2B's states carry no trace of which side the instructed slider is on, and B0's
actions ignore the colour word.

DAgger does not remove this gap: its labels come from the same all-knowing expert. In this project it fixed the
stall failures but not the colour choice.

## Idea

Let the expert gather the information first, in a way the learner can copy:

```
straight (planner):  start -(RRT)-> pre-grasp 4 cm above the INSTRUCTED slider -> close -> descend -> push 2.2 cm -> hold
look (look/expert):  start -(RRT)-> LOOK pose 8 cm above the MIDPOINT of both sliders -> close -> hold still 30 steps
                     -> pre-grasp above the instructed slider -> descend -> push 2.2 cm -> hold
```

- Up to the look pose the motion is the same for both instructions.
- At the look pose the wrist camera shows both colours clearly. At pi0's 224 px input, from 6-10 cm above, the
  sliders are ~15-25 px apart (`dagger/work/videos/look_feasibility.png`).
- The pause lasts longer than one action chunk (the evaluation replans every 25 steps). So a policy imitating it
  predicts the target-dependent motion from a frame where it can see the colours.

## Experiment

Two arms trained the same way (B0 + fresh LoRA, 4000 steps, the original demos' normalisation stats, no hint).
Both use the same 400 start states: the reset states of the DAgger job scenes (`dagger/jobs/r1.txt`, `r2.txt`),
already made for the BC control.

| arm | data |
|---|---|
| `t3_straight` | the planner's usual demos from those start states (the BC control's, all usable ones) |
| `t3_look` | look demos from the same start states |

Neither arm includes the 200 original demos, so the arms differ only in the expert's behaviour. They are evaluated
on the dev scenes and the held-out test scenes (`dagger/jobs/test_seeds_200.json`) for SR, right-only and
single-press accuracy. The probes are re-run at the look pose (`look/scenes.py` -> `dagger/probe.py`): is the
instructed side readable from the wrist tokens, Gemma's states and the next actions, and do the actions change with
the colour word? The videos show the same episodes for look, straight and B0.

```bash
bash look/run.sh all       # data (~30 min), 2 x train + eval (~5 h), test, probe, videos, significance
```

Results land in `dagger/work/runs.tsv` (names `t3_look`, `t3_straight`; `bash dagger/run.sh compare`),
`look/work/probe/report.txt`, `look/work/significance_test.txt` and `dagger/work/videos/`.

## Reading the result

- **look > straight** on right-only / accuracy without any hint: the gap was the expert's privilege, and an
  information-gathering expert closes it without a hand-made detector.
- **look ≈ straight**: the policy has the view but does not use it. The look-pose probes say where it stops: the
  wrist tokens, Gemma, or the actions. Next steps are longer training, or a loss that ties actions to the word.
- Episodes get ~35 steps longer. T3 scores success only, within 300 steps.

## Results (2026-11-02)

Held-out test scenes (200 x red/blue = 400 episodes per run; `dagger/significance.py`):

| model | official SR | right/wrong/both/none | single-press accuracy |
|---|---|---|---|
| B0 (2 torch seeds) | 0.514 | 116/113/119/53 | 0.51 |
| `t3_straight` | 0.505 | 114/108/117/61 | 0.51 |
| `t3_look` | 0.463 | 116/98/97/89 | 0.54 |

look vs straight: SR -0.043 [-0.102, +0.018], p = 0.19; right-only +0.005, p = 0.94. The look policy *does* imitate
the look: 77 % of its episodes reach the look pose (others ~30 %, passing by), 51 % stay there >= 25 steps
(at least one replanning with the clear wrist view). Even those choose at chance (single-press accuracy 0.538, n = 204).
It also waits more when unsure (none 61 -> 89; 83-91 % of none/wrong episodes end standing still).

Probes at the look pose (300 held-out scenes; `look/work/probe/report.txt`):

| | B0 | straight | look |
|---|---|---|---|
| wrist tokens -> which side the red slider is on | 1.00 | 1.00 | 1.00 |
| Gemma 2B (layers 3-15, colour-word token) -> which side the INSTRUCTED slider is on | 0.97-0.99 | 0.98-0.99 | 1.00 |
| action chunk, steps 0-25 / 25-50 -> instructed side | 0.50 / 0.50 | 0.50 / 0.50 | 0.49 / 0.50 |
| action change from swapping the colour word, relative to a new noise sample | 0.13 / 0.19 | 0.09 / 0.11 | 0.20 / 0.15 |

At the first frame (`dagger/work/probe`), Gemma's states are at chance (0.45-0.56), because the sliders are 4 px apart
there. Once the view is clear, the language model binds the word to the slider (~100 %), in every model, B0
included. The action expert ignores it. So the bottleneck at the look pose is not perception and not grounding
inside the VLM: it is the path from the VLM's representation to the actions. The keypoint hint works (single-press
accuracy 0.81, test) because it enters the action expert directly through the state token. The natural next step
is a *learned* keypoint: a small head that reads the target position from Gemma's states (supervised by the
simulator) and feeds it to the state instead of the hand-made colour detector.

## Fixing the VLM -> action path (2026-11-02)

Two runs on the same look data, both B0 + fresh LoRA, no hint:

- `t3_look12k`: 12000 steps instead of 4000 (is it the amount of training?);
- `t3_lookc`: 4000 steps plus the colour-word contrastive loss (`T3_CONTRAST=0.05`, `gmm_test/contrast`): the flow
  loss with red <-> blue swapped in the prompt must be at least 0.05 higher than with the right word (is it the
  training signal?). In training the gap grew from 0.000 to 0.26 (wrong 0.32 vs right 0.06, steps 3500-4000).

Held-out test (400 episodes each; `dagger/significance.py`; single-press accuracy = right / (right + wrong)):

| model | official SR | right/wrong/both/none | single-press accuracy | reaches look pose / dwells >= 25 |
|---|---|---|---|---|
| B0 | 0.514 | 116/113/119/53 | 0.51 | 0.30 / 0.00 |
| `t3_look` (4k) | 0.463 | 116/98/97/89 | 0.54 | 0.77 / 0.51 |
| `t3_look12k` | **0.557** | 156/86/91/67 | 0.645 (0.71 when it dwelt) | 0.87 / 0.60 |
| `t3_lookc` | 0.350 | 150/**14**/28/208 | **0.915** | 0.38 / 0.21 |
| `t3_bckp` (keypoint, reference) | 0.634 | | 0.81 | |

- look12k vs look: SR +0.095 [+0.033, +0.158], p = 0.005; vs B0: SR +0.044, p = 0.16; right-only +0.100, p = 0.001.
- lookc vs B0: SR -0.164, p = 0.0001; right-only +0.085, p = 0.009.

Probes at the look pose (`look/work/probe/report2.txt`):

| | look (4k) | look12k | lookc |
|---|---|---|---|
| action chunk 0-25 / 25-50 -> instructed side | 0.49 / 0.50 | 0.83 / 0.75 | **0.96** / 0.79 |
| word swap vs noise, steps 0-25 / 25-50 | 0.20 / 0.15 | 0.72 / 0.48 | **0.90** / 0.51 |
| Gemma layer 15, slider image token -> instructed side | 0.65 | 0.99 | 1.00 |

Both runs open the path from the VLM to the actions, which was closed in every earlier model. More training opens it
part way. The contrastive loss opens it almost fully: lookc picks the instructed slider in 91.5 % of single presses,
more than the hand-made keypoint (0.81), without any detector. In both runs the instruction now also reaches the
slider's image tokens in the later Gemma layers.

But lookc loses motor precision, and its SR drops. Its 208 `none` episodes end aligned with the instructed slider
(across the sliders -0.2 cm off), ~1 cm above it, and 4.2 cm off along the slide axis (others ~2 cm). So it chose
the right slider and then missed the lever. It rarely stops at the look pose (0.38); it commits early and still gets
the side right (0.89 without a dwell). Likely cause: the hinge acts on every frame, including the approach, the
descent and the push, where the right action does not depend on the word. That part of the term cannot be satisfied,
and it competes with the flow loss (main loss 0.062 at 4k vs 0.052 for look12k at the same step). Next: a weaker
weight (`CONTRAST_LAMBDA` 0.1-0.3), or the term only on frames whose expert action depends on the instruction, and/or
more steps.

Why lookc misses the lever: it reopens the gripper. In 52 % of its test episodes the gripper opens again after closing
(B0 1 %, look12k 0 %; the demos never reopen it), 2-3 times, up to ~5 cm wide, on the way to the slider (1-6 cm
above it), and mostly closes again. It happens in 63 % of the `none` episodes and 29 % of the `right` ones; in
`none` the TCP never gets below ~1 cm above the lever (only 38 % reach the lever's height, `right` 89 %) and then
slides along the push axis above it. At the look pose itself it does not open (probe chunks). Suspected mechanism:
flipping the +-1 gripper command is the cheapest way to raise the wrong word's flow loss.

But the reopening is not why it misses. With the gripper latched closed at evaluation (`tools/run_eval.py
--latch-gripper`, `t3_lookc@test@latch`): SR 0.315 (lookc 0.350), 132/27/30/211, and the `none` episodes look the
same: 33 % reach the lever's height, lowest point 1.1 cm above it, push ending 3.9 cm along the axis (lookc 38 %,
1.1, 4.0). So the arm itself stops ~1 cm short of the lever on the approach axis and pushes over it; the reopening
goes with those episodes but does not cause them. What is left: the depth of the final descent.

A weaker weight does not keep the word. Same data and margin, 4000 steps (test; `look/work/probe/report3.txt`):

| CONTRAST_LAMBDA | SR | right/wrong/both/none | single-press acc. | gap L_wrong - L_right, steps 3500-4000 | action probe 0-25 | word/noise 0-25 |
|---|---|---|---|---|---|---|
| 0 (`t3_look`) | 0.463 | 116/98/97/89 | 0.54 | | 0.49 | 0.20 |
| 0.1 (`t3_lookc01`) | 0.495 | 98/96/122/84 | 0.51 | 0.005 | 0.52 | 0.34 |
| 0.3 (`t3_lookc03`) | 0.492 | 125/106/102/67 | 0.54 | 0.014 | 0.61 | 0.52 |
| 1 (`t3_lookc`) | 0.350 | 150/14/28/208 | 0.915 | 0.258 | 0.96 | 0.90 |

The word's effect on the actions grows with the weight, but below 1 the gap never reaches the margin (0.05) in 4000
steps, and the choice stays at chance. Only at 1 does the policy bind the word, and then its flow loss suffers from
the start (L_right 0.22 vs 0.10 in steps 0-500). So the weight is not the knob. The remaining test is whether the
precision loss comes from the targets on which the word cannot matter: the masked variant, at weight 1.

Masked variant (`dagger/contrast.py`, `CONTRAST_DIVERGE`): `look/contrast_mask.py` finds, in every look demo, the
frame where the arm leaves the look pose after its 37-step pause (all 350 episodes; median frame 72 of ~143). The
two words are compared only on the target steps at or after that frame: 48 % of the (frame, chunk step) targets.
The other 52 % (the approach and the pause, identical for both words) get only the flow loss.

```bash
python look/contrast_mask.py look/work/look/dataset      # -> look/work/look/dataset/t3_diverge.json
T3_CONTRAST=0.05 CONTRAST_DIVERGE=$PWD/look/work/look/dataset/t3_diverge.json bash dagger/run.sh train t3_lookm ...
```

The first version (`t3_lookm` 4k, `t3_lookm12k` 12k; commits before 8e693e1) diverged. It averaged each sample's
gap over its masked steps only, so a sample whose chunk just reaches the diverge frame put its whole hinge on 1-2
nearly motionless steps. That is up to 50 x the per-element gradient of the unmasked loss, on targets where a 0.05
gap is hardly possible. Grad norm at step 100 was 0.40 (unmasked 0.05) and rose to 4-17; the main loss stayed at
2-50 (normal: ~0.05). Test results of the broken models: `t3_lookm` SR 0.060 (27/6/8/359); `t3_lookm12k` SR 0.343
(152/**5**/23/220, single-press accuracy 0.97, 0.99 after a dwell, but 220 `none` episodes that hover ~4 cm above
the sliders and never descend). Even a model whose flow loss is broken binds the word once the contrast reaches it.
Fixed in 8e693e1: each sample's hinge is weighted by its share of masked steps (n_b / H). A 500-step smoke with
run.sh's arguments: loss 0.150, grad norm 0.079 at step 500 (unmasked 0.184 / 0.055; broken 2.72 / 12.2).

### Results (2026-11-04)

| model (test, 400 episodes) | SR | right-only | right/wrong/both/none | single-press acc. | `none`: reach lever height / lowest point |
|---|---|---|---|---|---|
| B0 | 0.505 | 0.285 | 114/113/118/55 | 0.50 | 58 % / 0.8 cm |
| `t3_look12k` | 0.557 | 0.390 | 156/86/91/67 | 0.64 | |
| `t3_lookc` (contrast 4k) | 0.350 | 0.375 | 150/14/28/208 | 0.915 | 38 % / 1.1 cm |
| `t3_lookm2` (masked contrast 4k, fixed) | 0.415 | 0.403 | 161/20/54/165 | 0.89 | 51 % / 1.0 cm |
| `t3_lookc_ft` (lookc + BC 2k) | 0.512 | 0.545 | 218/12/39/131 | 0.948 | 34 % / 1.1 cm |
| **`t3_lookc_ft6k`** (lookc + BC 6k) | **0.618** | **0.603** | 241/10/59/90 | **0.960** | 41 % / 1.1 cm |
| `t3_lookm2_ft` (lookm2 + BC 2k) | 0.438 | 0.417 | 167/12/73/148 | 0.93 | 53 % / 0.8 cm |
| `t3_lookca` (contrast, arm dims only) | 0.000 | | 3/1/0/396 | | diverged |

- **`t3_lookc_ft`**: lookc's merged model as B0, then 2000 steps of plain flow loss on the same data
  (`B0=$PWD/outputs/t3_lookc/checkpoints/004000/merged_model STEPS=2000 bash dagger/run.sh train t3_lookc_ft
  look/work/look/dataset none`). The BC steps keep the word (acc. 0.948, wrong 12) and recover much of the precision:
  `none` 208 -> 131, right-only 0.375 -> 0.545, the best of every T3 model so far (vs lookc +0.170 [+0.107, +0.230],
  p = 0.0002; vs B0 +0.255 [+0.198, +0.312], p = 0.0002; official SR equal to B0's, because B0's `both` counts).
  The remaining `none` episodes fail as lookc's did: the descent stops ~1.1 cm above the lever and the push slides over it.
  Final main loss 0.042-0.045 (lookc 0.062 at 4k, look12k 0.052). So contrast first, then BC: the word binds in the
  contrast phase and stays when the contrast is removed.
- **`t3_lookc_ft6k`** (the same with `STEPS=6000`; main loss 0.038 at 6k): `none` 208 -> 131 -> 90 with 0 / 2k / 6k BC
  steps, the word kept (acc. 0.960, wrong 10). The first T3 model whose official SR is above B0's: +0.104
  [+0.045, +0.164], p = 0.002; right-only +0.312 [+0.250, +0.371], p = 0.0002. Against BC alone with more steps
  (`t3_look12k`, 12k vs 4k + 6k): official SR +0.060 [+0.000, +0.120], p = 0.07; right-only +0.212 [+0.150, +0.273],
  p = 0.0002. Against `t3_lookc_ft`: official +0.105, p = 0.004; right-only +0.058, p = 0.09. `both` rises with the
  BC steps (28 -> 39 -> 59). One training seed so far.
- `t3_lookm2_ft` (lookm2 + BC 2k): no better than lookm2 (+0.022, p = 0.51) and below lookc_ft (right-only -0.128,
  p = 0.0002), with the word kept as well (acc. 0.93) but more `none` (148) and `both` (73). Why the masked start
  fine-tunes worse is open.
- `t3_lookm2` (masked, n_b / H fix): stable (main loss 0.055, grad norm ~0.1-0.2), but neither better precision nor
  better choice than lookc (SR +0.065 [-0.003, +0.133], p = 0.064; right-only +0.028, p = 0.47). It never reopens its
  gripper. Masking the targets the word cannot change did not buy the precision back.
- `t3_lookca` (`CONTRAST_DIMS=7`, unmasked, weight 1): diverged from the first few hundred steps (main loss 1.2 at
  step 250, 7-46 from step 1000; grad norm 4-16). lookc (the teammate's loss: all 8 dims, unmasked, same per-sample
  hinge, differing only in the padded steps) was stable, as was lookm2 (this code, 8 dims, masked). Reading: on the shared part of each demo the 0.05 gap cannot come from
  the observation; with the gripper dimension in the mean, flipping the gripper command was where lookc found it
  cheaply; without it, the arm joints must be pushed apart, and the flow loss breaks.

## Files

- `expert.py`: `toggle_switch_look`, a drop-in for the planner: `dagger/relabel.py --expert look.expert:toggle_switch_look`.
- `contrast_mask.py`: the diverge frame of every look demo, for the masked contrastive loss (`dagger/contrast.py`).
- `scenes.py`: frames at the look pose in the format `dagger/probe.py` caches its scenes in.
- `run.sh`: the experiment. The data, training, evaluation, probes and videos reuse `dagger/`.
- `work/`: git-ignored data of this experiment.
