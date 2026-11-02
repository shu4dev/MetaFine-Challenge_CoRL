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

## Files

- `expert.py`: `toggle_switch_look`, a drop-in for the planner: `dagger/relabel.py --expert look.expert:toggle_switch_look`.
- `scenes.py`: frames at the look pose in the format `dagger/probe.py` caches its scenes in.
- `run.sh`: the experiment. The data, training, evaluation, probes and videos reuse `dagger/`.
- `work/`: git-ignored data of this experiment.
