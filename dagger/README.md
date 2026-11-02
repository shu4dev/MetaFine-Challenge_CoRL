# T3 DAgger x observation hints

Does the T3 pi0 baseline (B0, `tools/t3_lora_baseline.sh`, Understanding SR 0.62) press the instructed
slider more often when it gets (a) expert corrections on the states it visits itself (DAgger) and
(b) a better view of the 3 px sliders (keypoint or high-resolution crop)?

| Arm | DAgger | Hint | Command |
|---|---|---|---|
| `b0` | | | `b0-train` or `b0-merge` (reference) |
| `b1` | | | `base b1` (control: same extra training on the original demos) |
| `kp` | | keypoint | `base kp` |
| `crop` | | crop | `base crop` |
| `d` | yes | | `round d 1`, `round d 2` (round-1 recipe) |
| `dkp` | yes | keypoint | `round dkp 1`, `round dkp 2` (after `base kp`; round-1 recipe) |
| `dcrop` | yes | crop | `round dcrop 1`, `round dcrop 2` (after `base crop`; round-1 recipe) |
| `df`, `dkpf`, `dcropf` | yes | as above | `round df 1` ...: gripper and normalisation fixed |
| `bc`, `bckp`, `bccrop` | no (fresh expert demos, same budget) | none / keypoint / crop | `bc bc` ... |

Every arm is a fresh LoRA (r 16, all linear layers, 4000 steps, batch 4, lr 1e-4 to 1e-5) on top of
merged B0, merged, and evaluated on the 100 dev scenes x red/blue (Understanding, replan every 25, torch seed 0).

## Fixes after round 1 (2026-10-31)

Three suspected problems in the round-1 recipe were checked (details and evidence: `dagger/TODO.md`,
items DAG-12, DAG-2, DAG-5); two were real:

1. **Checked, not a problem: merging LoRA into bf16.** `tools/merge_lora.py` adds the update into bf16
   weights, and `tools/check_merge.py` shows that 45-55 % of a 4000-step arm's update elements are
   rounded away (relative weight error 0.34-0.48; B0's 20k-step update 0.11). The actions barely
   change, though: on 12 dev first frames with fixed noise, merged vs unmerged (`dagger/lora.py`)
   differ by 0.002-0.003 (mean |action| 0.28), about a tenth of what the arm's training changed
   (0.017-0.023), and the change keeps its direction (cosine 0.97-1.00) and size (ratio 1.01-1.08)
   for b1 and dkp r1. Arms stay merged; `tools/run_eval.py --policy-path` and `dagger/rollout.py`
   also accept a LoRA checkpoint folder and then load it unmerged.
2. **The expert re-opened a closed gripper.** The planner starts with an OPEN gripper command, so from a
   state where the policy had already closed the gripper the label was "open, back off, close"
   (31/42 P1 segments). `relabel.py --keep-gripper` keeps it closed.
3. **DAgger arms trained under different normalisation.** lerobot-train takes the normalisation stats
   from the training dataset, and the aggregate's stats differ from the original demos' (action std
   0.73-0.93x). `build_dataset.py aggregate --stats-from <original demos>` keeps B0's stats.

Arms `d`, `dkp`, `dcrop` keep the round-1 recipe (2 and 3 unfixed); `df`, `dkpf`, `dcropf` are the
fixed arms. Their round 1 relabels the same round-1 branch states as `d` / `dkp` / `dcrop` (the
rollout policies B0 / kp / crop are the same), so the fixed and unfixed arms differ only in the labels
and the normalisation.

## Diagnosis (`bash dagger/run.sh diag`, `dagger/diagnose.py`)

Measured on the round-1 evaluations and labels (2026-10-31):

- **What "none" episodes are.** Not a pause at the planner's pre-grasp pose (no episode ends there) and not
  colour confusion: the gripper ends lined up with the *target* slider (sideways offset ~0; the other slider
  is 3.1 cm to the side), has done the push motion (+3 cm along the push direction), but about **1.1 cm too
  high** (a successful press ends at depth 0 and +2 cm), then holds still with the gripper closed. The push
  passed over the slider knob. B0 has 22 such episodes, the DAgger arms 34-43.
- **What the expert does near the slider.** From branch states closer than the pre-grasp point (within 4 cm
  of the target; ~40 % of all segments, mostly `before_wrong`), the planner first moves 1.0-1.4 cm up/back
  to the pre-grasp pose in ~55 % of segments (60-70 % of `before_wrong` ones) and only then comes down. That
  is the likely source of the higher pushes; the gripper fix does not change it, the near-slider expert
  (TODO DAG-3) would.
- **Gripper fix.** Segments that re-open the gripper: 63-69 % (round-1 recipe) -> 0 % (fixed arms); expert
  segments that end with both sliders toggled: 12-14 -> 0-3 per arm.

## Equal-budget behaviour-cloning control (`bash dagger/run.sh bc bc|bckp|bccrop`)

b1 only controls for more training on the same 200 demos; a DAgger arm also gets ~33k frames of new expert
labels. The BC arms get the same number of expert frames as fresh planner demos from the reset states of the
DAgger job scenes (r1 + r2 jobs, 400 candidates, ~99 frames each, a random subset matched to df's round-1
segment frames), with the same normalisation and recipe as the fixed DAgger arms. DAgger vs BC then isolates
"labels on the policy's own states" from "more expert data".

## Verification and probes (2026-11-01)

**Did the official SR improve over Josh's baseline B0?** (`bash dagger/run.sh verify`, `dagger/significance.py`)
The dev scenes chose the hints and arms, so the claim is tested on 200 held-out scenes
(`dagger/make_test_seeds.py`: planner-solvable for both colours like the dev seeds, disjoint from every seed used
so far) x red/blue = 400 episodes per run. B0 gets two torch seeds (it is one fixed model); bckp gets three
training seeds (`TRAIN_SEED`, same data, new LoRA init and data order) to include training variance; b1 and
dkpf r2 one run each. Episodes are paired by scene and instruction; the success difference gets a bootstrap 95 %
CI over scenes and a scene-level sign-flip p value, for the official success and for right-only.

**Where is red/blue lost?** (`bash dagger/run.sh probe`, `dagger/probe.py`) On the first frame of the
held-out scenes, linear probes read (1) the red slider's side from the SigLIP tokens Gemma receives, (2) the
instructed slider's side from Gemma 2B's hidden states layer by layer (image features alone are at 50 % by
construction, since every scene appears with both instructions), and (3) the instructed side from the action
chunk; plus the action change from swapping the colour word or the keypoint, and a word-vs-keypoint conflict test.

## Verification on held-out scenes (2026-11-02, `bash dagger/run.sh verify`)

200 test scenes x red/blue (400 episodes per run), episodes paired by scene and instruction:

| model | runs | official SR | right-only | right/wrong/both/none |
|---|---|---|---|---|
| B0 (Josh's baseline) | 2 torch seeds | 0.505, 0.522 -> 0.514 | 0.290 | ~116/113/119/53 |
| b1 | 1 | 0.477 | 0.300 | 120/121/102/57 |
| bckp | 3 training seeds | 0.623, 0.642, 0.637 -> 0.634 | 0.485 | ~194/45/108/53 |
| dkpf r2 | 1 | 0.630 | 0.438 | 175/71/108/46 |

bckp vs B0: official SR +0.120 [+0.080, +0.162], p = 0.0001 (all 6 run-pair McNemar tests p <= 0.003);
dkpf r2 vs B0: +0.116 [+0.064, +0.168], p = 0.0001; b1 vs B0: -0.036 [-0.087, +0.016], p = 0.18.
The dev scenes overstated B0 (0.605 there).

## Pieces

- `hints.py`: the two hints, shared by training, rollouts and evaluation. From the scene's first
  base frame `tools/target_mask.find_target` locates both sliders. **keypoint** appends 4 numbers to the
  state (instructed slider position, instructed-minus-other offset). **crop** puts a live 96 px crop of
  the 512 px base frame (2.3x zoom, centred between the sliders, no marker) in pi0's unused third image slot.
- `rollout.py`: runs a policy on fresh scenes exactly like the official eval and stores the env
  state at every step.
- `branches.py`: picks up to 3 states per episode to label: 10 steps before the wrong slider is
  toggled, 10 steps before the gripper reaches the sliders, random ones. Clean successes get one
  random branch with probability 0.5.
- `relabel.py`: restores each state in a `pd_joint_pos` env (same seed and colour) and lets the
  demo planner (`core.skill.toggle_switch`) finish the task, then replays it to `pd_joint_delta_pos`
  + RGB like the original demos.
- `build_dataset.py`: segments to a LeRobot dataset, aggregated with the 200 original demos, plus
  a per-episode scene table (`t3_scenes.json`) for the hints.
- `train.py`: `lerobot-train` with the hint added in the forward pass (`T3_HINT`, `T3_SCENES`).
- `analyze.py`: SR, right / wrong / both / none, right-only rate, single-press accuracy and
  McNemar tests against B0. `run.sh compare` runs it on every eval.
- `jobs/r1.txt`, `jobs/r2.txt`: 100 fresh scenes x red/blue per round (not training, not dev seeds).

Everything the scripts write goes to `dagger/work/` (git-ignored), checkpoints to `outputs/`,
evaluations to `runs/`.

## Order

```bash
bash dagger/run.sh b0-train            # ~8-9 h; or: bash dagger/run.sh b0-merge <adapter dir>
bash dagger/run.sh prepare
bash dagger/run.sh p1                  # go / no-go: planner and replay success from B0's states
bash dagger/run.sh base b1
bash dagger/run.sh base kp
bash dagger/run.sh base crop
bash dagger/run.sh round d 1
bash dagger/run.sh round dkp 1
bash dagger/run.sh round dcrop 1
bash dagger/run.sh compare
```

`p1` passes when most branches end in a replayed expert segment (`[relabel] ALL ... replay`
column, aim for 80 % or more) and few leave the other slider toggled. `round` reruns skip finished
steps (rollouts, labels, datasets, checkpoints) and only repeat the evaluation.

Measured on trossen (RTX 5090 Laptop 24 GB): training 1.95 s/step at batch 4 with gradient
checkpointing (peak ~11 GB; without checkpointing batch 4 runs out of memory), so 4000 steps take
about 2.2 h and B0's 20k steps about 11 h. Merging takes under a minute; a 300-step evaluation or
rollout episode about 10 s; relabelling about 15 s per branch per process.

The env needs the lerobot transformers fork (4.53.3, `fix/lerobot_openpi`): lerobot 0.4.4's pi0
refuses PyPI transformers 4.57.0, which `requirements/lock-linux-cu124.txt` pins.
