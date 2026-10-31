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

Every arm is a fresh LoRA (r 16, all linear layers, 4000 steps, batch 4, lr 1e-4 to 1e-5) on top of
merged B0, evaluated unmerged on the 100 dev scenes x red/blue (Understanding, replan every 25, torch seed 0).

## Fixes after round 1 (2026-10-31)

Three problems were found in the round-1 recipe (details and evidence: `dagger/TODO.md`, items DAG-2,
DAG-5, DAG-12):

1. **Merged models are not the trained models.** `tools/merge_lora.py` adds the LoRA update into
   bf16 weights; `tools/check_merge.py` shows that for the 4000-step arms 45-55 % of the update's
   elements are rounded away (relative error 0.34-0.48; B0's 20k-step update: 0.11). Every arm is now
   evaluated and rolled out as its LoRA checkpoint, unmerged (`dagger/lora.py`; `tools/run_eval.py`
   and `dagger/rollout.py` accept a `pretrained_model` adapter folder). `bash dagger/run.sh eval NAME`
   re-evaluates an existing arm that way. B0 itself stays merged: it is the base every arm trains on.
2. **The expert re-opened a closed gripper.** The planner starts with an OPEN gripper command, so from a
   state where the policy had already closed the gripper the label was "open, back off, close"
   (31/42 P1 segments). `relabel.py --keep-gripper` keeps it closed.
3. **DAgger arms trained under different normalisation.** lerobot-train takes the normalisation stats
   from the training dataset, and the aggregate's stats differ from the original demos' (action std
   0.73-0.93x). `build_dataset.py aggregate --stats-from <original demos>` keeps B0's stats.

Arms `d`, `dkp`, `dcrop` keep the round-1 recipe (2 and 3 unfixed); `df`, `dkpf`, `dcropf` are the
fixed arms. `df` relabels the same round-1 branch states as `d` (both roll out B0).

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
