# CFPO: counterfactual preference optimization for π0 (T3, T1)

`cfpo/` contains the full training pipeline of the final T3 and T1 models
as one script. CFPO trains π0 to follow the instruction word. It uses
preference pairs in which the simulator's motion planner, starting from the
same state, acts on the instructed target and on the other target.

There are two entry points:

- **Use the trained models.** Download the evaluated models and watch
  rollouts or run held-out evaluations in a browser viewer. No training is
  needed (section 2).
- **Reproduce the training.** Data setup → data generation → training →
  evaluation, one command per step. T1 and T3 use the same commands with a
  different task name (sections 3 to 6).

```bash
bash cfpo/share.sh fetch-models all && python cfpo/viewer.py   # trained models + viewer
bash cfpo/run.sh t3 all      # train: B0 -> P -> D -> held-out evaluation -> results table
bash cfpo/run.sh t1 all      # train: B0 -> P -> held-out evaluation -> results table
```

## Results

**T3 (press the red or blue slider)**

- Held-out scenes: 200 scenes (`dagger/jobs/test3_seeds_200.json`) that were
  never used for training or model selection.
- One run is 200 scenes × 2 instructions = 400 episodes, with replanning every
  25 steps.
- The table pools several runs:
  - D: 2 training seeds × 3 evaluation seeds = 2,400 episodes.
  - B0: 3 evaluation seeds = 1,200 episodes.

| Model | SR | Single press, success | Wrong colour | Both pressed, success | No press | Accuracy |
|---|---|---|---|---|---|---|
| B0 (BC baseline) | 0.532 | 0.247 | 0.278 | 0.285 | 0.128 | 0.517 |
| **D (final)** | **0.806** | **0.651** | **0.009** | 0.155 | 0.094 | **0.988** |

- **SR** is the official success rate. Episodes where both sliders were
  pressed also count as successes.
- **Accuracy** is the share of single-press episodes that pressed the
  instructed colour.
- The D model built by the default settings of `cfpo/run.sh` (training
  seed 2000) reaches SR 0.821 on its own.

**T1 (grasp the cap or the body)**

- Held-out scenes: 200 scenes (`cfpo/data/t1_test_seeds.json`) that are
  planner-solvable for both parts and disjoint from every demonstration seed.
- Each model was evaluated with 3 evaluation seeds (1,200 episodes per model).

| Model | SR | Instructed part, success | Wrong part | No grasp | Accuracy |
|---|---|---|---|---|---|
| B0 (BC baseline) | 0.342 | 0.333 | 0.142 | 0.473 | 0.729 |
| P (final) | 0.359 | 0.352 | 0.148 | 0.457 | 0.727 |

- The pre-registered check passed: P is not worse than B0 at the same number
  of updates. The SR difference is +0.017, with a 95% scene-bootstrap CI of
  [−0.020, +0.054].
- P did not reduce wrong-part grasps on T1. On T1 the dominant failure is
  missing the grasp altogether (47% of episodes), not choosing the wrong part.

## Method

1. **B0 (BC baseline).** LoRA (r16) is applied to all of π0, which is then
   trained with behaviour cloning (BC) for 20k steps.
   - On T3, B0 ignores the colour word: its accuracy (0.52) is at chance level.
   - A linear probe on the hidden states of π0's internal VLM separates the
     two colour words with 0.97 to 1.00 accuracy.
   - So the model does contain the word information, but it does not reach
     the actions.
2. **P (preference stage).** For a state on a demonstration path, the
   simulator's motion planner produces two action chunks:
   - `ctl`, which goes to the instructed target;
   - `cf`, which goes to the other target from the same state.

   A DPO loss adapted to flow matching is applied to these pairs and trained
   together with lerobot's BC loss for 10k steps (`look/pref_loss.py`). Three
   design choices matter:
   - The reference model is B0 with the LoRA disabled.
   - The margin is summed over both instructions. This cancels a term that
     prefers the "easier" action regardless of the word.
   - The pairs cover every training scene, balanced by colour. With fewer
     scenes the model learns shortcuts such as "red means turn" instead of the
     slider position.
3. **D (T3 only).** Most of P's remaining failures are aiming errors: just
   before the descent, the arm is about 5 mm off the push axis.
   - At the end of the look pause, the arm is displaced by ±8, 12 or 16 mm.
   - The planner then generates corrective demonstrations that re-centre and
     press.
   - Starting from P, training continues for 2k steps with the same loss plus
     BC on these corrective chunks (155 training states).

Simulator state is used only for labels (planner, success outcome), never as
a policy input.

## 1. Environment

1. Create the conda environment with `tools/setup_env.sh`. On anything other
   than Linux x86_64, see `docs/SETUP.md`.
2. π0 in lerobot 0.4.4 requires the lerobot fork of transformers. The PyPI
   transformers 4.57 in the lock file fails with "An incorrect transformer
   version is used".
   ```bash
   pip install --no-deps "transformers @ git+https://github.com/huggingface/transformers.git@dcddb970176382c0fcf4521b0c0e6fc15894dfe0" "tokenizers>=0.21,<0.22"
   ```
3. Run every command from the repository root with the environment active.
   Run long stages inside tmux.

## 2. Trained models and the viewer (no training)

The evaluated models are kept as LoRA adapters in the team's private Hugging
Face store (`cs593-metafine/checkpoints`, under `cfpo/adapters/`). They take
about 2.4 GB for all fourteen. Log in once with
`hf auth login`, using a token with read access to the `cs593-metafine`
organization (`docs/SETUP.md`, "Team store").

```bash
bash cfpo/share.sh fetch-models all     # or t3 / t1 / t4: download adapters, verify SHA-256, merge locally
```

`fetch-models` merges each adapter, in order, on top of the public
`lerobot/pi0_base`. Each merge runs on the CPU, takes about 2 minutes and
16 GB of RAM, and writes a 6.6 GB model folder.

| Folder in `outputs/cfpo/models/` | Model |
|---|---|
| `t3_b0` | T3 BC baseline |
| `t3_p` | T3 P (preference stage only), training seed 2000 |
| `t3_d` | T3 D (SR 0.821 on test3) |
| `t3_c38` | D-T3: D's recipe with 983 aim-correction chunks instead of 155 (SR 0.856 on test4, D155-T3 0.812) |
| `t3_dh` | **DH-T3, the final T3 model** (Jaemin): D-T3's recipe + the approach-stage smoothness hinge (SR 0.873 on the final test set, D-T3 0.873, B0-T3 0.550) |
| `t1_b0` | T1 BC baseline |
| `t1_b0_10k` | T1 BC at 10k steps (the base of T1 P) |
| `t1_p` | T1 P |
| `t1_aimd` | D-T1: P + 2k steps of aim-correction BC on cap grasps (SR 0.427 on test2, P 0.336, B0 0.363; R2 0.594) |
| `t1_dh` | **DH-T1, the final T1 model**: D-T1's recipe + the approach-stage hinge (R2 SR 0.579 on test2, B0-T1 0.471) |
| `t4_b0`, `t4_b0_10k` | B0-T4, T4 BC baseline at 20k and 10k steps (Jaemin) |
| `t4_p` | P-T4 (Jaemin) |
| `t4_dh` | DH-T4 (Jaemin): P-T4 + grasp correction + hinge on every stage. Failed its claims (dev SR 0.477, B0-T4 0.517) |

Results of these models, by task: `results/final/README.md`.

bf16 rounding in the merge differs slightly between machines. Re-merging the
T3 chain (B0 → P → D) on another machine left 6 of 777 tensors of D different
from the evaluated model, by at most 1.2e-4.

**Viewer.** A browser page for rollouts and quick held-out evaluations. It
uses the Python standard library only.

1. Start it on the GPU machine:
   ```bash
   python cfpo/viewer.py                   # serves http://localhost:7860 (--port to change)
   ```
   If the GPU machine is remote, forward the port from your laptop with
   `ssh -L 7860:localhost:7860 <gpu-host>`, then open the same address
   locally.
2. Pick a **Task** (T3 or T1) and a **Model**. The list shows the downloaded
   models, models trained with `cfpo/run.sh`, and the local B0. Any merged
   model folder can also be typed into the path box.
3. **Rollout** tab: enter one or more held-out scene seeds (up to 8), or press
   *Pick a random held-out scene*, then **Run**. Each scene runs under both
   instructions ("red" and "blue", or "cap" and "body"). The two videos appear
   side by side with their outcomes, for example "right, success" or "both".
   Expect 1 to 2 minutes per scene plus about a minute to load the model.
4. **Held-out eval** tab: choose N and press **Run**. The first N held-out
   scenes run under both instructions. The page then shows SR, single press
   with success, wrong, both with success, no press and accuracy, plus a
   per-episode table. All 200 scenes take about an hour.
5. The **Jobs** list keeps every job, including after a restart. Jobs run one
   at a time, and the page shows each queued job's position. The address
   `http://localhost:7860/#<job id>` opens a job directly.

Each job runs the official evaluation (`tools/run_eval.py`, understanding
protocol, replanning every 25 steps), so the numbers match `cfpo/run.sh eval`
on the same scenes. Logs, results and videos are stored in
`outputs/cfpo/viewer/<job id>/`.

**Command line.** `run.sh` uses the downloaded models when none were trained
locally:

```bash
bash cfpo/run.sh t3 eval summary        # t3_d and t3_b0, all 200 held-out scenes, eval seeds 0-2
```

## 3. Data setup

### 3-1. Organizer demonstrations (T1 and T3, required)

```bash
huggingface-cli download hiangx/MetaFine_CoRL26 --repo-type dataset --local-dir demos/CoRL
```

| Task | Folder | Used for |
|---|---|---|
| T3 | `demos/CoRL/toggle_switch_table/mixed/lerobot` | B0 training, normalisation statistics |
| T1 | `demos/CoRL/grasp_part/{cap,body}/lerobot` → `grasp_part/mixed/lerobot` | B0 and P training (BC data), pair generation |

If T1's `mixed/lerobot` is missing, `run.sh` builds it by merging the cap and
body datasets.

### 3-2. Generated pair data (tarball, recommended for exact reproduction)

The pair lists in `cfpo/data/*.json` refer to **global frame indices** of
specific datasets. Using the original datasets is therefore the most reliable
way to reproduce the reported numbers.

The tarballs are kept in `cs593-metafine/artifacts` (dataset repo, under
`cfpo/data/`).

```bash
bash cfpo/share.sh fetch-data t3     # about 4.5 GB: look/work/look/...,  outputs/cfpo/t3/data/{cf,aim}/...
bash cfpo/share.sh fetch-data t1     # about 3.4 GB: outputs/cfpo/t1/data/cf/...
```

| Tarball | Contents |
|---|---|
| `t3_data.tar` | Look demonstrations (pause, then press; the BC data of P and D), colour-pair datasets `cf/dataset_{ctl,cf}`, aim-correction datasets `aim/dataset_{ctl,rej}` |
| `t1_data.tar` | Part-pair datasets `cf/dataset_{ctl,cf}` |

Before each training stage, `run.sh` checks that every pair index points at
an episode start in the datasets. On a mismatch, training stops.

## 4. Data generation

Use this to build the pair data without the tarball. All steps run on the
CPU. `PROCS` sets the number of planner workers (default 8).

```bash
bash cfpo/run.sh t1 data     # T1 part pairs
bash cfpo/run.sh t3 data     # T3 colour pairs + aim-correction data (requires the look demonstrations in look/work/look)
```

The commands run by the `data` stage are listed below. Completed steps are
skipped, so an interrupted run resumes with the same command.

**T1 part pairs** (output: `outputs/cfpo/t1/data/cf/`)
```bash
export T1_CF=$PWD/outputs/cfpo/t1/data/cf
python cfpo/t1_pairs.py states                 # 5 states per demonstration (first frame to just before the grasp)
python cfpo/t1_pairs.py relabel ctl --procs 8  # planner grasps the instructed part
python cfpo/t1_pairs.py relabel cf  --procs 8  # planner grasps the other part from the same state
python cfpo/t1_pairs.py build ctl              # -> dataset_ctl (LeRobot)
python cfpo/t1_pairs.py build cf               # -> dataset_cf
python cfpo/t1_pairs.py pairs                  # -> pairs.json (223 training, 37 monitoring)
```

**T3 colour pairs** (output: `outputs/cfpo/t3/data/cf/`)
```bash
python look/cf_branches.py make look/work/look outputs/cfpo/t3/data/cf   # branch states along the look demonstrations
python dagger/relabel.py outputs/cfpo/t3/data/cf/cf  --keep-gripper       # press the other colour
python dagger/relabel.py outputs/cfpo/t3/data/cf/ctl --keep-gripper       # press the instructed colour
python look/cf_branches.py keep outputs/cfpo/t3/data/cf                   # keep states where both succeed
# then dagger/build_dataset.py segments / aggregate -> dataset_ctl, dataset_cf
```

The colour-pair list itself (157 states, colour-balanced) is not rebuilt.
Training uses `cfpo/data/t3_branch_pairs.json`, which was fixed through four
selection stages (`look/pref*.py`).

**T3 aim-correction data** (output: `outputs/cfpo/t3/data/aim/`)
```bash
python cfpo/t3_aim.py states outputs/cfpo/t3/data/aim        # arm displaced by ±8/12/16 mm at the end of the pause
python dagger/relabel.py outputs/cfpo/t3/data/aim/ctl --keep-gripper --keep-failed \
  --expert cfpo.t3_aim:press_here --expert-kwargs '{"mode": "chosen"}'    # re-centre, then press
python dagger/relabel.py outputs/cfpo/t3/data/aim/rej --keep-gripper --keep-failed \
  --expert cfpo.t3_aim:press_here --expert-kwargs '{"mode": "rejected"}'  # press from the displaced pose (failure example)
python dagger/build_dataset.py segments outputs/cfpo/t3/data/aim/ctl outputs/cfpo/t3/data/aim/dataset_ctl
python dagger/build_dataset.py segments outputs/cfpo/t3/data/aim/rej outputs/cfpo/t3/data/aim/dataset_rej
python cfpo/t3_aim.py pairs outputs/cfpo/t3/data/aim         # -> pairs.json (155 training, 43 monitoring)
```

**T3 look demonstrations.** These were produced during the research process.
To rebuild them, create the start states with `dagger/run.sh bc`, then run
`bash look/run.sh data` (see `look/README.md`). The tarball is normally the
better option.

**Reproducibility of regenerated data.**

- The planner is deterministic. Regenerating 350 aim states and 2 planner
  labels gave results that are bit-identical to the originals.
- During the original data generation, however, some replays were lost to
  SAPIEN "cannot create buffer" errors under load. A fresh run may therefore
  keep a slightly different set of pairs.
- In that case the `data` stage writes a new `pairs.json` next to the
  datasets, and training uses it. `run.sh` prints a warning that it differs
  from the shipped list. Results will be close to the reported numbers but not
  identical.

## 5. Training

```bash
bash cfpo/run.sh t3 b0       # B0: BC, 20k steps (~12 h, tools/t3_lora_baseline.sh)
bash cfpo/run.sh t3 p        # P: from B0 at 20k, BC + preference, 10k steps (~12 h)
bash cfpo/run.sh t3 d        # D: from P, + aim-correction BC, 2k steps (~3 h)

bash cfpo/run.sh t1 b0       # B0: BC, 20k steps, merged at 10k and 20k
bash cfpo/run.sh t1 p        # P: from B0 at 10k, 10k steps (20k updates in total, as B0)
```

Models are written to `outputs/cfpo/<task>/{p,d}/merged_model` and logs to
`outputs/cfpo/<task>/logs/`. Times are for an RTX 3090.

## 6. Evaluation

```bash
bash cfpo/run.sh t3 eval summary                               # final model and B0, held-out scenes, eval seeds 0/1/2
MODEL=/path/to/merged_model bash cfpo/run.sh t3 eval summary   # evaluate a given merged model
```

- One run (400 episodes) takes about 1 hour.
- Run folders are listed in `outputs/cfpo/<task>/runs.tsv`. The results
  table, in the same format as above, goes to `summary.txt`.
- Without local training, the final model and B0 come from
  `outputs/cfpo/models/` (section 2).

## Options

| Variable | Default | Meaning |
|---|---|---|
| `SEED` | T3 2000, T1 1000 | Training seed. T3 1000 is the second reported seed (D2, SR 0.791) |
| `MODEL` | final model under `$WORK` | Merged model to evaluate instead |
| `WORK` | `outputs/cfpo/<task>` | Output folder for every stage |
| `CF_ROOT`, `AIM_ROOT` | `$WORK/data/cf`, `$WORK/data/aim` | Pair data folders |
| `PROCS` | 8 | Planner CPU workers |
| `SMOKE=1` | off | 20 training steps and a small evaluation, to check the wiring in minutes (numbers are meaningless) |

Completed stages are skipped. To rerun a stage, delete its folder under
`$WORK`.

## Reproducibility

- The seeds and loss flags in `cfpo/t3.env` and `cfpo/t1.env` match the
  training settings of the reported models.
  - T3 seed 2000, stage P: `PREF_BRANCH_SEED=2000`.
  - T3 seed 2000, stage D: `PREF_BRANCH_SEED=2000` and `PREF_AIM_SEED=21`.
- `look/pref_loss.py` saves the LoRA at the start of the last step, i.e.
  after N − 1 updates.
  - The reported T3 models are these weights, so `EXACT_LORA=1` writes them
    into the checkpoint before merging.
  - The T1 model was evaluated from lerobot's own 10k checkpoint, so T1 uses
    `EXACT_LORA=0`.
- The pair-score logging during training runs inside `torch.random.fork_rng`,
  so how often it runs does not affect the training random streams.

## Publishing models and data (maintainers)

Uploading needs write access to the `cs593-metafine` organization.

```bash
bash cfpo/share.sh export-models        # stages the evaluated adapters in outputs/cfpo/adapters + SHA256SUMS (~1 GB)
hf upload cs593-metafine/checkpoints outputs/cfpo/adapters cfpo/adapters

bash cfpo/share.sh export-data t3       # data tarball (cfpo/run.sh pack); set CF_ROOT / AIM_ROOT if the data lives elsewhere
hf upload cs593-metafine/artifacts outputs/cfpo/t3/t3_data.tar cfpo/data/t3_data.tar --repo-type dataset
```

The model list (name, base, evaluated checkpoint) is at the top of
`cfpo/share.sh`.

## Files

| File | Role |
|---|---|
| `cfpo/run.sh` | Entry point and all stages |
| `cfpo/t3.env`, `cfpo/t1.env` | Task settings: data paths, B0, step counts, seeds, evaluation scenes, `b0` and `data` commands |
| `cfpo/t3_aim.py` | T3 aim states, corrective expert (`press_here`), aim pair list |
| `cfpo/t1_pairs.py` | T1 branch states, planner labels for both parts, datasets, pair list |
| `cfpo/share.sh` | Download and publish models and data through the team store |
| `cfpo/viewer.py` | Browser viewer: rollouts with video and quick held-out evaluations |
| `cfpo/util.py` | LoRA swap, pair–data consistency check, results table |
| `cfpo/data/` | Pair lists and T1 seed files used for the reported models |
| `look/pref_loss.py` | Loss for P and D, enabled through `PREF_*` environment variables from `dagger/train.py` |
| `dagger/relabel.py`, `dagger/build_dataset.py`, `look/cf_branches.py` | Planner labelling and LeRobot dataset construction (T3) |
| `tools/run_eval.py`, `tools/merge_lora.py`, `tools/t3_lora_baseline.sh` | Official evaluation wrapper, LoRA merge, B0 training |
