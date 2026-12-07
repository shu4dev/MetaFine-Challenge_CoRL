# Final study (Task 3, then Task 4): runbook

> **2026-12-03: the work moves to T4.** T3 instruction following (RQ1) is Dongheon's CFPO study
> (`README_CFPO.md`, `cfpo/`: SR 0.532 -> 0.806, right-only 0.247 -> 0.651 on held-out scenes), so
> `exp_rq1.sh` (the older contrastive recipe) is not run. Our part is RQ2, the stage-wise motion prior:
> its T3 results are below, and the same pipeline now runs on T4 (section "Task 4"). The kit's files
> (`cfpo/`, `dagger/`, `look/`, `tools/swap_word.py`, `README_CFPO.md`) are in this tree;
> `tools/run_eval.py` is the kit's version plus `--blend`.

Turns the midterm's single-run results into confirmed ones, tests three levers for smoother motion
(data, loss, execution), and builds one final model that uses both findings: **language decides
where the arm goes, the stage decides how it moves**. The midterm code (`tools/run_eval.py`,
`tools/merge_lora.py`, `gmm_test/`) is used as is; this folder adds the rest.

```text
demos      original | smooth (spline) | look-then-press (stop-and-go) | look-then-press (spline)
              ↓
training   flow loss  [+ wrong-word contrastive: where]  [+ stage-wise motion prior: how]
              ↓
execution  replan every 25 actions  [+ cross-fade at chunk switches]
              ↓
evaluation dev scenes for every choice -> locked test scenes once -> compare.py tables
```

| File | What it does |
| --- | --- |
| `demos/gen_look.py` | Look-then-press demos: stop above the slider midpoint (wrist camera sees both colours; same pose for red and blue), then press. `--style planner` or `smooth`; keeps only demos where the instructed slider alone toggled |
| `demos/build_dataset.sh`, `demos/make_all.sh` | Replay with RGB, convert to LeRobot (the midterm's `to_lerobot.py` / `fix_meta.py`); builds `outputs/demos/{smooth,look_planner,look_smooth}/lerobot` on the 200 training scenes |
| `ctx_prior.py`, `fit_ctx_prior.py` | Motion priors per context (none / stage / stage+colour): the abstract's GMM, and a one-sided **hinge** whose thresholds come from the smooth demos |
| `train_ctx_prior.py` | lerobot-train with either prior added to the flow loss |
| `blending.py` (+ `tools/run_eval.py --blend K`) | Cross-fade the first K arm actions of each new chunk with the previous chunk |
| `exp_seed_variance.sh` | Score spread from pi0's sampling noise alone |
| `exp_rq1.sh` | Look demos + contrastive + recovery vs. a **step-matched** control, 3 seeds, plus the original-demo cell; with `PREFIX=final` on the spline look demos it builds the combined final model |
| `exp_rq2.sh` | control / smooth demos / hinge prior / GMM prior (stage, stage+colour) / blending, all step-matched |
| `exp_test_eval.sh` | The chosen models, once, on the locked test scenes |
| `compare.py` | Report tables: SR, right-only, paired differences with CIs, stage-wise smoothness, abstract target |
| `demos/merge_datasets.py`, `mix_gate.py` | The T3 mix arm: original + smooth demos in one dataset; its pre-registered dev / test rules |
| `make_test_seeds.py` | Wrote `eval/seeds/test/toggle_switch_table_200.json` and the T4 dev / test sets (`--purpose dev`) |

## Protocol

- **Dev scenes** (`eval/seeds/dev/toggle_switch_table_100.json`, 100 x 2 colours): every choice
  (checkpoint, lambda, step count, K) is made here.
- **Test scenes** (`eval/seeds/test/toggle_switch_table_200.json`, 200 x 2 colours): planner-checked,
  disjoint from the training demos, the dev seeds and the midterm job lists (560 seeds excluded).
  Each final model is evaluated on it **once**, after all choices are fixed.
- **Replicates**: training seeds 1000 / 1001 / 1002, each continuing from the 20k baseline of the
  same seed, so replicates are independent end to end.
- **Statistics** (`compare.py`): the scene is the resampling unit. Success: mean per-scene difference,
  95% bootstrap CI, sign-flip p (McNemar too when both sides are single runs). Motion: units (scene x
  colour) both models solved, medians, Wilcoxon p. Reference for the baseline is the 3-seed mean.
- **Abstract target**, per model: success non-inferior (CI lower bound >= -0.05), median dimensionless
  jerk in the approach stage down >= 20%, median completion time not up.
- **Test-set plan, fixed on 2026-12-03 before any test episode was run** (one training seed, 1000;
  every choice made on dev):
  - Models: `baseline_s1000` (B0), `control_s1000`, `smooth_s1000`,
    `hinge_l0.2_s1000` (stage hinge prior, λ 0.2, every noise level), `rq1_final_s1000`,
    `rq1_control_s1000`. Torch seeds 0 and 1, 400 episodes each.
  - RQ2 claims, reference `control_s1000`: success non-inferior (CI lower bound >= -0.05);
    approach dimensionless jerk down >= 20%; median completion time up by at most 5% (`--time-tol 0.05`).
    The 5% tolerance was set after the dev results, where λ 0.2 took 0.05 s longer, p = 0.66. The strict
    rule (`--time-tol 0`) is reported as well.
  - RQ1 claim: `rq1_final_s1000` right-only above `baseline_s1000` and above `rq1_control_s1000`
    (paired CI excludes 0). *Dropped on 2026-12-03 before these models were trained: T3 RQ1 is
    reported from Dongheon's CFPO study instead.*
  - Language in the prior is judged on dev (`gmm_stage_instr` vs `gmm_stage`, and the offline fit).
- **Stages** (`stages.py`), from the actions only: approach = before the first gripper-close command,
  press = until the last arm motion, idle = the still tail.

## Task 4 (`put_blocks_into_boxes`)

"Place the {red|blue|green} cube in the left-hand box and the remaining cubes in the right-hand box."
800 steps, official stages 0-3 (1 = the named cube in the left box, 3 = success). Every one of the 300
organizer demos is three pick-and-place cycles (median 518 steps, 26 s; T3: 102 steps), so T4 has the
abstract's *approach and transport* stages, which T3 lacks.

Same code with `TASK=put_blocks_into_boxes` (`common.sh`): outputs `outputs/t4/`, runs `runs/t4/`,
priors `final_study/priors/t4_orig_*`.

| Step | What | Where |
| --- | --- | --- |
| B0 | `lerobot/pi0_base` + LoRA r16, 20k steps, seed 1000 (the kit's `b0_train` recipe); merged at 10k and 20k | `outputs/t4/b0_s1000` |
| seeds | 100 dev, 200 test scenes, planner-solvable for all three colours, disjoint from the demo seeds and from each other (`make_test_seeds.py`) | `eval/seeds/{dev,test}/put_blocks_into_boxes_*.json` |
| diagnosis | B0 on dev: which cube ends in the left box. CFPO (`cfpo/`, "Porting to T4" in `README_CFPO.md`) only helps if wrong-cube choices are a large share of the failures; the organizers' pi0 had 6 wrong cubes and 18 empty left boxes in 60 episodes | `runs/t4/dev/b0_s1000` |
| RQ2 | `exp_rq2.sh`: control, hinge prior, hinge_spec prior; 4k steps from B0 each (GMM arms dropped, below) | `outputs/t4/*_s1000` |

Differences from T3, fixed before any T4 policy was evaluated:

- **Hinge thresholds from the original demos** (no smooth T4 demos): a window is penalised only where
  it is rougher than 90% of the demo windows of its stage. **λ = 0.2, the value chosen on T3's dev
  scenes**, not tuned on T4.
- **hinge_spec arm** (added 2026-12-03 20:00, before any T4 policy was evaluated; B0 still training):
  the same stage-wise hinge on **Jaemin's frequency features** (`Code_Jaemin/motion_features.py`: RMS of
  the 1st / 2nd differences and spectral energy in 1.5-3, 3-5 and 5-10 Hz, joints pooled), each taken
  relative to the window's signal power so that speed is not penalised (`ctx_prior.spectral_features`),
  on 20-action (1 s, 1 Hz bins) windows. Thresholds from the original demos, coverage 0.9 (9.9% of
  held-out demo windows penalised). **λ = 2.1**, matched to the hinge arm's 0.2 by the "Lambdas" rule
  (`match_lambda.py`: under 0.05 x std noise the hinge's penalty rises 0.083, hinge_spec's 0.0080;
  `priors/t4_orig_hinge_spec_stage.lambda.json`). Question: does a frequency-domain roughness measure
  carry smoothness into the policy better than the time-domain one?
- **GMM arms dropped (2026-12-03 21:30, Jaemin, before any T4 policy was evaluated)**: on T3 dev the GMM prior did
  not smooth (approach jerk 17% / 2%, roughness up), so `prior_stage` and `prior_stage_instr` are not trained on T4
  (~12 GPU h saved). Language in the prior is then judged on T4 by the offline fit only.
- **Stages** (`stages.py`): 0 = gripper open (approach), 1 = gripper closed (transport), 2 = still
  tail. On the T3 demos this is the old definition except demo 108 (50 reopened steps).
- **Metrics** (`analysis.py`): outcome right / wrong / none from `cube_in_left`; `progress` = stage / 3
  (the official Behavior metric). LDLJ per approach (an open run that ends in a close) and per
  transport (a closed run), averaged over the episode's segments: `ldlj_approach_all`,
  `ldlj_transport`. Metrics of the first pick-and-place (`ldlj_approach`, `ldlj_transport1`) are
  paired on units where both models placed the first cube, whole-episode metrics on units both solved.

**T4 test-set plan, fixed on 2026-12-03 before any T4 episode was run** (training seed 1000, every
choice on dev):

- Models: `b0_s1000`, `control_s1000`, `hinge_l0.2_s1000`. Torch seeds 0 and 1, 600 episodes each.
  Whether `hinge_spec_l2.1_s1000` joins them (in addition to, or instead of, `hinge_l0.2`) is decided
  on its dev results, before any T4 test episode, and the choice is written here first.
- RQ2 claim, reference `control_s1000`: success *and* stage progress non-inferior (CI lower bounds
  >= -0.05); dimensionless jerk down >= 20% in both approach and transport
  (`--jerk-cols ldlj_approach_all,ldlj_transport`); median completion time up by at most 5%
  (`--time-tol 0.05`; the strict rule is reported as well).
- Language in the prior: the offline fit (the GMM arms are dropped on T4, see above).

**T4 RQ1 (instruction following) with Dongheon's CFPO, fixed on 2026-12-03 before its data were
generated.** The kit's T1 recipe, nothing tuned on T4:

- Data (`cfpo/t4_pairs.py`, `bash cfpo/run.sh t4 data`): branch states at 0, g/6, g/3, g/2, 2g/3
  of each of the 300 source demos (g = first close), the planner for the own colour (ctl) and for
  one of the two other colours (cf, drawn from a generator keyed by scene and frame). A segment
  counts only if the planner finishes the whole task; its first 60 planner steps are replayed
  with RGB. Pairs need different first 25 arm actions; 30 scenes held out for the in-training read.
- Model: P = B0 at 10k + 10k steps of BC + the flow-matching preference term (`cfpo/run.sh t4 p`,
  seed 1000), so P and B0 have the same number of updates. The one code change in the kit:
  `look/pref_loss.py branch_batch` reads the cf word from the pair's 5th field (T3 / T1 pairs
  have 4 fields and take the old path).
- Test: P beside the RQ2 models on the same 200 test scenes x 3 colours, torch seeds 0 and 1,
  `final_study` evaluation (B0 runs shared with RQ2). Claim, reference `b0_s1000`: the right-cube
  rate rises (paired scene-bootstrap 95% CI above 0) and SR is non-inferior (CI lower bound
  >= -0.05). wrong / none and right / (right + wrong) are reported.
- Caveat: the env puts the cubes in fixed slots (red, blue, green along y), so each colour word
  also names a position. If B0 rarely takes a wrong cube on dev, T4 leaves RQ1 little headroom;
  the test is run and reported either way.

## Combined model: CFPO + stage-wise hinge (planned 2026-12-03, before any combined run)

RQ1 (Dongheon's CFPO) fixes *where* the arm goes, RQ2 (the hinge) *how* it moves; they act on different
failures, so one model should get both. Run after the current checks (T3 RQ2 test, T4 RQ2 dev, T4 P).

- **Training, one run** (`final_study/train_cfpo_hinge.py`, `bash cfpo/run.sh <t4|t3> ph [dh]`): CFPO's recipe
  unchanged plus `PRIOR_LAMBDA` x the hinge on the step's BC batch. PI0Policy.forward is wrapped mark_bc -> CFPO ->
  hinge_bc -> lerobot: CFPO's own passes (branch, held reads, T3's aim BC) never reach the hinge, and the hinge
  draws no random numbers, so PH and P see the same data, noise and pairs and differ by the hinge term alone
  (`tests/test_cfpo_hinge_wiring.py`; on the GPU, `SMOKE=1` first: `cfpo_hinge.json` counts the hinge calls).
- **T4: PH** = B0 10k + 10k steps, P's recipe + the RQ2 hinge arm's prior (`t4_orig_hinge_stage`, λ 0.2; thresholds
  from the same original demos P trains on). **Order, decided 2026-12-03 20:45: B0 -> P -> PH -> the RQ2 dev
  arms** (trossen `run_t4_combo.sh`, then `run_t4_rq2.sh`), so PH's hinge is fixed now at the RQ2 hinge, λ 0.2
  (the setting tested on T3); hinge_spec stays an RQ2 comparison.
- **T3: PH -> DH** = P's and D's recipes (seed 2000, as Dongheon's final D) with the hinge on. The BC data are
  look demos, which stop above the switch: the RQ2 hinge (thresholds from no-pause smooth demos) penalises every
  pause window of our planner look demos (mean 2.89) and would fight the look. Thresholds therefore come from our
  spline look demos (`t3_looksmooth_hinge_stage`: pause windows 0.001, press windows of the planner look demos
  still penalised, 76%). λ: the RQ2 hinge's 0.2 matched with `match_lambda.py` on the BC data, before any PH run.
  Needs Dongheon's T3 pair and aim data (`bash cfpo/run.sh t3 pack`) and his D, which are not on trossen (the
  kit's `bash cfpo/share.sh fetch-models t3` / `fetch-data t3` download them from the team's private Hugging Face
  store, given read access to `cs593-metafine`). **Deferred (2026-12-03 21:30): T4 PH first.** *Superseded on
  2026-12-04, see "T3 combined" below: the look_smooth thresholds fight Dongheon's look pause.*
- **Evaluation**: dev first (torch seed 0), then the test scenes of the task (`eval/seeds/test/*_200.json`, torch
  seeds 0 and 1) with the `final_study` evaluation, beside the CFPO model (T4 P, T3 D) and B0.
- **Claims**, reference the CFPO model: approach dimensionless jerk down >= 20% (T4: approach and transport),
  success and right-only (T4: right cube) non-inferior (CI lower bounds >= -0.05), median time up <= 5%.
  Against B0: success (T4: right-cube rate) up, CI above 0.

## T3 combined: fast DH, then full DH (decided 2026-12-04 15:00, before any T3 combined run)

Submission is due 2026-12-07, so T3 goes first. Dongheon shared his T3 models and data on trossen on 2026-12-04
(`~/workspace/models/cfpo_t3`: P and D at training seed 2000, the branch-pair and aim data, his test3 runs); the pair
lists equal the kit's (`cfpo/data/t3_*_pairs.json`). Data copied to `outputs/cfpo/t3/data/{cf,aim}`, look demos to
`look/work/look/dataset`.

- **Hinge thresholds from Dongheon's look demos** (`t3_cfpolook_hinge_stage`, coverage 0.9; held-out windows
  0.005, 13% penalised). His demos close the gripper at step ~35 and then pause ~31 steps (all 350), so the pause is
  in the hinge's *press* stage; our look demos close after the pause (step ~82). On his demos the earlier choices
  penalise the press stage: `t3_looksmooth` 1.22 (82% of windows; still windows 1.58), the RQ2 hinge `t3_smooth`
  0.36. Both would fight the look. With his own demos as the reference the hinge means "no rougher than the BC
  demos", as on T4 (weaker than the RQ2 hinge, whose reference was smoother than the demos). **λ = 0.81**: the RQ2
  hinge's 0.2 matched on his look demos by `match_lambda.py` (rise 0.856 / 0.212).
- **Fast DH** = Dongheon's P (`p_s2000`, `t3_c27@ts2000`) + D's stage (2k steps, aim BC, seed-2000 flags) with the
  hinge on (`cfpo/run.sh t3 dh` with `DH_FROM`). Same start, data and random draws as his D: the two differ by the
  hinge term alone, which acts for 2k steps only.
- **Full DH** = PH (B0 + 10k steps, P's recipe + hinge) -> D's stage with the hinge (16 h). Trained right after the fast
  DH, without waiting for its evaluation (the GPU would idle). Kept whatever the fast DH shows.
- **Evaluation**: D, fast DH and full DH on the dev scenes (torch seed 0), then the T3 test scenes (torch seeds 0, 1),
  `final_study` evaluation on trossen after its reboot (GPU rendering, as every earlier T3 run). B0 = the existing
  `baseline_s1000` test runs. Claims as above, reference D (`compare.py --ref d --time-tol 0.05`).
- **Update 2026-12-04 ~18:00, still before any T3 combined run: C38 replaces D.** Dongheon's final T3 model is now
  **C38** (`models/c38_s2000`, `t3_c38`, 17:35 message): D's stage on 983 aim chunks instead of 155
  (`data/aim_c38`: D's chunks plus 828 from training scenes; the same 43 held pairs). On his test4 scenes C38 beat D,
  dSR +0.043 [+0.012, +0.075]. His `run_c38.sh` uses the flags of `cfpo/run.sh` stage d (the `PREF_AIM_SEED` default
  is 21, D's; the extra held-pair reads at steps 1 and 1000 run under `fork_rng` / `no_grad` and change nothing), so
  both DH stages now run with `AIM_ROOT=outputs/cfpo/t3/data/aim_c38` (copied; `cfpo/util.py check`: 1026 pairs
  match). The aim scenes (161) share none with our dev / test scenes. The **reference of the claims is C38**
  (`compare.py --ref c38`), evaluated by us on trossen like the DH models; the fast DH and C38 differ by the hinge term
  alone. D is still evaluated (while the full PH trains) and added to the tables as the previous final model.
  Eval queue: C38 -> fast DH (+ tables) -> D (tables again) -> full DH (+ tables).
- **Update 2026-12-04 ~18:10 (Jaemin), still before any T3 combined run: C38H only, on lab-server.** The combined
  model is **C38H** = Dongheon's P (`p_s2000`) -> C38's stage (`aim_c38`, 2k steps, seed-2000 flags) with the hinge on
  (`t3_cfpolook`, λ 0.81) in one run, i.e. the fast DH above with C38's data. The full PH / full DH are dropped.
  It runs on lab-server (RTX 3090 24 GB, idle; Dongheon's cs593 env, models and data copied from trossen), so it no
  longer waits for trossen's reboot. C38, C38H and B0 are all evaluated there (`runs/lab`, `reports/lab`): dev
  (torch seed 0) and test (torch seeds 0, 1) for C38 and C38H, test for B0. Claims as above with C38 as the reference
  (`compare.py --ref c38 --time-tol 0.05`) and the B0 claim against lab-server's B0 runs. Hardware differs from the
  trossen runs (3090 vs 5090), so lab tables do not mix with trossen ones (the RQ2 hinge λ 0.2 stays a trossen result).
  *18:30: lab-server's GPU turned out busy (Dongheon's evaluations), and trossen cannot be rebooted today. C38H
  therefore trains on trossen right after P (T4) (training needs CUDA only; the T4 PH stage that would follow P is
  stopped), and its merged model is copied to lab-server (sha256 checked). All evaluations stay on lab-server, started
  once its GPU has had no compute process for 15 min.*
- **Results so far (2026-12-04, lab-server).**
  - Runs: C38 dev and test, plus B0 test, ran 19:45-20:39. C38H trained on trossen 19:55-23:14 (hinge applied
    on all 2000 steps) and was copied to lab-server at 23:22.
  - Test, C38 vs B0 (2 x 400 episodes): SR 0.873 vs 0.550, +0.323 [+0.280, +0.365]; right-only 0.784 vs 0.291.
    On the 272 units both solved, C38's approach is smoother (jerk -38%), but transport and the whole episode are
    rougher, and C38 is slower (6.25 vs 4.60 s).
  - Dev, C38H vs C38 (200 episodes, `reports/lab/c38h_dev`):
    - SR 0.795 vs 0.900, -0.105 [-0.175, -0.040], p = 0.004.
    - Right-only 0.785 vs 0.790, -0.005 [-0.080, +0.070].
    - Motion on 146 units: no difference (approach LDLJ -6.38 vs -6.14, p = 0.44); approach jerk up 26%.
    - Time 6.15 vs 6.15 s.
    - So on dev C38H misses the SR, right-only and jerk claims.
  - Lab-server went down at 23:36, during C38H test seed 0, with no clean shutdown, and was back at 23:44. The
    partial run was moved to `~/cs593/partial_runs`. C38H test was restarted at 23:53 (`run_c38h_test_rerun.sh`).
  - **Test, C38H vs C38** (2 x 400 episodes each, done 2026-12-05 00:25; `reports/lab/c38h_test`, `..._vs_b0`):
    - SR 0.830 vs 0.873, -0.043 [-0.074, -0.011], p = 0.012: **fails** (CI lower bound below -0.05).
    - Right-only 0.795 vs 0.784, +0.011 [-0.024, +0.046]: passes.
    - Motion on 372 units: approach jerk down 12%, so it **fails** (needs >= 20%). Roughness 0.0088 vs 0.0092
      (p = 0.035); approach LDLJ -5.64 vs -5.77 (p = 0.065).
    - Time 6.42 vs 6.22 s (+3.2%): passes.
    - Against B0: SR +0.280 [+0.233, +0.326], which passes.
    - **Verdict: the combined claim fails.** C38 stays the T3 model.
    - Where the SR drop comes from: right-only episodes that fail the official check rise from 47 to 70 (on dev
      every such episode had no TCP contact within 6 cm). Both-switch successes fall from 118 to 98.
- **C38H-A, the last T3 combined attempt (fixed 2026-12-05 ~01:45, before any C38H-A run).**
  - Why C38H was weak. The mean hinge penalty on Dongheon's 350 look demos, per window group
    (`~/cs593/stage_penalty.py` on lab-server):

    | Window group (share) | Smooth-demo thresholds (`t3_smooth`) | C38H's thresholds (`t3_cfpolook`) |
    | --- | --- | --- |
    | approach (24%) | 0.174, 33% of windows penalised | 0.008, 10% |
    | press, still: the look pause (20%) | 0.790, 100% | 0.000 |
    | press, transition into or out of the pause (29%) | 0.157, 84% | 0.000 |
    | press, moving (8%) | 0.009, 24% | 0.000 |
    | idle tail (19%) | 0.106, 47% | 0.002 |

    The smooth-demo hinge conflicts with the look pause, its transitions and the still tail. The moving press is
    already as smooth as the smooth demos. C38H's thresholds put almost no penalty on the approach either.
  - **C38H-A** = C38H with one change: the hinge is the smooth-demo hinge in the approach stage and is off
    everywhere else.
    - Prior: `final_study/priors/t3_c38ha_hinge_stage.npz` (sha256 `ed82400b...`), built by
      `final_study/stage_only_prior.py t3_smooth_hinge_stage.npz ... --keep s0`. The s0 head is copied from the RQ2
      hinge. s1, s2 and the "all" fallback get thresholds of 1e6, so their penalty is 0.
    - Checked on the look demos: approach 0.174, every other group 0.
    - In the look demos the approach stage (gripper open) is only the first approach, from the start to the look
      pose: `look/expert.py` closes the gripper at the look pose, so the pause, the move to the instructed slider and
      the press are all stage 1 (`final_study/stages.py`, stages from the gripper command) and get no hinge.
    - Everything else is as in C38H: Dongheon's P, aim_c38, 2k steps, the seed-2000 flags.
    - The look pause is excluded on purpose. It is the information-gathering step that instruction following
      needs, not an unwanted oscillation. The judged metric (approach jerk) and every reported metric are
      unchanged, and whole-episode LDLJ / SPARC and time are reported as before.
  - **λ, two values in a fixed order.**
    - **λ 0.2** comes first. In the approach stage it is exactly the RQ2 hinge that passed on test: same s0
      thresholds, same λ.
    - **λ 2.5** comes second. `match_lambda.py` over all windows gives rise 0.856 / 0.068 -> 2.5. That rule moves
      the pull the RQ2 hinge spends on the exempted pause windows onto the approach (12.5x per window).
    - Both train on trossen, λ 0.2 first. Outputs: `outputs/cfpo/t3_c38ha`, `outputs/cfpo/t3_c38ha_l2.5`.
    - Eval names: `cfpo_c38ha_s2000`, `cfpo_c38ha_l2.5_s2000`.
  - **Dev screen** (lab-server, dev, torch seed 0, against the C38 dev run). An arm goes to the test scenes only if:
    1. approach jerk vs C38 is down >= 20%;
    2. dSR vs C38 >= -0.05 (point estimate; one dev run cannot resolve smaller gaps);
    3. median time vs C38 is up <= 5%.
  - **Order of the screen.**
    - If λ 0.2 passes, it is the C38H-A test model, and λ 2.5 is not evaluated.
    - If λ 0.2 fails, λ 2.5 is screened. If it passes, it is tested.
    - If both fail, C38H-A is reported as failing on dev and nothing is tested.
  - **Test**, once, on one arm: the C38H claims against C38.
    - SR and right-only CI lower bounds >= -0.05.
    - Approach jerk down >= 20%.
    - Time up <= 5%. The strict 0% rule is reported as well.
    - Against B0: SR up, CI above 0.
    - Tables: `reports/lab/c38ha_{dev,test,test_vs_b0}`, with C38 and C38H beside it.
  - This is the last combined attempt before the 12-07 deadline. If it fails, T3 reports C38 (RQ1) and hinge
    λ 0.2 (RQ2) separately, plus the C38H / C38H-A trade-off.
  - **Dev screen result (lab-server, 2026-12-05 05:48; `reports/lab/c38ha_dev`): λ 0.2 passes.**
    - Approach jerk vs C38 down 27% (LDLJ approach -6.09 vs -6.41, p = 2.6e-05, 162 units both solved).
    - dSR vs C38 -0.025 (SR 0.875 vs 0.900; CI [-0.080, +0.030]). Right-only 0.790 vs 0.790.
    - Median time 6.20 vs 6.18 s (+0.3%).
    - For comparison, C38H on the same scenes: dSR -0.105, approach jerk up 26%.
    - So λ 2.5 was stopped on trossen at 05:51 and is not evaluated (`outputs/final/aborted/t3_c38ha_l2.5_stopped`).
      The λ 0.2 test run started at 05:52.
  - **Test result (lab-server, 2026-12-05 06:23; `reports/lab/c38ha_test{,_tol0,_vs_b0}`): every C38H-A claim holds.**
    T3's combined model is C38H-A λ 0.2.

    | Claim (vs C38 unless noted), test, 2 torch seeds, 800 episodes per model | Result | Holds |
    | --- | --- | --- |
    | SR non-inferior (CI lower bound >= -0.05) | 0.873 vs 0.873, d +0.000 [-0.030, +0.030] | yes |
    | Right-only non-inferior | 0.785 vs 0.784, d +0.001 [-0.035, +0.036] | yes |
    | Approach jerk down >= 20% | 35% (LDLJ approach -5.37 vs -5.79, p = 4.2e-14, 374 units) | yes |
    | Median time up <= 5% | 6.29 vs 6.25 s (+0.6%) | yes |
    | Strict time rule (0%), reported only | +0.6% | no |
    | vs B0: SR up, CI above 0 | 0.873 vs 0.550, d +0.323 [+0.281, +0.364] | yes |

    - Also smoother over the whole episode: roughness 0.0081 vs 0.0092 (p = 4.4e-15), SPARC -2.32 vs -2.36
      (p = 0.0033), LDLJ whole -11.54 vs -11.60 (p = 0.041). Transport LDLJ is unchanged (-12.20 vs -12.20).
    - C38H on the same test scenes: dSR -0.043 [-0.074, -0.011], approach jerk down 12%. So restricting the hinge to
      the approach stage (smooth-demo thresholds) is what turned the failed combination into a passing one.
  - **Checkpoints and training logs (added 12-05 02:09, for the report's figures; the screen and claims above are
    unchanged).**
    - The first λ 0.2 run saved only the last step, so it was stopped at step 163 and restarted from scratch.
      Seed, data and flags are unchanged; the only change is `SAVE_FREQ=250`.
      The stopped run is in trossen `outputs/final/aborted/t3_c38ha_nockpt_step163`.
    - `cfpo/run.sh` takes `SAVE_FREQ` (default: the last step only).
    - Each arm keeps LoRA checkpoints at steps 250, 500, ... 2000 in `<work>/dh/train/checkpoints/` (trossen only).
      Merge one with `tools/merge_lora.py <ckpt>/pretrained_model <out> --base <p_s2000>`.
      Only the step-2000 model is evaluated.
    - Training logs per arm:
      - `<work>/dh/pref.csv`, every step: BC loss, branch term, aim BC loss.
      - `<work>/dh.prior.csv`, every step: unweighted hinge and per-stage hinge.
      - `<work>/logs/dh.log`, lerobot, every 100 steps.
      - Whole queue: `outputs/final/c38ha_train.console.log`.
    - TensorBoard: `final_study/csv_to_tb.py` writes these logs to `<work>/tb`, following the run while it trains
      (trossen tmux `jaemin_c38ha_tb`, own venv `~/workspace/jaemin/venvs/tb`).
      C38H was converted afterwards: `outputs/cfpo/t3_c38h/tb`.
    - The T3 RQ2 runs (B0 + 4k) were converted with `--run`: trossen `outputs/final/tb/{control_s1000,
      smooth_s1000,prior_hinge_stage_l0.2_s1000}`.
      - control and smooth logged only lerobot's 100-step means.
      - hinge also has per-step flow loss and hinge terms.
      - The hinge run's lerobot/loss includes λ × hinge. To compare BC with control, use hinge's per-step
        `loss/bc_flow` averaged over the same 100 steps.
    - The lab-server copy now also carries `dh.prior.csv`, `logs/` and `tb/`. The checkpoints stay on trossen.
- **Dropped for the deadline**: the T4 RQ2 dev arms (control, hinge, hinge_spec) and every T4 test evaluation.
  **Queue (Jaemin, 2026-12-04 ~16:00): T3 only, up to the full DH** (trossen `run_t3train.sh`, `run_t3eval.sh`,
  started by `after_reboot.sh`). T4's P finishes training but is not evaluated for now; T4 B0 vs P (dev) and T4 PH
  are added only if time allows. The T3 mix arm and T4 smooth demos only if time allows (T4
  has no spline generator; mixing our look_smooth demos into DH is out: they close the gripper after the pause, the
  opposite order of Dongheon's demos).

## T3 C38H-A2: the hinge everywhere except the look pause (decided 2026-12-05 ~16:10, Jaemin, before any C38H-A2 run)

- **Why.** The pipeline's rule is: pause only where the base camera cannot separate the targets, and put the hinge
  wherever the policy is not meant to stop. C38H-A kept the hinge to the approach stage (gripper open, from the start
  to the look pose). The gripper closes at the look pose, so the move to the instructed slider, the press and the
  still tail had no hinge either. C38H-A2 applies the rule as stated: every stage except the look pause.
- **Decided after C38H-A's test result.** C38H-A2 uses the T3 test scenes a second time for a combined arm, so its
  test result is reported as post hoc. C38H-A's pre-registered result stays in the report.
- **Recipe** = C38H-A with one change, where the hinge applies:
  - `final_study/stages.py` `look_pause_stages`: every still run (all arm deltas <= `MOTION_EPS`) of >= 20 steps
    inside the gripper-closed stage becomes stage 3, the look pause.
    - On Dongheon's 350 look demos this is exactly one run per demo (30-37 steps); the other still runs in that stage
      last 1-4 steps. 12,705 of 50,235 frames (25%) are pause frames.
    - Training only: `PRIOR_STAGE_RULE=look_pause` (`final_study/train_ctx_prior.py`). `compare.py` keeps
      `step_stages`, so every metric is computed as before.
  - Prior `final_study/priors/t3_c38ha2_hinge_stage.npz` (sha256 `10e39ae7...`) =
    `stage_only_prior.py t3_smooth_hinge_stage.npz ... --keep s0 s1 s2`.
    - s0, s1 and s2 are the smooth-demo hinge (the RQ2 hinge), unchanged.
    - Stage 3 has no head of its own and falls back to "all", which is off. Training refuses to start otherwise.
  - Everything else as C38H-A: λ 0.2, Dongheon's P (`p_s2000`), `aim_c38`, 2k steps, the seed-2000 flags,
    `SAVE_FREQ=250`. Output `outputs/cfpo/t3_c38ha2`, eval name `cfpo_c38ha2_s2000`.
  - Mean hinge penalty on the look demos, as training looks it up (window grouped by its centre frame;
    trossen `~/workspace/jaemin/pause_penalty.py`):

    | Window group (share) | C38H-A | C38H-A2 |
    | --- | --- | --- |
    | approach (23.9%) | 0.174, 33% of windows penalised | 0.174, 33% |
    | look pause (27.0%) | 0 | 0 |
    | closed, next to a stop (22.3%): leaving the pause, the 1-4 step stops, the end of the press | 0 | 0.077, 79% |
    | closed, moving (8.1%) | 0 | 0.009, 24% |
    | idle tail (18.7%) | 0 | 0.106, 47% |
    | all | 0.041, 8% | 0.079, 36% |

- **Order.** Trains on trossen after T4 C38H-A (`~/workspace/jaemin/run_c38ha2_train.sh`, about 22:00 to 01:15).
  Evaluated on lab-server, one evaluation at a time (`~/cs593/run_c38ha2_eval.sh`, lock shared with the T4 queue).
- **Dev screen** (lab-server, dev, torch seed 0, against the C38 dev run): the C38H-A rules.
  1. Approach jerk vs C38 down >= 20%.
  2. dSR vs C38 >= -0.05 (point estimate).
  3. Median time vs C38 up <= 5%.
  - If any rule fails, C38H-A2 is not tested, and T3's model stays C38H-A.
- **Test**, once (torch seeds 0, 1): the C38H-A claims against C38.
  - SR and right-only CI lower bounds >= -0.05.
  - Approach jerk down >= 20%.
  - Median time up <= 5% (the strict 0% rule reported as well).
  - Against B0: SR up, CI above 0.
- **T3's final model.** C38H-A2 if every test claim holds, because it is the rule as stated; otherwise C38H-A. Both
  are reported. C38H-A2 vs C38H-A is reported descriptively (`--ref c38ha`): press-stage LDLJ, whole-episode
  roughness / SPARC / LDLJ, time and SR.
- Tables: `reports/lab/c38ha2_{dev,test,test_tol0,test_vs_b0,test_vs_c38ha}`; verdict
  `outputs/final/c38ha2_verdict.txt`.
- **trossen fallback, reverted (2026-12-06 02:00 -> 02:12, before any C38H-A2 episode).** As for T4 C38H-A (note
  "trossen fallback, reverted" there): a trossen queue was set up while lab-server was down, then stopped before it
  started any evaluation. C38H-A2 is evaluated on lab-server as above (training finished 02:11 on trossen).
- **Dev screen result (lab-server, 2026-12-06 08:37; `reports/lab/c38ha2_dev`): C38H-A2 fails, so it is not tested.
  T3's final model stays C38H-A.**

  | Rule (vs C38, dev 200, torch seed 0) | C38H-A2 | Pass | C38H-A (same dev runs) |
  | --- | --- | --- | --- |
  | approach jerk down >= 20% | 27% (LDLJ approach -6.10 vs -6.41, p = 0.00039) | yes | 27% |
  | dSR >= -0.05 | 0.830 vs 0.900, d -0.070 [-0.125, -0.010], p = 0.029 | **no** | -0.025 |
  | median time up <= 5% | 6.15 vs 6.15 s | yes | +0.3% |

  - Where the success goes: "none" (no slider pressed) 0.09 vs C38 0.04 and C38H-A 0.06. "Both" (both sliders
    pressed) 0.10 vs 0.17. Right-only is 0.810 vs 0.790.
  - Reading (descriptive): the hinge on the closed-gripper stage also smooths the press, and some presses no longer
    toggle the slider. The approach gain is the same as C38H-A (27%). The whole-episode LDLJ does not improve
    (-11.77 vs -11.61, p = 0.5). So the extra stages add risk without extra smoothness on these measures.

## One look rule for T3 and T4; T4 combined = PH (decided 2026-12-05 ~02:50, Jaemin with Dongheon, before any T4 episode)

- **Rule.** The look pause goes into the demos only when the base camera cannot separate the instructed target from
  the other candidate. Concretely: their centres are less than one SigLIP patch (14 px) apart in pi0's 224 px input.
  The hinge is applied wherever there is no intentional pause.
- **T3: always look.**
  - The two sliders are about 4 px apart (Dongheon's look notes, `look/expert.py`).
  - `tools/target_mask.py` puts them 2-5 px apart, each ~3 px wide. That module's slider detector was checked on
    the 100 T3 dev scenes, 100/100 found: far below one patch.
  - C38 and C38H-A are unchanged.
- **T4: no look.**
  - Geometric estimate, not rendered:
    - Inputs: base camera eye (0.6, 0, 0.8) -> (0, 0, 0.1), 224 px, fov 1.0, cube slots from `core/env.py`.
      Camera jitter is ignored.
    - Results: a cube is about 8 px wide. The nearest cube centres are 23.5 px apart (median; 5th percentile 15.8).
      They are >= 14 px apart in 98.7% of layouts.
  - So the T4 combined model is **PH as planned on 2026-12-03**: B0 10k + 10k steps, P's recipe plus
    `t4_orig_hinge_stage` at λ 0.2. All stages are kept: T4 has no intentional pause.
  - P (T4) is trained. Its held-out branch read is W -1.81 [-2.05, -1.59].
- **Not covered**: a look that switches on and off per scene within one task. That stays future work.
- **T4 evaluation, reduced for the deadline** (replaces the 2026-12-03 test plan; no T4 episode had been run).
  - Models: B0 (`outputs/t4/b0_s1000`, 20k), P, PH.
  - Scenes: dev, 100 scenes x 3 colours, torch seed 0. That is 300 episodes per model, on lab-server
    (`RUNS_ROOT=runs/lab_t4`).
  - Nothing is chosen on these scenes: λ 0.2 comes from T3, and the P and PH recipes are fixed. They are therefore
    the T4 evaluation set. The T4 test scenes are not run.
  - The T4 RQ2 arms (control, hinge, hinge_spec) stay dropped.
- **Claims** are unchanged from "Combined model" and "T4 RQ1" above.
  - PH vs P:
    - approach and transport dimensionless jerk down >= 20% (`--jerk-cols ldlj_approach_all,ldlj_transport`);
    - success and right-cube rate non-inferior (CI lower bounds >= -0.05);
    - median time up <= 5%; the strict 0% rule is reported as well.
  - P and PH vs B0: right-cube rate up (CI above 0), success non-inferior.
  - With 100 scenes the CIs are wider than on T3's test set; they are reported as they come.
- **Order.**
  - trossen:
    - If C38H-A λ 0.2 passes its dev screen, λ 2.5 is stopped: the C38H-A rules never evaluate it. PH starts then.
    - Otherwise λ 2.5 finishes first, then PH runs.
    - PH keeps checkpoints every 1000 steps and TensorBoard logs.
    - Considered and not taken (Jaemin, 2026-12-05 ~03:10, before PH started): mirroring T3's structure with
      P + 2k steps without / with the hinge (P2 / PH2), about 8 h sooner. PH, as planned on 12-03, is kept.
  - lab-server: T4 B0 now. P and PH run when the C38H-A evaluation is not waiting for the GPU.
    C38H-A evaluations go first.
- **T4 P vs B0 result (lab-server dev 300, 2026-12-05 04:30; `reports/lab/t4_p_vs_b0`): the P claims fail.**
  - Right-cube rate 0.663 vs 0.677: d -0.013 [-0.080, +0.053]. The claim needs the CI above 0.
  - SR 0.530 vs 0.517: d +0.013 [-0.063, +0.087]. The lower bound is below -0.05, so non-inferiority is not
    shown either.
  - Outcomes (wrong / none), B0 -> P: wrong cube 0.13 -> 0.03; nothing in the left box 0.19 -> 0.31.
    - CFPO removes most wrong-cube placements: of B0's 40 wrong episodes, P places the right cube in 17, nothing in
      19, and the wrong cube again in 4.
    - The "none" episodes are failed grasps: about 8 gripper closes, stage progress about 0.
  - Paired churn is large: 48 B0-right episodes become P-none, and 30 B0-none episodes become P-right. One torch
    seed cannot separate that from execution noise.
  - Motion (97 units both solved): approach LDLJ -7.90 vs -8.10, transport -11.12 vs -10.99; time 25.9 vs 25.3 s.
  - PH is still compared against P (RQ2 claim) and against B0, as fixed above.
- **T4 PH result (lab-server dev 300, 2026-12-05 20:59; `reports/lab/t4_ph_vs_p{,_tol0}`, `t4_vs_b0`): the PH claims
  fail.**

  | Claim, dev 300 (torch seed 0) | Result | Holds |
  | --- | --- | --- |
  | vs P: approach jerk down >= 20% | -0.1% (LDLJ approach_all -9.88 vs -9.88, p = 0.55, 114 units) | no |
  | vs P: transport jerk down >= 20% | 9% (LDLJ transport -10.99 vs -11.09, p = 0.021) | no |
  | vs P: SR non-inferior | 0.527 vs 0.530, d -0.003 [-0.067, +0.063] | inconclusive |
  | vs P: right-cube rate non-inferior | 0.643 vs 0.663, d -0.020 [-0.083, +0.047] | inconclusive |
  | vs P: median time up <= 5% (strict 0%) | 25.65 vs 25.85 s | yes (yes) |
  | vs B0: right-cube rate up, CI above 0 | 0.643 vs 0.677, d -0.033 [-0.100, +0.037] | no |
  | vs B0: SR non-inferior | 0.527 vs 0.517, d +0.010 [-0.067, +0.087] | inconclusive |

  - Smoother than P in roughness (0.0151 vs 0.0157, p = 0.0053) and transport LDLJ (p = 0.021), and than B0 in
    roughness (0.0147 vs 0.0160, p = 4.2e-06) and whole-episode LDLJ (-17.39 vs -17.57, p = 0.0029). Both effects are
    far below the 20% jerk target.
  - Outcome mix as P: wrong cube 0.03 (B0 0.13), nothing placed 0.32 (B0 0.19). Grasping stays the failure, which T4
    C38H-A targets.
- **T4 failure diagnosis (2026-12-05 ~07:00, after the P result; descriptive, no claim).**
  - Method: `final_study/diagnose_t4.py` replays every recorded B0 and P dev episode in the simulator (same seed, same
    actions) to recover cube poses and the grasp flag. Output: lab-server `outputs/final/diag_t4/` (summary.txt).
    - The replay is exact where it matters. The left-box outcome matches the recording in 300/300 episodes per
      model, and the TCP path matches to 0.0 mm (median).
    - About 5% of recorded successes end one stage short in the replay, with a TCP error under 2 mm: the last
      "everything static" check flips at the boundary. Those are successes, not left-box failures.
  - **"Left box empty" is a grasp failure, not a choice failure.** In 98% (B0) / 99% (P) of these episodes the
    first close command is at the instructed cube.

    | Left box empty | B0 (57) | P (93) |
    | --- | --- | --- |
    | never grasped any cube | 30 | 51 |
    | grasped the right cube, never lifted it | 18 | 34 |
    | grasped another cube first | 8 | 7 |
    | lifted the right cube, not in the left box | 1 | 1 |

  - **Main cause: the gripper closes too high.** A close command is "near" a cube when the TCP is within 4 cm in xy.
    - Of the near closes that grasp nothing, the TCP is more than 2 cm above the cube centre (the cube is 4 cm tall)
      in 219/285 (B0) and 177/221 (P). The rest are more than 2 cm off-centre in xy.
    - At the right height (<= 2 cm above the centre) a close grasps in 95-100% of cases up to 3 cm off-centre. Above
      2 cm it grasps in 16-19%. Yaw matters less: 71-85% even at 20-45 deg.
    - Retries in left-empty episodes fail the same way: 62-69% too high, 71-79% off-centre.
  - **Second cause: an off-centre grasp slips.** "Grasped, never lifted": at the grasping close the TCP is 2.5 cm
    off-centre (12-19 deg yaw). In successful episodes it is 0.8-0.9 cm (3-4 deg).
  - **Timing.** These evaluations replan every 25 actions (`--n-action-steps 25`, 1.25 s at 20 Hz; corrected
    2026-12-05 ~15:40, an earlier note here said 50). The first close comes at step 42-44 (median), so it is
    executed from a chunk planned at step 25, about 0.9 s before the close.
  - **P vs B0.** P's first close is too high a little more often (22% vs 17%) and off-centre a little more often
    (35% vs 32%). Most of P's extra left-empty episodes are grasp failures at the instructed cube, including 19 of
    B0's 40 wrong-cube episodes, which P redirects to the right cube and then fails to grasp.
  - Implications, untested:
    - Closing too high is a descent / close timing error within a chunk. Replanning more often than every 25
      actions (`run_eval.py --n-action-steps`) or grasp-correction demos (the T4 counterpart of C38's aim correction: open
      gripper above or beside the cube -> descend -> close) target it.
    - CFPO, the look pause and the hinge do not.

## T4 C38H-A (decided 2026-12-05 ~15:00, Jaemin, before any T4 C38H-A run)

- **Why.** The project ends on one pipeline, C38H-A, for both tasks.
  - The look pause only where the base camera cannot separate the targets (T3 yes, T4 no).
  - CFPO, then a correction stage, plus the hinge wherever there is no intentional pause.
  - T4's correction stage targets the grasp failures found above.
- **No separate reference model** ("P + correction without the hinge"). The hinge's own effect is shown by T3
  C38 vs C38H-A (test) and T4 P vs PH (dev). For T4 C38H-A, changes vs P are not split between the correction data
  and the hinge.
- **Recipe.** P(T4) + 2k steps, one `cfpo/run.sh t4 dh` run (`D_STEPS=2000`, `DH_FROM=outputs/cfpo/t4/p/merged_model`,
  `SAVE_FREQ=250`, seed 1000, `D_ENV` as T3 seed 1000):
  - BC on the chosen grasp-correction chunks (`PREF_AIM_BC=1`);
  - CFPO on the T4 branch pairs;
  - the T4 hinge `t4_orig_hinge_stage` at λ 0.2 on every stage, as PH (T4 has no pause).
  - trossen `~/workspace/jaemin/run_t4c38ha_train.sh` (tmux `jaemin_t4c38ha`) starts after PH. Output
    `outputs/cfpo/t4_c38ha`, TensorBoard `outputs/cfpo/t4_c38ha/tb`.
- **Grasp-correction data** (`cfpo/t4_grasp.py`, the T4 counterpart of `cfpo/t3_aim.py`).
  - States: from each of the 300 organizer demos, at its first close (planner grasp pose, gripper open), the TCP is
    moved by IK, two states per demo:
    - high: up 25 / 30 / 35 mm;
    - side: ±25 / 30 / 35 mm along the TCP x axis, across the closing direction.
  - chosen = straight to the planner's grasp pose, then the planner's first stage (close, lift, left box).
  - rejected = the same stage from where the arm is.
  - Kept when chosen puts the cube in the left box and rejected does not. 20% of the demo seeds are held out.
  - The offsets were chosen from the dev diagnosis above. That is the only use of the dev scenes in this design.
  - Smoke on 12 states: 7 kept.
  - Generated on trossen **CPU only** (`T4_RENDER_BACKEND=cpu`, no GPU): CPU frames match the GPU-rendered T4 cf
    dataset to 1/255 mean (video noise).
  - lab-server crashed (~15:18, no clean shutdown, second time after 12-04 23:36) right after a 12-process
    GPU-rendering smoke of this script started there. Nothing of ours was restarted on lab-server.
- **Evaluation.** Dev 300, the B0 / P / PH scenes, torch seed 0, where and when lab-server allows (open).
  - Claims as for PH, reference P:
    - success and right-cube rate non-inferior (CI lower bounds >= -0.05);
    - approach and transport jerk down >= 20%;
    - median time up <= 5% (0% reported).
  - Against B0: success and right-cube rate up, CI above 0.
  - Reported beside the claims: the left-box-empty rate and `diagnose_t4.py` on the new run, since the correction
    stage is meant to raise success over P.
- **trossen fallback, reverted (2026-12-06 01:45 -> 02:12, before any T4 C38H-A episode).**
  - At 01:45 lab-server was down (being reassembled), and the plan moved to trossen: B0, P and C38H-A all evaluated
    again there, cameras on the CPU renderer (trossen's GPU renderer is unavailable since its 12-04 driver update).
    - For that, `utils/eval_common.py` reads `EVAL_RENDER_BACKEND` (e.g. `sapien_cpu`), `final_study/common.sh`
      skips its GPU render check when it is set, and `tools/run_eval.py` records it in `run.json`. Unset, nothing
      changes.
    - CPU rendering took ~110 ms per control step on trossen (about 6 h per T4 model).
  - lab-server came back at 02:07. At 02:12 the user chose to go back to the plan above: C38H-A on lab-server, against
    the lab-server B0 / P / PH runs.
  - Only trossen's P run had started (20 min, never read; trossen `outputs/final/aborted/runs_trossen_t4_p_stopped_20min`).
    C38H-A was never evaluated on trossen.
- **Result (lab-server dev 300, 2026-12-06 09:25; `reports/lab/t4_c38ha_{vs_p,vs_p_tol0,vs_b0}`): the T4 C38H-A
  claims fail.**

  | Claim, dev 300 (torch seed 0) | Result | Holds |
  | --- | --- | --- |
  | vs P: approach jerk down >= 20% | 10% (LDLJ approach_all -7.89 vs -8.08, p = 0.32, 91 units) | no |
  | vs P: transport jerk down >= 20% | 14% (LDLJ transport -10.95 vs -11.10, p = 0.021) | no |
  | vs P: SR non-inferior | 0.477 vs 0.530, d -0.053 [-0.127, +0.020], p = 0.18 | no (lower bound below -0.05) |
  | vs P: right-cube rate non-inferior | 0.650 vs 0.663, d -0.013 [-0.083, +0.057] | no (lower bound below -0.05) |
  | vs P: median time up <= 5% (strict 0%) | 25.55 vs 25.95 s (-1.5%, p = 0.0058) | yes (yes) |
  | vs B0: right-cube rate up, CI above 0 | 0.650 vs 0.677, d -0.027 [-0.093, +0.040] | no |
  | vs B0: SR up, CI above 0 | 0.477 vs 0.517, d -0.040 [-0.107, +0.030] | no |

  - **The grasp correction did not reduce failed grasps.** Nothing in the left box: 0.32 (P 0.31, PH 0.32, B0 0.19).
    Wrong cube: 0.03, as P. The held-out read had preferred the corrected grasp on 100% (high) and 94% (side) of the
    pairs, so the preference was learned but did not carry over to closed-loop grasping.
  - Smoother than P on the whole episode: roughness 0.0145 vs 0.0155 (p = 0.00059), LDLJ whole -17.34 vs -17.52
    (p = 0.0064), transport LDLJ p = 0.021. It is more than PH (approach 10% vs 0%, transport 14% vs 9%) and still
    below the 20% target.
  - T4 therefore has no combined model that passes. T4 reports B0, P, PH and C38H-A side by side as a negative result.
    CFPO removes most wrong-cube placements (0.13 -> 0.03) but grasping fails more often. The hinge gives small but
    significant smoothness gains.
  - Not yet run: `diagnose_t4.py` on the C38H-A episodes (reported beside the claims, descriptive only).

## T4 last attempt: P-LV (RQ1) and PH2 (RQ2) (decided 2026-12-06 ~15:35, Jaemin, after the T4 C38H-A result, before any P-LV or PH2 run)

- **Why.** T4 C38H-A failed. Two causes are visible in the dev runs, and each arm targets one of them.
  - **Choice vs grasp (RQ1).** CFPO fixes the choice but loses placements.
    - Choice accuracy among placed episodes (right / (right + wrong), the team metric of issue #48) is B0 0.835,
      P 0.961: +0.126 [+0.076, +0.176], scene bootstrap. This was computed post hoc from `reports/lab/t4_c38ha_vs_p`.
    - The placed share falls from 0.81 to 0.69, so the right-cube rate does not change.
  - **Hinge strength (RQ2).** The T4 hinge is far weaker than T3's.
    - Held-out penalty on T4's own original demos: 0.0037, 10% of windows.
    - T3's smooth-demo thresholds on T3's original demos: 0.158, 53% of windows.
    - Training hinge loss: T4 PH and C38H-A 0.0034-0.0049; T3 C38H-A 0.014, T3 RQ2 hinge 0.042.
- **Post hoc.** Both arms were chosen after the T4 dev results. So the dev scenes only screen them. Every claim is
  judged on fresh scenes: the first 100 scenes of `eval/seeds/test/put_blocks_into_boxes_200.json` (test-100,
  3 colours, 300 episodes, torch seed 0). No T4 model has been evaluated on these scenes.
- **P-LV (RQ1), no training.**
  - P's LoRA update is kept only in the language and vision groups. Expert and projections are zeroed.
    Tool: `tools/edit_lora.py --keep language vision --scale 1` (Brian, issue #46, the `lang_vision` arm).
  - The edited adapter is merged on P's own base, `outputs/t4/b0_s1000/checkpoints/010000/merged_model`.
  - Hypothesis: the grasp damage sits in the action-expert update. On T3 (#46), the language + vision update kept
    the colour fix at higher SR than P, and the expert-only update collapsed execution.
  - B0 in the tables stays the 20k B0, as in every T4 claim.
- **PH2 (RQ2).**
  - Training: P + 2000 steps of `cfpo/run.sh t4 ph` (CFPO with P's env, no grasp-correction BC), with
    `P_FROM` = P's merged model, `P_STEPS=2000` and `SAVE_FREQ=250`.
  - Hinge: λ 0.2, every stage, with thresholds refit on T4's original demos (`fit_ctx_prior.py --head hinge`).
  - Coverage rule: from {0.7, 0.5, 0.3}, take the coverage whose held-out mean penalty (stage context, all
    stages) is closest to 0.158, the T3 value above.
  - Output: trossen `outputs/cfpo/t4_ph2`, prior `final_study/priors/t4_orig_c<coverage>_hinge_stage.npz`.
- **Dev screen** (lab-server, dev 300, torch seed 0, point estimates):
  - P-LV vs B0:
    - right-cube rate up (> 0);
    - choice accuracy up, scene-bootstrap CI above 0;
    - dSR >= -0.05.
  - PH2 vs P:
    - approach jerk (`ldlj_approach_all`) and transport jerk (`ldlj_transport`) each down >= 20%;
    - dSR >= -0.05;
    - median time up <= 5%.
- **Test-100 claims.** Only arms that pass their screen are tested. B0 and P are evaluated on the same scenes.
  - P-LV (T4 RQ1): right-cube rate vs B0 up, CI above 0; SR vs B0 non-inferior (CI lower >= -0.05).
  - PH2 (T4 RQ2) vs P:
    - approach and transport jerk each down >= 20%;
    - SR and right-cube rate non-inferior (CI lower >= -0.05);
    - median time up <= 5% (0% reported).
- If both hold, they are reported side by side, as RQ1 and RQ2 of T4. No combined T4 model is built: there is no
  time before the 12-07 deadline.
- **Order on lab-server** (one evaluation at a time, only when the GPU has no compute process):
  1. P-LV dev.
  2. B0 test-100, then P test-100. These run whatever the screens say, since either claim needs them.
  3. P-LV on test-100, if it passed (before PH2 dev only because PH2 is still training; the claims do not change).
  4. PH2 dev, once trained, then PH2 on test-100 if it passed.
- `n_action_steps` stays 25, as in every earlier T4 run. Issue #50 found the 50-step harness lowers every model's
  SR on T3.
- Queues: trossen `~/workspace/jaemin/run_t4_last_train.sh` (tmux `jaemin_t4last`); lab-server
  `~/cs593/run_t4_last_eval.sh` (tmux `t4_last`).
  - Tables: `reports/lab/t4last_{plv_dev,ph2_dev,plv_test100,ph2_test100,ph2_test100_tol0}`.
  - Verdicts: lab `outputs/final/t4last_verdict.txt`.
  - 2026-12-06 17:48: after P-LV dev and B0 test-100, the lab queue was stopped while it only waited for the lock,
    and `~/cs593/run_t4_last_eval_now.sh` (tmux `t4_last_now`) took over from P test-100 on (Jaemin's request;
    Dongheon agreed to shared GPU use). Same evals, compares, rules and verdict file. Only the start condition changes:
    each eval starts when the GPU has >= 9500 MiB free at 2 checks 1 min apart, so it can run beside other jobs
    without pushing one out of memory.
- **P-LV dev screen result (lab-server, 2026-12-06 16:39; `reports/lab/t4last_plv_dev`): P-LV fails, so it is not
  tested.**

  | Rule (vs B0, dev 300, torch seed 0) | P-LV | Pass | P (same dev runs) |
  | --- | --- | --- | --- |
  | right-cube rate up | 0.587 vs 0.677, d -0.090 [-0.157, -0.023] | no | -0.013 |
  | choice accuracy up, CI above 0 | +0.132 [+0.087, +0.176] | yes | +0.126 |
  | dSR >= -0.05 | 0.400 vs 0.517, d -0.117 [-0.193, -0.040] | no | +0.013 |

  - Wrong / none: P-LV 0.02 / 0.39, P 0.03 / 0.31, B0 0.13 / 0.19.
  - Reading (descriptive): the choice fix survives without the expert update, as on T3 (#46), but placements fall
    further than with P. So on T4 the grasp loss is not in the expert part of P's update; dropping that part makes
    grasping worse, not better.
- **PH2 dev screen result (lab-server, 2026-12-06 20:04; `reports/lab/t4last_ph2_dev`): PH2 fails on both jerk
  bars, so it is not tested.** T4 RQ2 by the hinge ends here.

  | Rule (vs P, dev 300, torch seed 0) | PH2 | Pass |
  | --- | --- | --- |
  | approach jerk down >= 20% | 11% (LDLJ approach_all -7.77 vs -7.89, p = 0.022, 106 units) | no |
  | transport jerk down >= 20% | 14% (LDLJ transport -10.92 vs -11.07, p = 0.00048) | no |
  | median time up <= 5% | 25.35 vs 25.92 s (-2%, p = 0.0094) | yes |
  | dSR >= -0.05 | 0.543 vs 0.530, d +0.013 [-0.060, +0.083] | yes |

  - Descriptive: roughness 0.0137 vs 0.0156 (-12%, p = 2.9e-10); right-cube rate 0.703 vs 0.663 (+0.040
    [-0.020, +0.103]); nothing in the left box 0.26 vs 0.31. PH (first try) on the same runs: approach 0%,
    transport 9%. B0 vs P on the same runs: approach 4%, transport 12%, so differences of this size are within
    what two unsmoothed models already show.

## T3 C38H-A + motion-gated blending (decided 2026-12-06 ~17:10, Jaemin, after the C38H-A and C38H-A2 results, before any gated-blending run)

- **Why.** After the look pause, C38's roughness is not where the hinge can act (`Measured offline`, after-close
  split; C38 test, solved episodes, outside pauses of >= 20 steps):
  - chunk switches: 11.5% of steps, 39% of the roughness;
  - steps within 3 of a still step (the press and its stops): 62% of steps, 37%;
  - free motion: 26% of steps, 24%. Smooth-demo hinge penalty on these windows of the look demos: 0.009.
  - C38H-A2 put the hinge on everything but the pause: in-chunk roughness after the close fell 4% on dev, at
    dSR -0.070.
- **What failed before, and the same way.** Smoothing next to a stop removes presses: "none" rose from 0.04 to 0.09
  with C38H-A2, from 0.12 to 0.22 with ungated blending on the T3 control (dev, `reports/final/rq2_dev_s1000`), and
  RTC at n = 25 left D stopped near the switch (Brian #47). Blending on the smooth-demo model, whose data has no stops,
  kept SR.
- **Change (execution only, no training).** `final_study/blending.py` with `BLEND_GATE_EPS`: at each chunk switch the
  first K = 5 arm actions are cross-faded as before, but only if the previous chunk's continuation and the new chunk
  are both moving there and the gripper command does not change:
  - every step of `prev[n : n+K+3]` and `new[0 : K+3]` has max |arm action| > eps (raw, after unnormalising with the
    model's action mean / std);
  - the gripper sign is the same on all those steps.
  - Otherwise the new chunk is executed unchanged. Counts of blended and skipped switches go to `BLEND_LOG`.
  - **eps = 0.005, revised from 0.01 at ~17:20, before any gated-blending run.** Offline, on C38H-A's own dev
    rollouts (no gated-blending episode; executed actions stand in for the unexecuted continuation;
    `/tmp/.../prestop/gate_sweep.py`):

    | eps | switches blended | share of switch roughness | switches touching the look pause blended |
    | --- | --- | --- | --- |
    | 0.010 | 26% | 31% | 0 / 224 |
    | **0.005** | 35% | **43%** | **1 / 224** |
    | 0.003 | 45% | 54% | 10 / 224 |
    | 0.001 | 84% | 86% | 136 / 224 |

    - In these rollouts the look pause is not fully still: max |a| median 0.0023, 95th percentile 0.0059.
    - With 0.01 at most ~31% of the switch roughness can be touched, so the 30% bar below could hardly be met even
      if blending removed every switch spike. 0.005 is the smallest eps that still keeps the pause unblended
      (1 of 224). The 30% bar is unchanged; reaching it needs about 70% removal at the blended switches, so the
      screen is a real test.
- **Model**: C38H-A (`outputs/cfpo/t3_c38ha/dh/merged_model`), unchanged. Eval name `cfpo_c38ha_gblend5_s2000`.
  Reference: C38H-A's own runs (same model, no blending), so the comparison isolates the gated blending.
- **Dev screen** (lab-server, dev 200, torch seed 0, against `cfpo_c38ha_s2000` dev):
  1. roughness at chunk switches (`boundary_smooth.py` `boundary`, paired medians) down >= 30% (Brian's #47 bar);
  2. dSR >= -0.05 (point estimate);
  3. median completion time up <= 5%.
- **Test**, once, only if the screen passes (torch seeds 0 and 1, against `cfpo_c38ha_s2000` test):
  - SR non-inferior (CI lower bound >= -0.05);
  - chunk-switch roughness down >= 30%;
  - median time up <= 5% (0% reported).
  - Reported beside it: C38 and C38H-A, whole-episode roughness, LDLJ, SPARC, right-only.
- **Post hoc.** Chosen after C38H-A's test result, so the test scenes are used a second time for this arm; the result
  is reported as post hoc. C38H-A's pre-registered result is unchanged.
- Queue: lab-server `~/cs593/run_t3_gblend_eval.sh` (tmux `t3_gblend`), sharing `~/cs593/gpu_eval.lock` with the T4
  queue. Tables `reports/lab/t3_gblend_{dev,dev_boundary,test,test_tol0,test_boundary}`; verdict
  `outputs/final/t3_gblend_verdict.txt`.
  - 2026-12-06 17:44: the dev eval started early, beside Dongheon's lab job (T1 grasp_part eval, 7.8 GB; he agreed),
    from `~/cs593/run_t3_gblend_dev_now.sh` (tmux `t3_gblend_now`). Same command, model, eps, compare and rules; only
    the lock / free-GPU wait is skipped. Its dev verdict goes to `outputs/final/t3_gblend_dev_now_verdict.txt`. The
    queue above keeps waiting: once the GPU is free it skips the finished dev eval, judges the same runs and goes on
    as planned. Sharing the GPU can slow an eval but does not change what it runs.
- **Dev screen result (lab-server dev 200, torch seed 0, 2026-12-06 17:54; `reports/lab/t3_gblend_dev`,
  `t3_gblend_dev_boundary`): fails on the switch-roughness bar, so it is not tested.** The waiting queue was stopped
  at 17:55 (nothing left to run) and the verdict written to `outputs/final/t3_gblend_verdict.txt`.

  | Rule, vs C38H-A on dev | Result | Holds |
  | --- | --- | --- |
  | chunk-switch roughness down >= 30% | 0.0280 vs 0.0377, -26% (p = 6.2e-10, 151 pairs) | no |
  | median time up <= 5% | 6.15 vs 6.20 s | yes |
  | dSR >= -0.05 | 0.835 vs 0.875, -0.040 [-0.105, +0.025] (+16 / -24, McNemar p = 0.27) | yes |

  - Gate counts: 259 of 1137 switches blended (23%); 862 skipped as still, 16 for a gripper change. Offline, eps
    0.005 had covered 35% of switches (43% of switch roughness).
  - Descriptive, no claim: overall roughness -13% (p = 3.2e-07), pause-free roughness -13% (p = 1.2e-07), interior
    -2% (n.s.), approach LDLJ -5.40 vs -5.81 (p = 0.022), |a| at switches +3% (n.s.).
  - No sign of the press failure seen with ungated blending and C38H-A2: "none" stays 0.06 (C38H-A 0.06); wrong 0.01
    vs 0.00, both colours 0.15 vs 0.15.
  - The bar and eps were fixed before the run; a retry with a looser gate would be tuning on dev after seeing it.
  - By phase around the look pause (`final_study/pause_phases.py`, descriptive; phases anchored on the first gripper
    close, K = 10 steps), gblend vs C38H-A, 151 pairs: approach -12% (p = 0.002), last 10 steps into the pause -5%
    (n.s.), first 10 steps after it +5% (n.s.), the move on to the switch -15% (0.0086 vs 0.0101, p = 1e-5).
    C38H-A vs C38 (162 pairs): approach -59% (p = 5e-8), the move after the pause +3% (n.s.).
  - In `final_study/overleaf_rq2_draft.tex` as Table `tab:gblend` (post hoc, dev only).

## T4 P + motion-gated blending (decided 2026-12-06 ~18:28, Jaemin, after the T3 gated-blending dev result, before any T4 blending run)

- **Why.** T4 has no look pause. Offline, on the successful P dev 300 episodes, the T3 gate (eps 0.005, K 5,
  lookahead 3) would blend 81% of chunk switches (91% of switch roughness); 14% are skipped as still, 12% for a
  gripper change. Switch steps are 8% of T4 steps but carry 38% of its roughness. On T3 the gate passed only 23% of
  switches, because of the pause.
- **Model.** P (`outputs/cfpo/t4/p/merged_model`), the best T4 model by SR (dev 0.530; B0 0.517, T4 C38H-A 0.477),
  executed with `--blend 5` and the gate: `BLEND_GATE_EPS=0.005`, `BLEND_STATS` = the P model folder. No training,
  so instruction following is P's. Settings are T3's; nothing is tuned for T4. Run name `cfpo_p_gblend5_s1000`.
- **Dev screen (dev 300, torch seed 0, vs P dev).** The PH2 rules: approach jerk down >= 20% and transport jerk down
  >= 20% (`ldlj_approach_all`, `ldlj_transport`), median time up <= 5%, dSR >= -0.05. Chunk-boundary roughness
  (`boundary_smooth.py`) is reported, not judged.
- **Test-100 (torch seed 0, vs P test-100), only if dev passes.** The PH2 test claims: both jerks down >= 20%, SR and
  right-cube rate non-inferior (CI lower bounds >= -0.05), median time up <= 5% (0% reported). Against B0 reported.
- **Queue.** lab-server `~/cs593/run_t4_gblend_eval.sh` (tmux `t4_gblend`), beside other jobs. Each eval starts when
  the GPU has >= 9500 MiB free at 3 checks 2 min apart (longer than `t4_last_now`'s 2 checks 1 min apart, so an eval
  that queue has just started has loaded before this one starts). Tables `reports/lab/t4_gblend_{dev,dev_boundary,
  test100,test100_tol0}`; verdict `outputs/final/t4_gblend_verdict.txt`.
- **Dev screen result (lab-server dev 300, torch seed 0, 2026-12-06 20:56; `reports/lab/t4_gblend_dev`,
  `t4_gblend_dev_boundary`): fails on approach jerk and on success, so it is not tested.** No T4 model passes RQ2.

  | Rule (vs P, dev 300) | P + gated blending | Pass |
  | --- | --- | --- |
  | approach jerk down >= 20% | 10% (LDLJ approach_all -7.81 vs -7.90, p = 0.84, 88 units) | no |
  | transport jerk down >= 20% | 30% (LDLJ transport -10.77 vs -11.12, p = 2e-07) | yes |
  | median time up <= 5% | 25.90 vs 25.90 s | yes |
  | dSR >= -0.05 | 0.453 vs 0.530, d -0.077 [-0.150, -0.003] (+48 / -71, McNemar p = 0.043) | no |

  - Gate counts: 5873 of 7975 switches blended (74%); 1429 skipped as still, 673 for a gripper change. Offline
    estimate was 81%.
  - Descriptive: chunk-switch roughness 0.0225 vs 0.0749 (-70%, p = 4e-16), whole-episode roughness -29%
    (p = 5e-16), in-chunk -1% (n.s.), |a| at switches -5% (p = 0.002), time unchanged.
  - The loss is in grasping: nothing in the left box 0.37 vs 0.31, right-cube rate 0.613 vs 0.663 (-0.050
    [-0.120, +0.020]), wrong cube 0.01 vs 0.03. The gate skips stops and gripper changes, but the slow descent to
    the cube is moving, so it is blended, and the grasp pose gets less precise.

## T3 mix: original + smooth demos + hinge (planned 2026-12-03 21:20, before any mix run)

> **Dropped 2026-12-05 (Jaemin): not run.** The project ends on C38H-A for both tasks; T3's combined model is
> C38H-A λ 0.2 (test passed, section "T3 combined"), and trossen's GPU goes to T4 PH and T4 C38H-A.

The two RQ2 levers did different things on the T3 test scenes: smooth (data) cut approach jerk 99% but its success
was inconclusive (-0.021 [-0.069, +0.028]); hinge λ 0.2 (loss) kept success (+0.013) with a smaller, approach-only
cut (42%). **mix** = B0 + 4k steps on the original and the smooth demos in one dataset (200 + 192 episodes,
`demos/merge_datasets.py`, normalisation stats of the original demos) with the RQ2 hinge (`t3_smooth_hinge_stage`,
λ 0.2): the original demos keep the precise approach, the smooth demos and the hinge make the motion smoother.
Everything else as the other RQ2 arms (same B0, seed 1000, 4k steps, batch 4, fresh LoRA): `exp_rq2.sh` arm
`mix_hinge` -> `mix_hinge_l0.2_s1000`. Runs on trossen after T4 PH, before the T4 RQ2 dev arms. The rules below are
checked by `mix_gate.py` from `compare.py`'s `summary.json`.

- **Dev screen** (torch seed 0, beside the existing dev runs; `reports/final/rq2_dev_mix_s1000`, `..._vs_hinge`).
  mix goes to the test scenes only if all of these hold:
  1. approach dimensionless jerk vs control down >= 40% (hinge λ 0.2 on dev: 29%), **and** approach LDLJ smoother
     than hinge λ 0.2 itself (`--ref hinge_l0.2`: median difference > 0, Wilcoxon p < 0.05);
  2. dSR vs control >= -0.02 (point estimate). One dev run cannot resolve SR gaps under ~0.08: the CI rule
     (lower bound >= -0.05) fails even hinge λ 0.2 on dev (-0.060), so it is applied on the test scenes;
  3. median completion time vs control up by at most 5%.
- **Test, once, only if the screen passes** (200 test scenes x 2 colours, torch seeds 0 and 1, beside the existing
  `control_s1000` and `hinge_l0.2_s1000` test runs). mix replaces the hinge as the RQ2 part of T3's combined model if
  1. the RQ2 claim vs control holds, as for hinge: SR CI lower bound >= -0.05, approach jerk down >= 20%, time up
     <= 5%; **and**
  2. vs hinge λ 0.2: SR CI lower bound >= -0.05 and approach LDLJ smoother (median difference > 0, p < 0.05).
- **If it wins**, T3's DH uses the look-demo version: Dongheon's look demos + our spline look demos (`look_smooth`)
  in one BC dataset + the `t3_looksmooth` hinge (λ matched as above). T4 has no smooth demos; whether to build a
  T4 spline generator is decided only then.
- **If the screen or the test fails**, DH keeps the hinge, and mix is reported as "mixing the smooth demos in did not
  beat the hinge".
- Reported, not part of the decision: right-only, whole-episode LDLJ and SPARC (hinge did not change them, smooth
  improved them).

## Measured offline (laptop, no GPU)

**Chunk-boundary and pause-free roughness (2026-12-06, descriptive, no claim).**
- Tool: `final_study/boundary_smooth.py`. It uses the chunk-boundary roughness of Brian's `tools/boundary_jerk.py`
  (issue #47), copied unchanged, plus a pause-free roughness. A pause is >= 20 steps with max |arm command|
  <= 0.01, the `look_pause_stages` rule without the gripper condition. The input is the recorded actions of
  existing runs; nothing was re-run.
- Tables: `reports/lab/boundary_t3_test`, `reports/final/boundary_t3_rq2_test`, `reports/lab/boundary_t4_dev` (laptop).
- **The hinge removes roughness inside chunks, not at chunk switches.** Paired medians on the episodes both models
  solve, Wilcoxon p:

  | Comparison | pairs | interior | boundary | overall | pause-free | boundary \|a\| | time |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | T3 test: hinge λ 0.2 vs control (B0 + 4k both) | 335 | -40% (p 2e-33) | -7% (p 0.31) | -21% (p 4e-25) | -21% | -2% (p 0.24) | +4% (p 0.14) |
  | T3 test: C38H-A vs C38 | 632 | -12% (p 3e-30) | +2% (p 0.28) | -9% (p 3e-17) | -8% (p 9e-18) | +2% (p 0.94) | +0% |
  | T4 dev: C38H-A vs P | 91 | -5% (p 0.016) | -5% (p 0.039) | -6% (p 6e-4) | -6% | -6% | -2% |
  | T4 dev: PH vs P | 114 | -2% (p 0.04) | -4% (p 0.24) | -4% (p 0.005) | -4% | -1% | -1% |

  - This is expected from the design: the hinge scores 10-action windows inside one predicted chunk
    (`ctx_prior.py`), so it never sees a switch.
  - RTC (issue #47) acts at the switch: on Brian's runs, W=1 cut boundary roughness by 31-40%.
  - The two are complementary.
- Boundary stencils are 7% of the steps, but they carry 29-30% of the summed roughness (T3 test, solved episodes:
  C38 28.8%, B0 29.8%, C38H-A 33.0%). The other ~70% is inside chunks.
- Look pause, T3 test: median pause 1.05 s for both C38 and C38H-A. Pause-free roughness is -8% for C38H-A. So the
  pause is a time cost, as Brian proposed, and the hinge result does not depend on it.

**Noise between training seeds.** `compare.py` on the seed 1001 / 1002 baselines (branch
`issue-12-seed-baselines`) reproduces Table I (SR 0.535 / 0.545, right-only 0.265 / 0.295). Their
difference is -0.010 [-0.090, +0.075]: single runs on 100 scenes cannot resolve gaps under ~0.08.

**What the motion statistics depend on** (`priors/t3_orig_fit_report.json`, GMM, 200 demos, 30 held out):

| Prior | Held-out log-lik per window (nats) |
| --- | --- |
| context-free | -2.29 |
| stage | 3.27 (**+5.56**) |
| stage + colour word | 2.12 (**-1.15** vs stage) |

The stage explains the motion; the colour word adds nothing (also eta^2 <= 0.005, direction
decoding 55% vs 50%). So language belongs in the "where" part (contrastive loss), and
`prior_stage_instr` is expected to equal `prior_stage`. That is a finding to report.

**Why a new prior.** A GMM likelihood fitted to the stop-and-go demos rewards being like them: it
penalises windows smoother than the demos as much as rougher ones, and it says what the flow loss
already says (midterm: rollouts more planner-like, jerk unchanged). The hinge has a different
target (the smooth demos), is one-sided, and works on speed-normalised roughness (log RMS of the 1st
and 2nd differences minus log RMS of the actions), so it cannot slow the robot down by itself.
Thresholds are set so 90% of smooth-demo windows have zero penalty.

**The hinge needs the stage** (`priors/t3_smooth_hinge_fit_report.json`, fitted on the 192 smooth demos):

| Hinge | Held-out smooth windows penalised | Mean penalty of the original demos |
| --- | --- | --- |
| context-free | 9.2% | 0.0002 (cannot tell the two apart) |
| stage | 8.9% | 0.158 (53% of windows; approach 0.24, press 0.12) |

Without the stage, the pooled thresholds are loose enough to pass the stop-and-go demos too.

**Demos.** The pipeline runs on a laptop (RTX 4050), about 1 h per variant. The stop frames for red
and blue look the same and show both sliders. Measured on the datasets (actions only):

| Dataset | Demos (red/blue) | Median length | Approach roughness (mean abs. 2nd diff.) | Stop before close | Hinge penalty |
| --- | --- | --- | --- | --- | --- |
| original | 200 (100/100) | 102 | 0.0160 | none | 0.158 |
| smooth | 192 (98/94) | 94 | 0.0017 | none | 0.010 |
| look_planner, 10-step stop | 178 (89/89) | 124 | 0.0109 | 8-11 steps | 0.294 |
| look_smooth, 10-step stop | 192 (98/94) | 118 | 0.0094 | 7-10 steps | 0.126 |
| **look_planner** (30-step stop, used) | 179 (90/89) | 144 | 0.0082 | 28-31 steps | 0.691 |
| **look_smooth** (30-step stop, used) | 191 (99/92) | 138 | 0.0068 | 27-30 steps | 0.484 |

look_planner dropped 3 scenes on planning and 19 where the press did not toggle the instructed
slider alone (look_smooth: 0 and 5). A 10-step stop can pass without a replan (every 25 actions),
so the look demos use `--look-steps 30` (Dongheon's look expert also holds 30); the 10-step sets
are kept as `outputs/demos/look_{planner,smooth}_d10`. The longer stop lowers the mean roughness
(more still steps) and raises the hinge penalty (still windows are not like the smooth demos);
neither look set is trained with the hinge. Over the whole demo, look_smooth is the smoother of the
two (0.0044 vs 0.0070).

## Still needed

| What | Why |
| --- | --- |
| A GPU (Dongheon's RTX 3090 or shu4dev's L40S) and the `outputs/demos/` folder copied there | all training and evaluation |
| Merged 20k baselines for seeds 1001 / 1002 (`BASE_1001`, `BASE_1002`) | shu4dev's issue-12 runs |
| Seed 1000 baseline | `t3_baseline_lora20k.zip` from Josh (in the repo root; move it to `outputs/`) |

The midterm's own look demos, step counts and run folders are not available, so RQ1 is an
independent re-implementation and every comparison is re-run on one machine.

## Running (GPU machine)

```bash
source ~/venvs/metafine/env.sh            # or: export ENV_SETUP=~/venvs/metafine/env.sh
export BASE_1000=.../t3_baseline_lora20k BASE_1001=... BASE_1002=...
DRY_RUN=1 TRAIN_SEEDS=1000 bash final_study/exp_rq2.sh      # print every command first

# phase 1: seed 1000 everywhere (~52 GPU h)
bash final_study/exp_seed_variance.sh
TRAIN_SEEDS=1000 bash final_study/exp_rq2.sh
TRAIN_SEEDS=1000 bash final_study/exp_rq1.sh
TRAIN_SEEDS=1000 PREFIX=final DEMOS_PAUSE=$PWD/outputs/demos/look_smooth/lerobot ORIG_CELL_SEEDS= \
  bash final_study/exp_rq1.sh

# phase 2: seeds 1001 / 1002 for the headline comparisons only (~42 GPU h)
TRAIN_SEEDS="1001 1002" ARMS="control smooth prior_hinge_stage" bash final_study/exp_rq2.sh
TRAIN_SEEDS="1001 1002" ORIG_CELL_SEEDS= bash final_study/exp_rq1.sh

# phase 3: test scenes, once (~6 GPU h)
MODELS=final_study/test_models.txt bash final_study/exp_test_eval.sh

python final_study/compare.py --ref control --out reports/final/rq2_dev \
  --model control='runs/final/dev/control_s*' --model smooth='runs/final/dev/smooth_s*' \
  --model hinge='runs/final/dev/prior_hinge_stage_*' --model blend5_control='runs/final/dev/blend5_control_s*'
```

Scripts skip finished steps, so restart after a crash. Leaf models' merged copies (6.6 GB) are
deleted after their dev evals unless `KEEP_MERGED=1`; `exp_test_eval.sh` re-merges from the adapters.

**Budget** (20k steps ~ 12 h on a 12 GB RTX 5070, so ~2.2 s/step; contrastive ~2x per step;
eval ~10 min per 200 episodes): phase 1 ~52 h, phase 2 ~42 h, phase 3 ~6 h. If time is short, drop
phase 2's RQ2 seeds first, then the original-demo cell; keep the step-matched controls.

**Lambdas.** GMM `PRIOR_LAMBDA=1e-3` (midterm value, so the context is the only change). Hinge
`HINGE_LAMBDA=5e-2`: on original demo windows perturbed by 0.05 x action std, the hinge penalty rises
from 0.14 to 0.91 while the stage GMM's NLL rises from -8 to 27, so 5e-2 gives the hinge about the
pull the GMM has at 1e-3. Check `outputs/final/<run>.prior.csv` (step, flow loss, prior term,
per-stage terms) after the first few hundred steps: the prior term times lambda should be of the
order of the flow loss, not far above it.

**Where the prior acts (`PRIOR_TMAX`).** pi0 draws the noise level from Beta(1.5, 1): 65% of training
samples have t > 0.5, only 16% t < 0.3. At high t the one-step estimate is close to an average of demos
and already smooth. Seed 1000 at λ = 5e-2: the hinge term fell 66% in training, approach jerk in the
rollouts only 19% (target 20%). `PRIOR_TMAX=0.3` applies the term only below t = 0.3, where the estimate
is the executed chunk's fine detail; the run name gets `_t0.3`.

Blending
`BLEND_K=5`; temporal ensembling has cost success elsewhere (SEAM: 94.8% -> 82.7%), so read SR first.

## Tests

```bash
pytest final_study/tests                                         # ~50 s, no GPU
RUN_PI0_TINY=1 pytest final_study/tests/test_train_hook_tiny_pi0.py   # real PI0Pytorch.forward on CPU, ~6.5 GB RAM
RUN_PI0_TINY=1 PI0_TINY_PRIOR=final_study/priors/t4_orig_hinge_spec_stage.npz pytest final_study/tests/test_train_hook_tiny_pi0.py
```

## Not built

- Perception sweep of the final model (`tools/run_eval.py --mode perception`) for the official
  Perception AUSC (organizers' T3: 0.346).
- lerobot 0.4.4 also ships RTC (real-time chunking) for `predict_action_chunk`; it would replace the
  simple cross-fade but needs its own execution loop.
