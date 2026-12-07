"""Counterfactual preference loss (research iter-003): flow-DPO on same-observation word pairs, B0 as the reference.
Imported by dagger/train.py when T3_PREF=<pairs.json> (look/pref.py pairs); patches PI0Policy.forward (training only).

Every step adds k = PREF_K pairs drawn from the train split. A pair = (pause frame of one colour's look demo, prompt of
word w, chosen a+ = w's demo chunk, rejected a- = the other colour's demo chunk at the same offset o before the
divergence frame). Both chunks are 50 steps of the BC dataset itself, so the pairs add no data. With one noise and
time draw per pair, shared by a+ / a- and by policy / reference:

    e(a)   = mean |u - v(x_t(a))|^2 over chunk steps k >= o (where the demos can differ), not padded, arm dims 0..6
    e_ref  = the same with the LoRA adapters off (= merged B0), no grad
    L_pref = -log sigmoid(-beta [(e(a+) - e_ref(a+)) - (e(a-) - e_ref(a-))])
    loss   = L_BC (lerobot's, unchanged) + (2 / beta) mean L_pref      beta = PREF_BETA = 40

At step 0 the LoRA B matrices are zero, so e = e_ref and L_pref = log 2 (logged; the smoke run checks it).
Guard (pre-registered): if the chosen chunk's relative drift (e(a+) - e_ref(a+)) / e_ref(a+), mean over steps
901-1000, exceeds +0.20, training stops (likelihood displacement) and PREF_LOG.kill is written.
PREF_LOG gets per step: step, bc loss, L_pref, margin (beta [...]), preference accuracy, chosen drift, |e - e_ref| max.
On the first call the pair preprocessing is checked against the training batch (same frame -> same tensors).

PREF_BRANCH=1 (research iter-007, look/pref_br.py pairs): also k_b = PREF_KB = 2 branch pairs per step at
mid-approach states (frame 0 of iter-001's matched ctl / cf segments; obs from ctl; prompt own colour: chosen ctl,
rejected cf; prompt other colour: chosen cf, rejected ctl), error over the executed steps 0-24 and the arm dims, its
own CPU generator, its noise / time draws inside torch.random.fork_rng (so BC and pause draws equal P's), weight
PREF_BRANCH_W (1; 0 only for the RNG check) x 2 / beta, separate backward. Branch drift guard as the pause one.
Branch-pair accuracy on the within-pool split (no grad) at steps 1000-4000 -> PREF_LOG.held; <= 0.60 at 2000 = KILL.

PREF_SUM=1 with PREF_BRANCH=1 (research iter-009, C21): per step ONE branch state with both prompts (the same 4
samples, sharing one noise and time draw) and one loss -log sigmoid((m_own + m_swapped) / 2) = -log sigmoid(-beta/2 dW),
dW = the shift against B0 of W = [e(ctl|own) - e(cf|own)] - [e(ctl|other) - e(cf|other)]; the word-free shift cancels.
The held read becomes W on the within-pool split (policy alone, R_W draws per state, `held_w`), with the gate at
PREF_GATE_AT (1000): KILL unless the scene-bootstrap 95 % CI upper bound < 0 and the mean <= W_LINE. Extra guards at
step 1000 (means over 901-1000): pause margin < 0.5 x P's, bc loss > 1.5 x P's. Rule: research/iterations/iter-009.

PREF_AIM=<research/work/aim/pairs.json> (research iter-021, default off): also k_a = PREF_KA = 2 aim pairs per step. A pair
= the first frame of a matched chosen / rejected segment (research/work/aim/pairs.py: the arm moved off the push axis at
the end of the look pause; chosen re-centres then presses, rejected presses at the offset), the own-colour prompt,
error over steps 0-24 and the arm dims, B0-anchored margin as the branch term, weight PREF_AIM_W x 2 / beta, its own
CPU generator and noise / time draws inside fork_rng (BC and branch draws unchanged). PREF_AIM_BC=1 replaces the pair
loss with BC on the chosen chunks only (stage 2's arm D). At PREF_AIM_HELD_AT steps (default 1,1000,2000) the held
pairs are read without the reference: the share with e(chosen) < e(rejected), by delta sign -> PREF_LOG.aim.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate

from lerobot.policies.pi0 import modeling_pi0 as M
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

_P = json.loads(Path(os.environ["T3_PREF"]).read_text())
PAIRS = _P["train"]                                                     # [red index, blue index, offset, seed]
BRANCH = _P["branch_train"] if os.environ.get("PREF_BRANCH") else None  # [ctl index, cf index, seed, own colour]
#                                                                         T2: [..., seed, own instr., other instr.]
HELD_B = _P.get("branch_held") if BRANCH else None
KB = int(os.environ.get("PREF_KB", "2"))
WB = float(os.environ.get("PREF_BRANCH_W", "1"))
HELD_AT = {int(x) for x in os.environ.get("PREF_HELD_AT", "1000,2000,3000,4000").split(",")}
SUM = bool(os.environ.get("PREF_SUM")) and BRANCH is not None
assert BRANCH or not os.environ.get("PREF_SUM"), "PREF_SUM needs PREF_BRANCH=1"
GATE_AT = int(os.environ.get("PREF_GATE_AT", "1000"))
assert not SUM or GATE_AT in HELD_AT, "the iter-009 gate step must be one of PREF_HELD_AT"
DOSE = bool(os.environ.get("PREF_DOSE"))    # iter-010: branch term only (no pause term, no BC pass, no guards or gate kill)
assert SUM or not DOSE, "PREF_DOSE needs PREF_SUM=1"
STOP_AT = int(os.environ.get("PREF_STOP_AT", "0"))
XFER = _P.get("branch_xfer") if DOSE else None   # iter-010: the 109 split states, read once at STOP_AT
DOSE_BC = bool(os.environ.get("PREF_DOSE_BC"))   # iter-011: PREF_DOSE with lerobot's BC pass kept
NEAR = _P.get("branch_near") if DOSE else None   # iter-011: untrained states of the trained scenes
XFER_AT = {int(x) for x in os.environ.get("PREF_XFER_AT", str(STOP_AT)).split(",")}
SAVE_AT = {int(x) for x in os.environ.get("PREF_SAVE_AT", "").split(",") if x}   # LoRA weights for offline reads
BRANCH_SEED = int(os.environ.get("PREF_BRANCH_SEED", "7"))   # iter-017: 7 = the branch draws of every run before it
R_W, W_LINE = 16, -0.021                    # draws per state; 1/4 of the hinge model's held W (iter-008)
P_REF = {"margin": 4.69, "bc": 0.090}       # P's log (research/work/pref/t3_pref.csv), means over steps 901-1000
CF_ROOT = Path(os.environ.get("PREF_CF_ROOT") or Path(__file__).resolve().parents[1] / "research/work/cf")  # T1: research/work/t1/cf
AIM = os.environ.get("PREF_AIM")                  # iter-021: aim pairs (default off)
_A = json.loads(Path(AIM).read_text()) if AIM else {}
AIM_ROOT = Path(AIM).parent if AIM else None
KA = int(os.environ.get("PREF_KA", "2"))
WA = float(os.environ.get("PREF_AIM_W", "1"))
AIM_BC = bool(os.environ.get("PREF_AIM_BC"))
AIM_HELD_AT = {int(x) for x in os.environ.get("PREF_AIM_HELD_AT", "1,1000,2000").split(",") if x}
AIM_SEED = int(os.environ.get("PREF_AIM_SEED", "21"))
SWAP = {"red": "blue", "blue": "red", "cap": "body", "body": "cap"}   # T3 colours, T1 parts
K = int(os.environ.get("PREF_K", "2"))
BETA = float(os.environ.get("PREF_BETA", "40"))
LOG = os.environ.get("PREF_LOG")
ARM = 7
GUARD = (900, 1000, 0.20)
_arg = lambda k: next(a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}="))  # noqa: E731
_state = {"step": 0, "drift": [], "drift_b": [], "ds": None, "pre": None, "lora": None, "ctl": None, "cf": None,
          "gen_b": torch.Generator().manual_seed(BRANCH_SEED), "pm": [], "bc": [],
          "gen_a": torch.Generator().manual_seed(AIM_SEED), "actl": None, "arej": None,
          "gen": torch.Generator().manual_seed(int(next((a.split("=", 1)[1] for a in sys.argv
                                                         if a.startswith("--seed=")), "1000")))}
_forward = M.PI0Policy.forward


def _setup(policy):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from peft.tuners.tuners_utils import BaseTunerLayer
    root, cfg = _arg("dataset.root"), policy.config
    ds = LeRobotDataset(Path(root).name, root=root, video_backend="pyav",
                        delta_timestamps={ACTION: [i / 30 for i in cfg.action_delta_indices]})
    # as lerobot_train.py builds the training preprocessor (policy.path given, not resuming)
    pre, _ = make_pre_post_processors(
        policy_cfg=cfg, pretrained_path=_arg("policy.path"), dataset_stats=ds.meta.stats,
        preprocessor_overrides={
            "device_processor": {"device": "cuda"},
            "normalizer_processor": {"stats": ds.meta.stats, "features": {**cfg.input_features, **cfg.output_features},
                                     "norm_map": cfg.normalization_mapping},
            "rename_observations_processor": {"rename_map": json.loads(_arg("rename_map"))}})
    if BRANCH:
        import glob
        import pandas as pd
        _state["ctl"] = LeRobotDataset("dataset_ctl", root=CF_ROOT / "dataset_ctl", video_backend="pyav",
                                       delta_timestamps={ACTION: [i / 30 for i in cfg.action_delta_indices]})
        cf = pd.concat([pd.read_parquet(f, columns=["index", "action"])
                        for f in glob.glob(str(CF_ROOT / "dataset_cf/data/**/*.parquet"), recursive=True)])
        _state["cf"] = cf.set_index("index")["action"]                   # cf chunks without decoding cf video
    if AIM:
        import glob
        import pandas as pd
        _state["actl"] = LeRobotDataset("dataset_ctl", root=AIM_ROOT / "dataset_ctl", video_backend="pyav",
                                        delta_timestamps={ACTION: [i / 30 for i in cfg.action_delta_indices]})
        rej = pd.concat([pd.read_parquet(f, columns=["index", "action"])
                         for f in glob.glob(str(AIM_ROOT / "dataset_rej/data/**/*.parquet"), recursive=True)])
        _state["arej"] = rej.set_index("index")["action"]
    lora = [m for m in policy.modules() if isinstance(m, BaseTunerLayer)]
    assert lora, "no LoRA layers: the reference (adapters off) would equal the policy"
    _state.update(ds=ds, pre=pre, lora=lora)


def _check_pre(batch):
    """The training batch's first frame through our path must give the same tensors (same preprocessing)."""
    item = _state["ds"][int(batch["index"][0])]
    mine = _state["pre"](default_collate([item]))
    for k in (OBS_STATE, OBS_LANGUAGE_TOKENS, ACTION, "observation.images.base_0_rgb"):
        assert torch.allclose(mine[k].float(), batch[k][:1].float(), atol=1e-5), f"pair preprocessing differs in {k}"


def pair_batch():
    """2k samples [a+_1, a-_1, a+_2, ...]: the obs and prompt of word w with w's chunk, then the other chunk."""
    ds, items, offs = _state["ds"], [], []
    for i in torch.randint(len(PAIRS), (K,), generator=_state["gen"]).tolist():
        red, blue, o, _ = PAIRS[i]
        w = int(torch.randint(2, (1,), generator=_state["gen"]))           # 0 red, 1 blue
        mine, other = (ds[red], ds[blue]) if w == 0 else (ds[blue], ds[red])
        for a in (mine, other):
            items.append({**mine, ACTION: a[ACTION], f"{ACTION}_is_pad": a[f"{ACTION}_is_pad"]})
        offs += [o, o]
    return _state["pre"](default_collate(items)), torch.tensor(offs)


def branch_batch(entries, prompts):
    """2 samples per (entry, prompt): obs of the ctl frame, prompt 0 own / 1 other colour, chosen then rejected.
    4-field entries (T3, T1) name the own word and SWAP gives the other prompt. A 5th field carries the other prompt:
    the cf word when the 4th field is the own word (T4, three colours: cfpo/t4_pairs.py), or the whole other
    instruction when the 4th field is the whole own instruction (T2, K = 3: cfpo/t2_pairs.py)."""
    items = []
    for (ci, fi, _, colour, *rest), w in zip(entries, prompts):
        it = _state["ctl"][ci]
        whole = bool(rest) and " " in colour                  # T2: the 4th and 5th fields are whole instructions
        if whole:
            assert it["task"] == colour, f"ctl task {it['task']!r} is not {colour!r}"
        else:
            assert it["task"].split().count(colour) == 1, f"ctl task {it['task']!r} lacks {colour}"
        n = it[ACTION].shape[0]
        cfa = torch.tensor(np_stack([_state["cf"][fi + k] for k in range(n)]), dtype=it[ACTION].dtype)
        ctl_a, pad = it[ACTION], torch.zeros(n, dtype=torch.bool)
        assert not it[f"{ACTION}_is_pad"].any(), "branch chunk padded"
        if w == 0:
            task = it["task"]
        elif whole:
            task = rest[0]
        elif rest:
            task = " ".join(rest[0] if x == colour else x for x in it["task"].split(" "))
        else:
            task = " ".join(SWAP.get(x, x) for x in it["task"].split(" "))
        for a in ((ctl_a, cfa) if w == 0 else (cfa, ctl_a)):
            items.append({**it, "task": task, ACTION: a, f"{ACTION}_is_pad": pad})
    return _state["pre"](default_collate(items))


def aim_batch(entries, chosen_only=False):
    """2 samples per entry (1 with chosen_only): obs of the chosen segment's first frame, own prompt, chosen then
    rejected chunk."""
    items = []
    for ci, ri, _, colour, _ in entries:
        it = _state["actl"][ci]
        assert it["task"].split().count(colour) == 1, f"aim task {it['task']!r} lacks {colour}"
        n = it[ACTION].shape[0]
        rows = [_state["arej"].get(ri + k) for k in range(n)]
        last = max(i for i, r in enumerate(rows) if r is not None)
        rej = torch.tensor(np_stack([rows[min(k, last)] for k in range(n)]), dtype=it[ACTION].dtype)
        for a in ((it[ACTION],) if chosen_only else (it[ACTION], rej)):
            items.append({**it, ACTION: a, f"{ACTION}_is_pad": torch.zeros(n, dtype=torch.bool)})
    return _state["pre"](default_collate(items))


def aim_term(policy, n_steps):
    """iter-021: KA aim pairs (or, with PREF_AIM_BC, BC on their chosen chunks), own generator and noise draws."""
    idx = torch.randint(len(_A["aim_train"]), (KA,), generator=_state["gen_a"]).tolist()
    ents = [_A["aim_train"][i] for i in idx]
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(30_000 + _state["step"] + 1_000_000 * AIM_SEED)
        torch.cuda.manual_seed(30_000 + _state["step"] + 1_000_000 * AIM_SEED)
        if AIM_BC:
            loss, _ = _forward(policy, aim_batch(ents, chosen_only=True))
            (WA * loss).backward()
            return float(loss), 0.0, 0.0, 0.0, 0.0, None, 0.0
        return pref_term(policy, n_steps, batch=aim_batch(ents), offs=torch.zeros(2 * KA, dtype=torch.long), end=25,
                         weight=WA, k=KA)


def held_aim(policy, n_steps, chunk=2):
    """Share of held aim pairs with e(chosen) < e(rejected) for the policy alone (no reference), by delta sign;
    one shared noise / time draw per pair, fixed seed, no grad."""
    ents = _A["aim_held"]
    wins = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]), torch.no_grad():
        torch.manual_seed(40_000)
        torch.cuda.manual_seed(40_000)
        for s in range(0, len(ents), chunk):
            b = aim_batch(ents[s:s + chunk])
            k = len(ents[s:s + chunk])
            images, img_masks = policy._preprocess_images(b)
            state, actions = policy.prepare_state(b), policy.prepare_action(b)
            noise = policy.model.sample_noise(actions[::2].shape, actions.device).repeat_interleave(2, 0)
            time = policy.model.sample_time(k, actions.device).repeat_interleave(2, 0)
            loss = policy.model.forward(images, img_masks, b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK],
                                        state, actions, noise=noise, time=time)
            e = loss[:, :25, :ARM].mean((1, 2)).view(k, 2)
            wins += (e[:, 0] < e[:, 1]).tolist()
    sign = np.array([x[4] > 0 for x in ents])
    w = np.array(wins, float)
    return float(w[sign].mean()), float(w[~sign].mean()), int(sign.sum()), int((~sign).sum())


def np_stack(rows):
    import numpy as np
    return np.stack([np.asarray(r, np.float32) for r in rows])


def branch_step_seed(step, seed=None):
    """Noise / time seed of the branch term at a step: 10000 + step for seed 7 (C24, C27), shifted for any other."""
    seed = BRANCH_SEED if seed is None else seed
    return 10_000 + step + (0 if seed == 7 else 1_000_000 * seed)


def branch_term(policy, n_steps):
    g = _state["gen_b"]
    if SUM:                                                    # one state, both prompts: [own ctl, own cf, sw cf, sw ctl]
        idx, prompts = [int(torch.randint(len(BRANCH), (1,), generator=g))] * 2, [0, 1]
    else:
        idx = torch.randint(len(BRANCH), (KB,), generator=g).tolist()
        prompts = torch.randint(2, (KB,), generator=g).tolist()
    batch = branch_batch([BRANCH[i] for i in idx], prompts)
    if _state["step"] == 1 and " " not in BRANCH[idx[0]][3]:  # G1 (word entries): the prompts differ in one token
        two = branch_batch([BRANCH[idx[0]]] * 2, [0, 1])
        t, am = two[OBS_LANGUAGE_TOKENS], two[OBS_LANGUAGE_ATTENTION_MASK]
        assert int((t[0] != t[2]).sum()) == 1 and torch.equal(am[0], am[2]), "prompts differ in more than the colour"
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(branch_step_seed(_state["step"]))
        torch.cuda.manual_seed(branch_step_seed(_state["step"]))
        k = len(idx)
        return pref_term(policy, n_steps, batch=batch, offs=torch.zeros(2 * k, dtype=torch.long), end=25,
                         weight=WB, k=k, summed=SUM)


def held_accuracy(policy, n_steps):
    """Branch-pair accuracy on the within-pool split: both prompts of every state, margin > 0, no grad."""
    entries = [e for e in HELD_B for _ in (0, 1)]
    prompts = [w for _ in HELD_B for w in (0, 1)]
    margins = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(20_000)
        torch.cuda.manual_seed(20_000)
        for s in range(0, len(entries), KB):
            b = branch_batch(entries[s:s + KB], prompts[s:s + KB])
            k = len(prompts[s:s + KB])
            margins.append(pref_term(policy, n_steps, batch=b, offs=torch.zeros(2 * k, dtype=torch.long), end=25,
                                     weight=0.0, k=k, grad=False)[5])
    m = torch.cat(margins)
    return float((m > 0).float().mean()), len(m)


def held_w(policy, chunk=2, entries=None):
    """W on the within-pool split (iter-009): per state R_W noise / time draws shared by its 4 samples, arm dims, steps
    0-24, no grad. Returns per state: W (policy alone), the own and swapped parts of dW and the 4 drifts vs B0."""
    rows = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for i, ent in enumerate(HELD_B if entries is None else entries):
            torch.manual_seed(20_000 + i)
            torch.cuda.manual_seed(20_000 + i)
            b = branch_batch([ent, ent], [0, 1])
            b = {k: (v.repeat(chunk, *[1] * (v.dim() - 1)) if torch.is_tensor(v) else v) for k, v in b.items()}
            images, img_masks = policy._preprocess_images(b)
            args = (images, img_masks, b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK],
                    policy.prepare_state(b), policy.prepare_action(b))
            e, r = [], []
            for _ in range(R_W // chunk):
                noise = policy.model.sample_noise(args[-1][::4].shape, args[-1].device).repeat_interleave(4, 0)
                time = policy.model.sample_time(chunk, args[-1].device).repeat_interleave(4, 0)
                for off, out in ((False, e), (True, r)):
                    for layer in _state["lora"]:
                        layer._disable_adapters = off
                    with torch.no_grad():
                        loss = policy.model.forward(*args, noise=noise, time=time)
                    out.append(loss[:, :25, :ARM].float().mean((1, 2)).view(chunk, 4))
            for layer in _state["lora"]:
                layer._disable_adapters = False
            e, r = torch.cat(e).cpu().numpy(), torch.cat(r).cpu().numpy()   # draws x [own ctl, own cf, sw cf, sw ctl]
            d = e - r
            rows.append([((e[:, 0] - e[:, 1]) - (e[:, 3] - e[:, 2])).mean(), (d[:, 0] - d[:, 1]).mean(),
                         -(d[:, 3] - d[:, 2]).mean(), *(d / r).mean(0), r.mean()])
    return np.asarray(rows)


def w_gate(w, seeds, line=W_LINE, n_boot=2000):
    """Mean W, scene-bootstrap 95 % CI, and the iter-009 gate (CI upper bound < 0 and mean <= line)."""
    seeds, rng = np.asarray(seeds), np.random.default_rng(0)
    groups = [np.flatnonzero(seeds == u) for u in np.unique(seeds)]
    boot = [w[np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])].mean()
            for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(w.mean()), float(lo), float(hi), bool(hi < 0 and w.mean() <= line)


def _kill(msg):
    if LOG:
        Path(LOG + ".kill").write_text(msg + "\n")
    raise SystemExit(f"[pref] {msg}")


def pair_margins(e, e_ref, k, summed=False):
    """Per-pair DPO margins from (2k,) errors ordered [chosen, rejected] per pair. summed: consecutive pairs are the
    own and swapped prompt of one state, and the margin is their mean (the word-free shift cancels)."""
    d = (e - e_ref).view(k, 2)                                            # [chosen, rejected] per pair
    margin = -BETA * (d[:, 0] - d[:, 1])
    return (margin.view(-1, 2).mean(1) if summed else margin), d


def pref_term(policy, n_steps, batch=None, offs=None, end=None, weight=1.0, k=K, grad=True, summed=False):
    if batch is None:
        batch, offs = pair_batch()
    images, img_masks = policy._preprocess_images(batch)
    tok, lmask = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    state, actions = policy.prepare_state(batch), policy.prepare_action(batch)
    rep = 4 if summed else 2                                   # summed: one draw for the 4 samples of a state
    noise = policy.model.sample_noise(actions[::rep].shape, actions.device).repeat_interleave(rep, 0)
    time = policy.model.sample_time(2 * k // rep, actions.device).repeat_interleave(rep, 0)
    steps = torch.arange(n_steps, device=actions.device)
    m = ((steps[None] >= offs.to(actions.device)[:, None]) & ~batch[f"{ACTION}_is_pad"].bool())
    if end is not None:
        m &= steps[None] < end
    m = m.float()

    def err(off: bool):
        for layer in _state["lora"]:
            layer._disable_adapters = off
        with torch.no_grad() if off or not grad else torch.enable_grad():
            loss = policy.model.forward(images, img_masks, tok, lmask, state, actions, noise=noise, time=time)
        for layer in _state["lora"]:
            layer._disable_adapters = False
        return (loss[:, :, :ARM].mean(2) * m).sum(1) / m.sum(1)          # (2k,)

    e_ref = err(True)
    e = err(False)
    margin, d = pair_margins(e, e_ref, k, summed)
    l_pref = -F.logsigmoid(margin).mean()
    if grad:
        (weight * 2 / BETA * l_pref).backward()  # separate graph, as dagger/contrast.py: adds to this step's BC gradient
    r = e_ref.view(k, 2)
    c = slice(0, None, 2 if summed else 1)                     # summed: the guard watches the own-prompt ctl chunk
    drift, rej = (d[c, 0] / r[c, 0]).mean().item(), (d[:, 1] / r[:, 1]).mean().item()
    return (l_pref.item(), margin.mean().item(), (margin > 0).float().mean().item(), drift, d.abs().max().item(),
            margin.detach(), rej)


def forward(self, batch, reduction="mean"):
    if not self.training:
        return _forward(self, batch, reduction)
    if _state["ds"] is None:
        _setup(self)
        _check_pre(batch)
    _state["step"] += 1
    s = _state["step"]
    if AIM and s in AIM_HELD_AT:                               # before this step's graphs: the model after s - 1 updates
        pos, neg, n_pos, n_neg = held_aim(self, batch[ACTION].shape[1])
        if LOG:
            with open(LOG + ".aim", "a") as f:
                f.write(f"{s},{pos:.4f},{neg:.4f},{n_pos},{n_neg}\n")
    if SUM and s in HELD_AT:                                   # before this step's graphs: the model after s - 1 updates
        rows = held_w(self)
        mean, lo, hi, ok = w_gate(rows[:, 0], [e[2] for e in HELD_B])
        if LOG:
            with open(LOG + ".held", "a") as f:
                f.write(f"{s},{mean:.5f},{lo:.5f},{hi:.5f},{int(ok)}," + ",".join(f"{x:.5f}" for x in rows[:, 1:7].mean(0))
                        + f",{len(rows)}\n")
        if DOSE:
            np.save(f"{LOG}.held{s}.npy", rows)
        if s == GATE_AT and not ok and not DOSE:
            _kill(f"within-pool W {mean:+.4f} [{lo:+.4f}, {hi:+.4f}] fails the gate (CI < 0, <= {W_LINE}) "
                  f"at step {s}: KILL")
    if DOSE and s in SAVE_AT:
        torch.save({k: v for k, v in self.state_dict().items() if "lora_" in k}, f"{LOG}.lora{s}.pt")
    if DOSE and s in XFER_AT:
        for tag, ents in (("xfer", XFER), ("near", NEAR)):
            if not ents:
                continue
            rows = held_w(self, entries=ents)
            mean, lo, hi, ok = w_gate(rows[:, 0], [e[2] for e in ents])
            with open(f"{LOG}.{tag}", "a") as f:
                f.write(f"{s},{mean:.5f},{lo:.5f},{hi:.5f},{int(ok)}," + ",".join(f"{x:.5f}" for x in rows[:, 1:7].mean(0))
                        + f",{len(rows)}\n")
            np.save(f"{LOG}.{tag}{s}.npy", rows)
    if DOSE and s == STOP_AT:
        raise SystemExit(f"[pref] dose run read at step {s}: done")
    l_pref, margin, acc, drift, dmax = 0.0, 0.0, 0.0, 0.0, 0.0
    if not DOSE:
        l_pref, margin, acc, drift, dmax, _, _ = pref_term(self, batch[ACTION].shape[1])
    extra = ""
    if BRANCH:
        lb, mb, ab, db, _, _, rb = branch_term(self, batch[ACTION].shape[1])
        extra = f",{lb:.6f},{mb:.6f},{ab:.3f},{db:.6f},{rb:.6f}"
        if DOSE_BC:                                            # grads hold only the branch term here (BC backward comes later)
            extra += f",{torch.norm(torch.stack([q.grad.norm() for q in self.parameters() if q.grad is not None])):.4e}"
        if GUARD[0] < s <= GUARD[1]:
            _state["drift_b"].append(db)
    if AIM:
        la, ma, aa, da, _, _, ra = aim_term(self, batch[ACTION].shape[1])
        extra += f",{la:.6f},{ma:.6f},{aa:.3f},{da:.6f},{ra:.6f}"
    if DOSE and not DOSE_BC:                                   # no BC pass: the branch term already backpropagated
        loss, out = torch.zeros((), device=batch[ACTION].device, requires_grad=True), {"loss": 0.0}
    else:
        loss, out = _forward(self, batch, reduction)
    out.update(pref=l_pref, pref_margin=margin, pref_acc=acc)
    if LOG:
        with open(LOG, "a") as f:
            f.write(f"{s},{out['loss']:.6f},{l_pref:.6f},{margin:.6f},{acc:.3f},{drift:.6f},{dmax:.3e}{extra}\n")
    if DOSE:
        return loss, out
    if SUM and GUARD[0] < s <= GUARD[1]:
        _state["pm"].append(margin)
        _state["bc"].append(float(out["loss"]))
        if s == GUARD[1]:
            pm, bc = np.mean(_state["pm"]), np.mean(_state["bc"])
            if pm < 0.5 * P_REF["margin"] or bc > 1.5 * P_REF["bc"]:
                _kill(f"steps 901-1000 pause margin {pm:.3f} (P {P_REF['margin']}), bc {bc:.4f} (P {P_REF['bc']}): KILL")
    if BRANCH and not SUM and s in HELD_AT:
        acc_h, n = held_accuracy(self, batch[ACTION].shape[1])
        if LOG:
            with open(LOG + ".held", "a") as f:
                f.write(f"{s},{acc_h:.4f},{n}\n")
        if s == 2000 and acc_h <= 0.60:
            msg = f"within-pool branch-pair accuracy {acc_h:.3f} <= 0.60 at step 2000: KILL"
            if LOG:
                Path(LOG + ".kill").write_text(msg + "\n")
            raise SystemExit(f"[pref] {msg}")
    if BRANCH and s == GUARD[1] and sum(_state["drift_b"]) / len(_state["drift_b"]) > GUARD[2]:
        msg = f"branch chosen drift {sum(_state['drift_b']) / len(_state['drift_b']):+.3f} > {GUARD[2]} at step {s}: KILL"
        if LOG:
            Path(LOG + ".kill").write_text(msg + "\n")
        raise SystemExit(f"[pref] {msg}")
    if GUARD[0] < s <= GUARD[1]:
        _state["drift"].append(drift)
        if s == GUARD[1] and sum(_state["drift"]) / len(_state["drift"]) > GUARD[2]:
            msg = f"chosen drift {sum(_state['drift']) / len(_state['drift']):+.3f} > {GUARD[2]} at step {s}: KILL"
            if LOG:
                Path(LOG + ".kill").write_text(msg + "\n")
            raise SystemExit(f"[pref] {msg}")
    return loss, out


M.PI0Policy.forward = forward
