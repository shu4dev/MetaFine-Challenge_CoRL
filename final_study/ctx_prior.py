"""Context-conditioned motion prior: one GMM per (stage) or (stage, colour word).

Same features and GMM form as the midterm's context-free prior (``gmm_test/prior.py``: log RMS of
the actions, first and second differences of a 10-action window, per joint = 21 numbers), so the
three ablation arms differ only in the context they condition on:

    none          one GMM for every window                     (= midterm prior, refitted)
    stage         one GMM per stage (approach / press or transport / idle)  (no-language ablation)
    stage_instr   one GMM per (stage, colour word)             (full prior of the abstract)

A context with too few windows falls back to the next coarser one (stage_instr -> stage -> all).
Stages come from ``final_study.stages``; the colour is the "red"/"blue"(/"green" in T4) word of the instruction.
Fitting is a small numpy EM, so no scikit-learn is needed on the training machine.
"""

from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from final_study.stages import step_stages
from gmm_test.prior import W, MotionPrior, features

CONTEXTS = ("none", "stage", "stage_instr")
HEADS = ("gmm", "hinge", "hinge_spec")
COLOR_WORDS = ("red", "blue", "green")  # colour id = index; -1 = no or several colour words (T3: red/blue, T4: all three)
ARM = 7
# Window of the hinge_spec head: 1 s at 20 Hz, so the FFT bins are 1 Hz apart (a 10-action window
# would give 2 Hz bins, too coarse for the 1.5-3 Hz band; a whole 50-action chunk would mix stages:
# a T4 approach or transport lasts ~75 steps).
SPEC_W = 20



def roughness_features(win: torch.Tensor) -> torch.Tensor:
    """(N, W, 7) -> (N, 14): log RMS of the 1st and 2nd differences relative to log RMS of the actions,
    per joint (gmm_test/prior.features is [actions | 1st diff | 2nd diff], 7 each). Scaling a window
    leaves these unchanged, so a hinge on them penalises rough shapes, not speed."""
    x = features(win)
    return torch.cat([x[:, 7:14] - x[:, :7], x[:, 14:21] - x[:, :7]], dim=1)


def spectral_features(win: torch.Tensor) -> torch.Tensor:
    """(N, L, 7) -> (N, 5): Jaemin's ``motion_features`` (Code_Jaemin/motion_features.py: log RMS of the
    1st and 2nd differences and log spectral energy in the 0-1.5 / 1.5-3 / 3-5 / 5-10 Hz bands of the
    mean-removed, Hann-windowed window, joints pooled), made scale-free for a hinge: every term is taken
    relative to the window's signal power ``mean(a^2)``, so a faster window of the same shape scores
    the same and the hinge penalises roughness, not speed. The 0-1.5 Hz band is dropped: it is the
    motion itself, and more of it is not rougher. Kept, in order:

        log rms(d1) - log rms(a),  log rms(d2) - log rms(a),  log E_[1.5,3) - log mean(a^2),
        log E_[3,5) - log mean(a^2),  log E_[5,10] - log mean(a^2)

    As with ``roughness_features``, a still window (``a`` at the 1e-4 floor) scores 0 on the first two
    terms and is fitted per stage like any other demo window."""
    from Code_Jaemin.motion_features import FeatureSpec, motion_features

    f = motion_features(win, FeatureSpec(fps=20.0))  # (N, 6), EPS 1e-8 inside every log
    log_pow = torch.log(win.pow(2).mean(dim=(1, 2)) + 1e-8)[:, None]  # = 2 log rms(a), same floor
    return torch.cat([f[:, :2] - 0.5 * log_pow, f[:, 3:] - log_pow], dim=1)


def color_of(instruction: str) -> int:
    words = instruction.lower().replace(",", " ").replace(".", " ").split()
    hits = [i for i, c in enumerate(COLOR_WORDS) if c in words]
    return hits[0] if len(hits) == 1 else -1


def candidate_keys(context: str, stage: int, color: int) -> list[str]:
    """Most specific first; ``all`` always last."""
    if context not in CONTEXTS:
        raise ValueError(f"context must be one of {CONTEXTS}, got {context!r}")
    keys = []
    if context == "stage_instr" and color >= 0:
        keys.append(f"s{stage}_{COLOR_WORDS[color]}")
    if context in ("stage", "stage_instr"):
        keys.append(f"s{stage}")
    keys.append("all")
    return keys


# --------------------------------------------------------------------------- #
# Demos                                                                       #
# --------------------------------------------------------------------------- #

@dataclass
class DemoEpisode:
    episode_index: int
    first_index: int  # LeRobot global "index" of the episode's first frame
    instruction: str
    actions: np.ndarray  # (T, 8) raw (un-normalised) actions


def load_demo_episodes(dataset_root: str | Path) -> list[DemoEpisode]:
    """Episodes of a LeRobot v3 dataset (parquet only, no video)."""
    files = sorted(glob.glob(str(Path(dataset_root) / "data" / "*" / "*.parquet")))
    if not files:
        raise FileNotFoundError(f"no parquet files under {Path(dataset_root) / 'data'}")
    cols = ["action", "episode_index", "index", "task"]
    tables = [pq.read_table(f, columns=cols).to_pandas() for f in files]
    import pandas as pd

    df = pd.concat(tables).sort_values("index").reset_index(drop=True)
    out = []
    for ep, g in df.groupby("episode_index", sort=True):
        idx = g["index"].to_numpy()
        if not np.array_equal(idx, np.arange(idx[0], idx[0] + len(idx))):
            raise ValueError(f"episode {ep}: global index is not contiguous")
        out.append(DemoEpisode(int(ep), int(idx[0]), str(g["task"].iloc[0]),
                               np.stack(g["action"].to_numpy()).astype(np.float64)))
    return out


def windows(seq: np.ndarray, stride: int = 1, win_len: int = W) -> np.ndarray:
    """``(T, 7)`` -> ``(N, win_len, 7)`` sliding windows (``gmm_test.prior.windows`` for any length)."""
    if len(seq) < win_len:
        return np.zeros((0, win_len, seq.shape[1]), seq.dtype)
    idx = np.arange(0, len(seq) - win_len + 1, stride)[:, None] + np.arange(win_len)
    return seq[idx]


def demo_windows(episodes: list[DemoEpisode], stride: int = 1, win_len: int = W) -> dict[str, np.ndarray]:
    """All ``win_len``-action arm windows with the stage of their centre step and the colour id."""
    wins, stage, color, episode = [], [], [], []
    for ep in episodes:
        st = step_stages(ep.actions)
        w = windows(ep.actions[:, :ARM], stride, win_len)
        if not len(w):
            continue
        centres = np.arange(0, len(ep.actions) - win_len + 1, stride) + win_len // 2
        wins.append(w)
        stage.append(st[centres])
        color.append(np.full(len(w), color_of(ep.instruction)))
        episode.append(np.full(len(w), ep.episode_index))
    return {"win": np.concatenate(wins), "stage": np.concatenate(stage),
            "color": np.concatenate(color), "episode": np.concatenate(episode)}


class StageTable:
    """Stage of every frame of a dataset, looked up by LeRobot's global ``index``.

    During training the batch keeps ``index`` (the chunk's first frame) after preprocessing, so
    the stage of window ``j`` of a chunk is the stage of frame ``index + j + W // 2``, clamped to
    the episode's last frame (windows past the end are padding and are masked anyway).
    """

    def __init__(self, episodes: list[DemoEpisode], stage_fn=step_stages):
        n = max(ep.first_index + len(ep.actions) for ep in episodes)
        self.stage = np.full(n, -1, dtype=np.int64)
        self.last = np.full(n, -1, dtype=np.int64)
        for ep in episodes:
            sl = slice(ep.first_index, ep.first_index + len(ep.actions))
            self.stage[sl] = stage_fn(ep.actions)
            self.last[sl] = ep.first_index + len(ep.actions) - 1
        self._stage_t = torch.from_numpy(self.stage)
        self._last_t = torch.from_numpy(self.last)

    def window_stages(self, index: torch.Tensor, n_windows: int, win_len: int = W) -> torch.Tensor:
        """``index`` (B,) global frame of each chunk start -> (B, n_windows) stage per window."""
        index = index.reshape(-1).long().cpu()
        if (index < 0).any() or (index >= len(self.stage)).any() or (self._stage_t[index] < 0).any():
            raise KeyError("batch index not in the stage table: is PRIOR_DATASET_ROOT the training dataset?")
        centre = index[:, None] + torch.arange(n_windows)[None] + win_len // 2
        centre = torch.minimum(centre, self._last_t[index][:, None])
        return self._stage_t[centre]


# --------------------------------------------------------------------------- #
# GMM fitting (numpy EM, full covariance)                                     #
# --------------------------------------------------------------------------- #

def _log_components(z: np.ndarray, w: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    d = z.shape[1]
    out = np.empty((len(z), len(w)))
    for j in range(len(w)):
        chol = np.linalg.cholesky(covs[j])
        y = np.linalg.solve(chol, (z - means[j]).T)
        out[:, j] = (np.log(w[j]) - 0.5 * (y ** 2).sum(0) - np.log(np.diag(chol)).sum()
                     - 0.5 * d * np.log(2 * np.pi))
    return out


def _logsumexp(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=1, keepdims=True)))[:, 0]


def fit_gmm(z: np.ndarray, k: int, reg: float = 1e-3, iters: int = 300, tol: float = 1e-6,
            seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """EM for a full-covariance GMM on standardised features. Returns (w, means, covs, mean ll)."""
    n, d = z.shape
    rng = np.random.default_rng(seed)
    centres = [z[rng.integers(n)]]
    for _ in range(1, k):  # k-means++ seeding
        d2 = ((z[:, None, :] - np.asarray(centres)[None]) ** 2).sum(-1).min(1) + 1e-12
        centres.append(z[rng.choice(n, p=d2 / d2.sum())])
    means = np.asarray(centres, dtype=np.float64)
    eye = np.eye(d)
    covs = np.stack([np.cov(z.T) + reg * eye] * k)
    w = np.full(k, 1.0 / k)
    prev = -np.inf
    for _ in range(iters):
        logp = _log_components(z, w, means, covs)
        ll = _logsumexp(logp)
        resp = np.exp(logp - ll[:, None])
        nk = resp.sum(0) + 1e-10
        w = nk / n
        means = resp.T @ z / nk[:, None]
        for j in range(k):
            zc = z - means[j]
            covs[j] = (resp[:, j, None] * zc).T @ zc / nk[j] + reg * eye
        cur = float(ll.mean())
        if cur - prev < tol:
            break
        prev = cur
    ll = float(_logsumexp(_log_components(z, w, means, covs)).mean())
    return w, means, covs, ll


def _features_np(win: np.ndarray) -> np.ndarray:
    return features(torch.as_tensor(win, dtype=torch.float64)).numpy()


def fit_motion_prior(win_train: np.ndarray, win_val: np.ndarray, ks=(1, 2, 4, 8), reg: float = 1e-3,
                     std_floor: float = 0.1, n_init: int = 2) -> tuple[MotionPrior, dict]:
    """One GMM, K picked by held-out log-likelihood. ``std_floor`` keeps the near-constant
    features of still windows (idle stage) from blowing up the standardisation."""
    f_tr, f_va = _features_np(win_train), _features_np(win_val)
    mu, sd = f_tr.mean(0), np.maximum(f_tr.std(0), std_floor)
    z_tr, z_va = (f_tr - mu) / sd, (f_va - mu) / sd
    d = z_tr.shape[1]
    best = None
    tried = {}
    for k in ks:
        if len(z_tr) < 2 * k * (d + 1):
            continue
        fits = [fit_gmm(z_tr, k, reg=reg, seed=s) for s in range(n_init)]
        w, means, covs, _ = max(fits, key=lambda f: f[3])
        val = float(_logsumexp(_log_components(z_va, w, means, covs)).mean()) if len(z_va) else float("nan")
        tried[k] = round(val, 4)
        if best is None or val > best[0]:
            best = (val, k, w, means, covs)
    if best is None:
        raise ValueError(f"too few windows ({len(z_tr)}) to fit even K=1")
    val, k, w, means, covs = best
    info = {"K": k, "val_ll_std": round(val, 4), "val_ll_by_K": tried, "n_train": len(z_tr), "n_val": len(z_va)}
    return MotionPrior(w, means, covs, mu, sd), info


class HingeHead(torch.nn.Module):
    """One-sided roughness prior: zero while every relative-roughness feature (``roughness_features``)
    is at or below its threshold, quadratic above it. As a "log-prob" it returns -penalty, so it
    plugs into the same loss:

        penalty(w) = mean_f relu((r_f(w) - q_f) / s_f)^2

    Unlike the GMM it never penalises a window for being smoother than the reference.
    """

    kind = "hinge"
    win_len = W

    @staticmethod
    def feats(win: torch.Tensor) -> torch.Tensor:
        return roughness_features(win)

    def __init__(self, thr, scale):
        super().__init__()
        f = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64)  # noqa: E731
        self.register_buffer("thr", f(thr))
        self.register_buffer("scale", f(scale))

    def penalty(self, win: torch.Tensor) -> torch.Tensor:
        r = self.feats(win.double())
        return torch.relu((r - self.thr) / self.scale).pow(2).mean(1)

    def log_prob(self, win: torch.Tensor) -> torch.Tensor:
        return (-self.penalty(win)).to(win.dtype)


class SpectralHingeHead(HingeHead):
    """The same one-sided hinge on Jaemin's frequency features (``spectral_features``), on
    ``SPEC_W``-action windows."""

    kind = "hinge_spec"
    win_len = SPEC_W

    @staticmethod
    def feats(win: torch.Tensor) -> torch.Tensor:
        return spectral_features(win)


HINGE_CLASSES = {"hinge": HingeHead, "hinge_spec": SpectralHingeHead}


def _batched(fn, win: np.ndarray, batch: int = 20000) -> np.ndarray:
    """``fn`` over float64 windows in batches (the spectral features copy each window a few times)."""
    with torch.no_grad():
        return np.concatenate([fn(torch.as_tensor(win[i:i + batch], dtype=torch.float64)).numpy()
                               for i in range(0, len(win), batch)]) if len(win) else np.zeros((0,))


def fit_hinge(win_train: np.ndarray, win_val: np.ndarray, coverage: float = 0.9,
              scale_floor: float = 0.1, kind: str = "hinge", **_ignored) -> tuple[HingeHead, dict]:
    """Thresholds ``median_f + c * s_f`` with one shared ``c`` chosen so that a ``coverage`` share of
    the reference windows has zero penalty on all features at once (per-feature quantiles would
    penalise most reference windows, since any one of 14 features can exceed its own quantile).
    ``s_f`` is the feature's std, floored. ``kind``: ``hinge`` (``roughness_features``, W-action
    windows) or ``hinge_spec`` (``spectral_features``, SPEC_W-action windows)."""
    cls = HINGE_CLASSES[kind]
    if win_train.shape[1] != cls.win_len:
        raise ValueError(f"{kind} needs {cls.win_len}-action windows, got {win_train.shape[1]}")
    f_tr = _batched(cls.feats, win_train)
    med, scale = np.median(f_tr, axis=0), np.maximum(f_tr.std(0), scale_floor)
    c = max(float(np.quantile(((f_tr - med) / scale).max(axis=1), coverage)), 0.0)
    head = cls(med + c * scale, scale)
    info = {"coverage": coverage, "c": round(c, 4), "n_train": len(f_tr), "n_val": len(win_val)}
    if len(win_val):
        with torch.no_grad():
            pen = _batched(head.penalty, win_val)
        info.update(val_penalty_mean=round(float(pen.mean()), 4), val_frac_penalised=round(float((pen > 0).mean()), 4))
    return head, info


# --------------------------------------------------------------------------- #
# The conditional prior                                                       #
# --------------------------------------------------------------------------- #

class ConditionalMotionPrior(torch.nn.Module):
    def __init__(self, context: str, priors: dict[str, MotionPrior]):
        super().__init__()
        if context not in CONTEXTS:
            raise ValueError(f"context must be one of {CONTEXTS}, got {context!r}")
        if "all" not in priors:
            raise ValueError("a conditional prior needs an 'all' fallback head")
        self.context = context
        self.priors = torch.nn.ModuleDict(priors)
        lens = {getattr(h, "win_len", W) for h in priors.values()}
        if len(lens) != 1:
            raise ValueError(f"all heads of a prior need one window length, got {sorted(lens)}")
        self.win_len = lens.pop()  # actions per scored window (W, or SPEC_W for hinge_spec)

    def key(self, stage: int, color: int) -> str:
        return next(k for k in candidate_keys(self.context, stage, color) if k in self.priors)

    def log_prob(self, win: torch.Tensor, stage, color, raw: bool = False) -> torch.Tensor:
        """``win`` (N, W, 7) delta-action windows; ``stage``/``color`` (N,) ints -> (N,) log density.

        Default is the density of the standardised features, as in the midterm prior (the
        training loss). ``raw=True`` adds the standardisation Jacobian, so densities of different
        heads (and of different context modes) are comparable.
        """
        stage = torch.as_tensor(stage).reshape(-1).tolist()
        color = torch.as_tensor(color).reshape(-1).tolist()
        keys = [self.key(s, c) for s, c in zip(stage, color)]
        out = torch.empty(len(keys), dtype=win.dtype, device=win.device)
        for key in set(keys):
            idx = torch.tensor([i for i, k in enumerate(keys) if k == key], device=win.device)
            head = self.priors[key]
            lp = head.log_prob(win[idx])
            if raw and hasattr(head, "feat_std"):  # GMM heads only; a hinge is not a density
                lp = lp - torch.log(head.feat_std).sum().to(lp.dtype)
            out[idx] = lp
        return out

    @property
    def head_kind(self) -> str:
        kinds = {getattr(h, "kind", "gmm") for h in self.priors.values()}
        return kinds.pop() if len(kinds) == 1 else "mixed"

    def save(self, path: str | Path, meta: dict | None = None) -> None:
        arrays = {f"{key}.{name}": buf.cpu().numpy()
                  for key, head in self.priors.items() for name, buf in head.state_dict().items()}
        header = {"context": self.context, "keys": list(self.priors), "W": self.win_len,
                  "kinds": {k: getattr(h, "kind", "gmm") for k, h in self.priors.items()}, **(meta or {})}
        np.savez(path, header=json.dumps(header), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "ConditionalMotionPrior":
        z = np.load(path)
        header = json.loads(str(z["header"]))
        kinds = header.get("kinds", {})
        priors = {}
        for key in header["keys"]:
            if kinds.get(key, "gmm") in HINGE_CLASSES:
                priors[key] = HINGE_CLASSES[kinds[key]](z[f"{key}.thr"], z[f"{key}.scale"])
                continue
            m = MotionPrior.__new__(MotionPrior)
            torch.nn.Module.__init__(m)
            for name in ("log_w", "means", "prec_chol", "log_det", "feat_mean", "feat_std"):
                m.register_buffer(name, torch.as_tensor(z[f"{key}.{name}"]))
            priors[key] = m
        out = cls(header["context"], priors)
        if header.get("W", W) != out.win_len:
            raise ValueError(f"prior was fitted with W={header['W']}, its heads use W={out.win_len}")
        out.meta = header
        return out


def fit_conditional(data: dict[str, np.ndarray], train_mask: np.ndarray, context: str,
                    min_windows: int = 500, head: str = "gmm", **fit_kwargs) -> tuple[ConditionalMotionPrior, dict]:
    """Fit every head of one context mode on the windows in ``train_mask``.

    ``head="gmm"``: K is chosen per head on the held-out windows of the same context (``~train_mask``).
    ``head="hinge"`` / ``"hinge_spec"``: thresholds from the training windows (``coverage=``, default 0.9;
    see ``fit_hinge``); ``data`` must hold windows of that head's length (``demo_windows(win_len=)``).
    """
    if head not in HEADS:
        raise ValueError(f"head must be one of {HEADS}, got {head!r}")
    fit = fit_motion_prior if head == "gmm" else fit_hinge
    if head != "gmm":
        fit_kwargs.pop("ks", None)
        fit_kwargs["kind"] = head
    win, stage, color = data["win"], data["stage"], data["color"]
    groups = {"all": np.ones(len(win), bool)}
    if context in ("stage", "stage_instr"):
        for s in np.unique(stage):
            groups[f"s{s}"] = stage == s
    if context == "stage_instr":
        for s in np.unique(stage):
            for c in np.unique(color[color >= 0]):
                groups[f"s{s}_{COLOR_WORDS[c]}"] = (stage == s) & (color == c)
    priors, info = {}, {}
    for key, m in groups.items():
        if (m & train_mask).sum() < min_windows:
            info[key] = {"skipped": f"{int((m & train_mask).sum())} windows < {min_windows}"}
            continue
        priors[key], info[key] = fit(win[m & train_mask], win[m & ~train_mask], **fit_kwargs)
    return ConditionalMotionPrior(context, priors), info
