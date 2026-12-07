"""Motion priors over ``motion_features`` (module C of the motion-prior plan).

A prior turns a feature vector into a non-negative-ish *penalty*: low where the demonstrations
live, high where they do not. Three interchangeable heads share one interface:

    gaussian  0.5 * Mahalanobis^2 / F      stable, unimodal
    hinge     mean_f relu((x_f - q_f)/s_f)^2   one-sided: only "rougher than the demos" is penalised.
                                           Assumes larger feature = rougher (true for the log
                                           rms / band-energy features of ``motion_features``).
    gmm       -log p(x) / F                 the abstract's original proposal (full-covariance EM)

``ContextualPrior`` fits one head per context (stage, or stage x instruction) and falls back to a
coarser head when a context has too few demo chunks. The context mode is the ablation switch:

    none          one head for everything            (context-free prior)
    stage         one head per stage                 (no-language ablation)
    stage_instr   one head per (stage, instruction)  (full prior)
"""

from __future__ import annotations

import math

import torch
from torch import nn


class _Head(nn.Module):
    def fit(self, x: torch.Tensor) -> None:
        raise NotImplementedError

    def penalty(self, x: torch.Tensor) -> torch.Tensor:
        """``(B, F)`` -> ``(B,)``."""
        raise NotImplementedError


class GaussianHead(_Head):
    def __init__(self, shrinkage: float = 0.1):
        super().__init__()
        self.shrinkage = shrinkage
        self.register_buffer("mean", torch.zeros(0))
        self.register_buffer("chol", torch.zeros(0))

    def fit(self, x: torch.Tensor) -> None:
        x = x.double()
        mean = x.mean(0)
        xc = x - mean
        cov = xc.T @ xc / max(len(x) - 1, 1)
        f = cov.shape[0]
        cov = (1 - self.shrinkage) * cov + self.shrinkage * cov.trace() / f * torch.eye(f, dtype=cov.dtype)
        cov = cov + 1e-6 * torch.eye(f, dtype=cov.dtype)
        self.mean = mean.float()
        self.chol = torch.linalg.cholesky(cov).float()

    def penalty(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.linalg.solve_triangular(self.chol, (x - self.mean).T, upper=False)
        return 0.5 * z.pow(2).sum(0) / x.shape[1]


class QuantileHingeHead(_Head):
    def __init__(self, q: float = 0.9):
        super().__init__()
        self.q = q
        self.register_buffer("thr", torch.zeros(0))
        self.register_buffer("scale", torch.zeros(0))

    def fit(self, x: torch.Tensor) -> None:
        self.thr = torch.quantile(x.float(), self.q, dim=0)
        self.scale = x.float().std(0) + 1e-6

    def penalty(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu((x - self.thr) / self.scale).pow(2).mean(1)


class GMMHead(_Head):
    """Full-covariance Gaussian mixture fitted by EM (k-means++ init). Penalty is NLL per feature."""

    def __init__(self, k: int = 3, iters: int = 100, reg: float = 1e-3, seed: int = 0):
        super().__init__()
        self.k, self.iters, self.reg, self.seed = k, iters, reg, seed
        self.register_buffer("logw", torch.zeros(0))
        self.register_buffer("mean", torch.zeros(0))
        self.register_buffer("chol", torch.zeros(0))

    @staticmethod
    def _log_components(x, logw, mean, chol) -> torch.Tensor:
        """(N, K) of log w_k + log N(x | mean_k, cov_k)."""
        f = x.shape[1]
        cols = []
        for j in range(len(logw)):
            z = torch.linalg.solve_triangular(chol[j], (x - mean[j]).T, upper=False)
            logdet = chol[j].diagonal().log().sum()
            cols.append(logw[j] - 0.5 * z.pow(2).sum(0) - logdet - 0.5 * f * math.log(2 * math.pi))
        return torch.stack(cols, dim=1)

    def fit(self, x: torch.Tensor) -> None:
        x = x.double()
        n, f = x.shape
        k = max(1, min(self.k, n // (2 * (f + 1))))
        g = torch.Generator().manual_seed(self.seed)
        idx = [int(torch.randint(n, (1,), generator=g))]
        for _ in range(1, k):
            d = torch.cdist(x, x[idx]).min(1).values.pow(2) + 1e-12
            idx.append(int(torch.multinomial(d / d.sum(), 1, generator=g)))
        mean = x[idx].clone()
        var0 = x.var(0) + 1e-9
        floor = self.reg * torch.diag(var0)
        cov = torch.stack([torch.diag(var0) for _ in range(k)])
        logw = torch.full((k,), -math.log(k), dtype=x.dtype)

        prev = -float("inf")
        for _ in range(self.iters):
            chol = torch.linalg.cholesky(cov)
            logp = self._log_components(x, logw, mean, chol)
            ll = torch.logsumexp(logp, dim=1)
            resp = torch.exp(logp - ll[:, None])
            nk = resp.sum(0) + 1e-8
            logw = (nk / n).log()
            mean = (resp.T @ x) / nk[:, None]
            for j in range(k):
                xc = x - mean[j]
                cov[j] = (resp[:, j, None] * xc).T @ xc / nk[j] + floor
            cur = ll.mean().item()
            if abs(cur - prev) < 1e-7:
                break
            prev = cur
        self.logw, self.mean = logw.float(), mean.float()
        self.chol = torch.linalg.cholesky(cov).float()

    def penalty(self, x: torch.Tensor) -> torch.Tensor:
        logp = self._log_components(x, self.logw, self.mean, self.chol)
        return -torch.logsumexp(logp, dim=1) / x.shape[1]


HEADS: dict[str, type[_Head]] = {"gaussian": GaussianHead, "hinge": QuantileHingeHead, "gmm": GMMHead}
CONTEXTS = ("none", "stage", "stage_instr")


class ContextualPrior(nn.Module):
    def __init__(self, head: str = "gaussian", context: str = "stage_instr", min_samples: int = 30, **head_kwargs):
        super().__init__()
        if head not in HEADS:
            raise ValueError(f"head must be one of {sorted(HEADS)}, got {head!r}")
        if context not in CONTEXTS:
            raise ValueError(f"context must be one of {CONTEXTS}, got {context!r}")
        self.head_name, self.context, self.min_samples, self.head_kwargs = head, context, min_samples, head_kwargs
        self.heads = nn.ModuleDict()

    def _new_head(self, x: torch.Tensor) -> _Head:
        h = HEADS[self.head_name](**self.head_kwargs)
        h.fit(x)
        return h

    @staticmethod
    def _key(stage: int | None = None, instr: int | None = None) -> str:
        if stage is None:
            return "all"
        return f"s{stage}" if instr is None else f"s{stage}_i{instr}"

    def fit(self, x: torch.Tensor, stage: torch.Tensor, instr: torch.Tensor) -> "ContextualPrior":
        """``x`` (N, F) features; ``stage`` and ``instr`` (N,) integer labels."""
        self.heads = nn.ModuleDict({"all": self._new_head(x)})
        if self.context == "none":
            return self
        for s in stage.unique().tolist():
            ms = stage == s
            if ms.sum() >= self.min_samples:
                self.heads[self._key(s)] = self._new_head(x[ms])
            if self.context == "stage_instr":
                for i in instr[ms].unique().tolist():
                    msi = ms & (instr == i)
                    if msi.sum() >= self.min_samples:
                        self.heads[self._key(s, i)] = self._new_head(x[msi])
        return self

    def resolve(self, stage: int, instr: int | None) -> str:
        """Most specific fitted head for this context."""
        candidates = []
        if self.context == "stage_instr" and instr is not None:
            candidates.append(self._key(stage, instr))
        if self.context in ("stage", "stage_instr"):
            candidates.append(self._key(stage))
        candidates.append("all")
        return next(k for k in candidates if k in self.heads)

    def penalty(self, x: torch.Tensor, stage: torch.Tensor, instr: torch.Tensor | None = None) -> torch.Tensor:
        if len(self.heads) == 0:
            raise RuntimeError("prior is not fitted")
        stages = stage.tolist()
        instrs = instr.tolist() if instr is not None else [None] * len(stages)
        keys = [self.resolve(s, i) for s, i in zip(stages, instrs)]
        out = x.new_zeros(len(keys))
        for key in set(keys):
            m = torch.tensor([k == key for k in keys], device=x.device)
            out = out.masked_scatter(m, self.heads[key].penalty(x[m]))
        return out

    def save(self, path) -> None:
        torch.save(self, path)

    @staticmethod
    def load(path) -> "ContextualPrior":
        return torch.load(path, weights_only=False)
