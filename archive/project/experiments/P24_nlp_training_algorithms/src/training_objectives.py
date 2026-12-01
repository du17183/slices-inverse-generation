"""Masked teacher forcing and Rho-1 token selection."""
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


def token_loss(logits, targets):
    return F.cross_entropy(logits.float().transpose(1, 2), targets, reduction="none")


def genuine_targets(targets, eos):
    hits = targets.eq(eos)
    if not torch.all(hits.any(dim=-1)):
        raise ValueError("each sequence requires a real EOS")
    if torch.any((hits.cumsum(dim=-1) > 0) & ~hits):
        raise ValueError("found content after EOS")
    return (hits.cumsum(dim=-1) - hits.long()).eq(0)


def suffix_mask(valid, tenths):
    if not isinstance(tenths, int) or not 0 <= tenths < 10:
        raise ValueError("prefix fraction must be one of 0.0, ..., 0.9")
    cutoff = (valid.sum(dim=-1) * tenths) // 10
    positions = torch.arange(valid.shape[-1], device=valid.device)
    return valid & (positions >= cutoff.unsqueeze(-1))


def objective(logits, targets, active):
    return token_loss(logits, targets)[active].mean()


@dataclass
class Schedule:
    ratio: int
    stride: int
    patience: int
    best: float = math.inf
    without_improvement: int = 0

    def observe(self, value):
        if not math.isfinite(value):
            raise ValueError("nonfinite validation")
        if value < self.best:
            self.best = value
            self.without_improvement = 0
            return "improved"
        self.without_improvement += 1
        if self.ratio:
            self.ratio = max(0, self.ratio - self.stride)
            return "advanced"
        return "stopped" if self.without_improvement >= self.patience else "plateau"


def selective(loss, eligible, mode, ratio=0.6, reference=None, generator=None):
    """Return the selected CE and direct supervision mask over an entire local batch."""
    positions = eligible.flatten().nonzero(as_tuple=True)[0]
    available = positions.numel()
    if not available or not 0 < ratio <= 1:
        raise ValueError("no eligible tokens or invalid ratio")
    values = loss.flatten()[positions]
    if not torch.isfinite(values).all():
        raise ValueError("invalid student loss")
    count = max(1, math.floor(available * ratio))
    if mode == "all":
        chosen = positions
    elif mode == "random":
        if generator is None:
            raise ValueError("random control needs a dedicated generator")
        chosen = positions[torch.randperm(available, generator=generator, device=loss.device)[:count]]
    elif mode in ("loss", "rho"):
        scores = values.detach()
        if mode == "rho":
            if reference is None or reference.shape != loss.shape or reference.requires_grad:
                raise ValueError("Rho-1 requires an aligned frozen reference score per token")
            ref = reference.flatten()[positions]
            if not torch.isfinite(ref).all():
                raise ValueError("invalid reference loss")
            scores = scores - ref
        chosen = positions[torch.argsort(scores, descending=True, stable=True)[:count]]
    else:
        raise ValueError(mode)
    mask = torch.zeros_like(eligible).flatten()
    mask[chosen] = True
    return loss.flatten()[chosen].mean(), mask.reshape_as(eligible)
