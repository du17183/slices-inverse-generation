"""P3 cross entropy over content plus first EOS, excluding subsequent fill."""
import torch
from torch.nn import functional as F


def effective_target_mask(targets, eos_pad_id):
    """The upstream training targets are right-padded with the EOS/PAD token."""
    if targets.ndim != 2 or targets.shape[1] == 0:
        raise ValueError("expected a nonempty [batch, time] target")
    padding = targets.eq(eos_pad_id)
    if padding[:, 0].any() or (padding[:, :-1] & ~padding[:, 1:]).any():
        raise ValueError("empty content or content after EOS/PAD")
    # At an interior location use the previous token, keeping the first EOS.
    return torch.cat((torch.ones_like(padding[:, :1]), ~padding[:, :-1]), dim=1)


def masked_ar_loss(logits, targets, eos_pad_id):
    """Return the training scalar and detached diagnostics for the same batch."""
    if logits.ndim != 3 or logits.shape[:2] != targets.shape:
        raise ValueError("incompatible logits/target shape")
    mask = effective_target_mask(targets, eos_pad_id)
    losses = F.cross_entropy(logits.transpose(1, 2).float(), targets, reduction="none")
    effective = losses[mask]
    with torch.no_grad():
        accuracy_count = ((logits.argmax(dim=-1) == targets) & mask).sum()
        diagnostics = {
            "effective_tokens": mask.sum(),
            "ignored_padding": (~mask).sum(),
            "correct_effective_tokens": accuracy_count,
            "effective_ce_sum": effective.sum().detach(),
            "raw_pad_ce_sum": losses[~mask].sum(),
            "raw_all_ce_sum": losses.sum(),
        }
    return effective.mean(), diagnostics
