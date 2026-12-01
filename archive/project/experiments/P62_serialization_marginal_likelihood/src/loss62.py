"""Complete-string marginal; normalize across the batch only after mixing."""
import math

import torch
from torch.nn import functional as F


def complete(logits, labels):
    nll=F.cross_entropy(logits.float().transpose(1,2),labels,ignore_index=-100,reduction='none')
    return nll.sum(dim=-1), nll


def marginal(ell, distinct, tau):
    if ell.ndim!=2 or ell.shape[1]!=2 or distinct.shape!=(len(ell),):
        raise ValueError("Expected two slots per crystal, with explicit uniqueness")
    average=ell.mean(dim=1)
    if tau is None:
        return average,torch.full_like(ell,.5)
    if not math.isfinite(tau) or tau<=0:
        raise ValueError("Temperature must be finite and positive")
    anchor=ell.min(dim=1).values.detach()
    scores=(anchor[:,None]-ell)/tau
    result=anchor-tau*(torch.logsumexp(scores,dim=-1)-math.log(2))
    # A singleton is one objective. Two computational visits with independent
    # dropout approximate the same singleton MLE and preserve exposure.
    weight=torch.softmax(scores,dim=-1)
    return torch.where(distinct,result,average),torch.where(distinct[:,None],weight,.5)


def batch_objective(ell, lengths, distinct, tau):
    return marginal(ell,distinct,tau)[0].sum()/lengths.float().mean(dim=1).sum()
