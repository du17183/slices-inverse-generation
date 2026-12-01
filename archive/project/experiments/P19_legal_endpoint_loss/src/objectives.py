"""Full-vocab CE and two explicitly separated endpoint objectives."""
import torch
from torch.nn import functional as F


def candidate_mask(bits,width):
    shifts=torch.arange(width,device=bits.device,dtype=torch.int64)
    return bits.to(torch.int64).unsqueeze(-1).bitwise_and(1<<shifts).ne(0)


def legal_ce(logits, gold, allowed):
    """Compute actual CE using full-vocab target IDs and a full-vocab mask."""
    if logits.shape!=allowed.shape or logits.shape[:-1]!=gold.shape:
        raise ValueError("Logits, legal mask and gold shapes disagree")
    if logits.numel()==0:
        return logits.sum()
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite logits")
    if (gold<0).any() or (gold>=logits.shape[-1]).any():
        raise ValueError("Gold token out of vocabulary")
    if not allowed.any(-1).all():
        raise ValueError("Empty legal set on supervised endpoint")
    if not allowed.gather(-1,gold[...,None]).all():
        raise ValueError("Gold token outside the legal set")
    q=logits.gather(-1,gold[...,None])
    return torch.logsumexp((logits-q).masked_fill(~allowed,float("-inf")),dim=-1)


def compact_legal_ce(logits,gold,bits,ids):
    """Same legal CE, evaluated on the ordered numeric-token subspace."""
    allowed=candidate_mask(bits,len(ids))
    present=gold[:,None].eq(ids[None,:])
    if not allowed.any(1).all() or not (present&allowed).any(1).all():
        raise ValueError("Invalid endpoint mask or gold identity")
    if len(gold)==0:
        return logits[...,0].sum(dim=-1)*0
    q=logits.gather(-1,gold[None,:,None].expand(len(logits),-1,-1))
    masked=(logits.index_select(-1,ids)-q).masked_fill(~allowed[None],float("-inf"))
    return torch.logsumexp(masked,dim=-1)


def joint_losses(logits,gold,roles,bits,ids,weights_v,weights_a):
    k,n,v=logits.shape
    target=gold[None].expand(k,-1)
    ce=F.cross_entropy(logits.reshape(-1,v),target.reshape(-1),reduction="none").reshape(k,n)
    ar=ce.mean(-1)
    ends=roles>0
    if not ends.any():
        return ar,ar,ar*0,ar*0
    weighted=ce[:,ends].mean(-1)
    legal=compact_legal_ce(logits[:,ends],gold[ends],bits[ends],ids).mean(-1)
    total=ar+weights_v*weighted+weights_a*legal
    return total,ar,weighted,legal
