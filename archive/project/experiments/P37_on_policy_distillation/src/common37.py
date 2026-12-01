"""Independent run paths and a finite masked-Teacher GKD objective."""
from pathlib import Path
import hashlib
import math

import torch
import torch.nn.functional as F

from common36 import ROOT, P17,P26,P27,STOI,VOCAB,WINDOW,BOS,EOS
from common36 import read, rows,dump,digest,csv_out,native,group_cohort,requests,padded,prop_syms

HERE=Path(__file__).resolve().parents[1]
P36=HERE.parent/"P36_constrained_decoding_distillation"
DATA=HERE/"data"
RUN=HERE/"runs"
PLAN=read(HERE/"config/design.json")
TC=PLAN["kd_T"]


def seed37(*parts):
    return int.from_bytes(hashlib.sha256(repr((PLAN["rng"],*parts)).encode()).digest()[:4],"big") % 2147483000


def arch_state(model):
    h=hashlib.sha256()
    for key,value in model.state_dict().items():
        raw=value.detach().cpu().contiguous().numpy()
        h.update(key.encode())
        h.update(repr((raw.shape,raw.dtype)).encode())
        h.update(memoryview(raw).cast("B"))
    return h.hexdigest()


def teacher_logp(z,legal,temperature=TC):
    if not math.isfinite(temperature) or temperature<=0 or z.shape!=legal.shape or legal.dtype!=torch.bool:
        raise ValueError("Invalid temperature or support tensor")
    if not z.isfinite().all() or not legal.any(dim=-1).all():
        raise ValueError("Non-finite teacher logits or empty legal set")
    return (z.float()/temperature).masked_fill(~legal,-torch.inf).log_softmax(-1)


def gkd(z, q, beta=.5, temperature=TC):
    """Beta weights the teacher in the TRL mixture. The pure endpoints are explicit."""
    if not 0<=beta<=1 or z.shape!=q.shape:
        raise ValueError("Invalid beta or tensor shape")
    lp=(z.float()/temperature).log_softmax(-1)
    q=q.detach().float()
    if bool(torch.isposinf(q).any() or torch.isnan(q).any()) or not q.isfinite().any(-1).all():
        raise ValueError("Nonfinite teacher probabilities or empty target")
    if beta==0:
        return (q.exp()*(q.masked_fill(~q.isfinite(),0)-lp)).sum(-1)
    if beta==1:
        if (~q.isfinite()).any():
            raise ValueError("Reverse KL is infinite with masked teacher and full student support")
        return (lp.exp()*(lp-q)).sum(-1)
    mix=torch.logaddexp(lp + math.log1p(-beta),q + math.log(beta))
    a=(lp.exp()*(lp-mix)).sum(-1)
    b=(q.exp()*(q.masked_fill(~q.isfinite(),0)-mix)).sum(-1)
    return (1-beta)*a+beta*b


def decision_batch(recs,device):
    x,y,valid,p,s=padded(recs,device)
    # The first forbidden action is only a target, even in a padded short row.
    x=x.masked_fill(~valid,EOS)
    return x,y,valid,p,s
