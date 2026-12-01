"""Common conditional metrics. All test access is gated by heldout_lock.json."""
import numpy as np
from common100 import *


def archive(seed,arm,split):
    p=D/f"{seed}_{arm}_{split}.npz"
    rec=read(p.with_suffix(".json"))
    assert (rec["seed"],rec["arm"],rec["split"])==(seed,arm,split)
    assert sha(p)==rec["output_sha256"],p
    with np.load(p,allow_pickle=False) as f:
        return dict(f)


def aligned(a,b):
    for k in ("gold","group_ids","group_index","t","role","legal","anchor","nonendpoint"):
        assert np.array_equal(a[k],b[k]),k


def cond_log(a,kind):
    z=a["raw_legal_logits" if kind=="vocab" else "fused_legal_logits"].astype("float64")
    v=np.where(a["legal"],z,-np.inf)
    return v-np.logaddexp.reduce(v,axis=1,keepdims=True)


def score(a,logp,sel=None):
    if sel is None:
        sel=np.ones(len(a["gold"]),dtype=bool)
    idx=np.flatnonzero(sel)
    if not len(idx):
        return dict(n=0)
    g=a["gold"][idx]
    l=logp[idx]
    p=np.exp(l)
    li=np.arange(len(g))
    val=l[li,g]
    assert np.isfinite(val).all() and np.allclose(p.sum(1),1,atol=2e-6)
    rank=1+(l>val[:,None]).sum(1)
    top=l.argmax(1)
    correct=top==g
    prob=p.max(1)
    bins=np.minimum((10*prob).astype(int),9)
    ece=sum(abs(float(correct[bins==i].mean())-float(prob[bins==i].mean()))*int((bins==i).sum())
            for i in set(bins.tolist()))/len(g)
    entropy=-(p*np.where(np.isfinite(l),l,0)).sum(1).mean()
    ans=dict(n=len(idx),nll=float(-val.mean()),top1=float(correct.mean()),top3=float((rank<=3).mean()),
             top5=float((rank<=5).mean()),mrr=float((1/rank).mean()),brier=float(((p**2).sum(1)+1.-2*p[li,g]).mean()),
             entropy=float(entropy),ece10=ece,mean_confidence=float(prob.mean()))
    if "node_elem" in a:
        elem=a["node_elem"][a["group_index"][idx]]
        wrong_same=(elem[li,top]==elem[li,g])&~correct
        ans["wrong_same_element"]=float(wrong_same.mean())
    ans["mean_M_t"]=float(np.exp(a["end_lse"][idx].astype(float)-a["full_lse"][idx]).mean())
    return ans


def p_log(a):
    x=a["pointer_scores"].astype("float64")
    q=np.where(a["legal"],x,-np.inf)
    return q-np.logaddexp.reduce(q,axis=1,keepdims=True)


def blend(a_logits,p_logits,alpha):
    return np.logaddexp(a_logits+np.log1p(-alpha),p_logits+np.log(alpha))


def native_gate_readout(a,ptr_log):
    # Reuse the frozen full-vocabulary gate. Condition only after mixing, including
    # the vocabulary mass not assigned to the legal numeric endpoints.
    assert np.array_equal(a["legal"],a["visible"])
    signal=a["gate"].astype(float)[:,None]
    log_keep=-np.logaddexp(0,signal)
    log_ptr=-np.logaddexp(0,-signal)
    p=np.where(a["legal"],a["raw_legal_logits"].astype(float)-a["full_lse"].astype(float)[:,None],-np.inf)
    mix=np.logaddexp(log_keep+p,log_ptr+ptr_log)
    return mix-np.logaddexp.reduce(mix,axis=1,keepdims=True)
