"""CPU reference for diagnostic objectives. Caller certifies event identity beforehand."""
import numpy as np
from scipy.special import log_softmax, rel_entr

def distributions(logits):
    z=np.asarray(logits,dtype=np.float64)
    if z.ndim!=2 or not z.size or not np.isfinite(z).all():
        raise ValueError("Expected finite, aligned [member, event] logits")
    return np.exp(log_softmax(z,axis=1))

def group_mean_kl(probs):
    p=np.asarray(probs)
    if p.ndim!=2 or len(p)<2 or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1):
        raise ValueError("Need at least two aligned categorical distributions")
    return max(0.,float(np.mean(rel_entr(p,p.mean(0)).sum(1))))

def bernoulli_kl(a,b):
    return float(rel_entr([a,1-a],[b,1-b]).sum())

def kl_parts(p,q,legal):
    p,q=np.asarray(p),np.asarray(q)
    legal=np.asarray(legal)
    if p.ndim!=1 or p.shape!=q.shape or legal.dtype!=np.bool_ or legal.shape!=p.shape or not legal.any() or legal.all():
        raise ValueError("A nontrivial shared legal support is required")
    if (p<=0).any() or (q<=0).any() or not np.allclose([p.sum(),q.sum()],1):
        raise ValueError("Use strictly positive normalized categorical inputs")
    a,b=p[legal].sum(),q[legal].sum()
    def weighted(mask):
        x,y=p[mask],q[mask]
        return float(x.sum()*rel_entr(x/x.sum(),y/y.sum()).sum())
    return dict(legal_mass=bernoulli_kl(a,b),legal_conditional=weighted(legal),other_conditional=weighted(~legal))

def anchor_trust_region(reference,current,groups,budgets):
    p,q=distributions(reference),distributions(current)
    if p.shape!=q.shape or len(groups)!=len(p) or set(groups)!=set(budgets):
        raise ValueError("Every fixed prefix must have a declared group budget")
    if any(not np.isfinite(x) or x<0 for x in budgets.values()):
        raise ValueError("Budget must be finite and nonnegative")
    kl=rel_entr(p,q).sum(1)
    return {k: {"mean_kl":m,"violation":max(0.,m-budgets[k])} for k in budgets
            for m in [float(kl[np.array([g==k for g in groups])].mean())]}
