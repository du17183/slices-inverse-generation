import numpy as np
from scipy.special import softmax,rel_entr
from scipy.stats import rankdata
from semantic_prefix_aligner import identity_support

def measure(z,w,a,b,token_i,token_j,mapping=None):
    z=np.asarray(z,dtype=np.float64)
    w=np.asarray(w,dtype=np.float64)
    if z.shape!=w.shape or z.ndim!=1 or not np.isfinite(z).all() or not np.isfinite(w).all():
        raise ValueError("Both full vocabulary vectors must be finite and shape-equal")
    x,y=softmax(z),softmax(w)
    allowed_i,allowed_j=np.array(a,dtype=int),np.array(b,dtype=int)
    out=dict(left_legal_mass=float(x[allowed_i].sum()),right_legal_mass=float(y[allowed_j].sum()),
             support_symdiff=len(set(a)^set(b)),same_sampled_token=token_i==token_j,
             raw_lexical_js=float(.5*(rel_entr(x,(x+y)/2).sum()+rel_entr(y,(x+y)/2).sum())),
             aligned_js=None,aligned_tv=None,aligned_kl_i_to_j=None,rank_spearman=None,
             matched_event_nll_delta=None,top1_same=None,support_status="UNEQUAL_OR_UNCERTIFIED",both_sampled_correct=None)
    if not a or not b:return out
    try:t=identity_support(a,b,mapping)
    except ValueError:return out
    p=softmax(z[allowed_i])
    q=softmax(w[np.array(t,dtype=int)])
    mid=(p+q)/2
    rp,rq=rankdata(p),rankdata(q)
    out.update(aligned_js=max(0.,float(.5*(rel_entr(p,mid).sum()+rel_entr(q,mid).sum()))),
               aligned_tv=float(.5*np.abs(p-q).sum()),aligned_kl_i_to_j=max(0.,float(rel_entr(p,q).sum())),
               rank_spearman=float(np.corrcoef(rp,rq)[0,1]) if len(p)>1 and rp.std()>0 and rq.std()>0 else None,
               top1_same=bool(p.argmax()==q.argmax()),support_status="ALIGNED")
    if token_i in a and token_j in t:
        out["both_sampled_correct"]=bool(a[int(p.argmax())]==token_i and t[int(q.argmax())]==token_j)
    if token_i in a and token_j==t[a.index(token_i)]:
        k=a.index(token_i)
        out["matched_event_nll_delta"]=float(np.log(p[k])-np.log(q[k]))
    return out

def group_dispersion(logits,legal):
    if len(logits)<2 or not legal:raise ValueError("Need two group members with nonempty aligned support")
    q=softmax(np.asarray(logits,dtype=np.float64)[:,list(legal)],axis=-1)
    qbar=q.mean(0)
    return max(0.,float(rel_entr(q,qbar).sum(axis=-1).mean()))

