"""Deterministic distribution replay of P30. Does not draw or propose a token."""
import sys

import numpy as np
from scipy.special import logsumexp
import torch

from common55 import ARMS,DATA,SEEDS,RULES,ROLES,dump,iterrows
from io27 import VOCAB,EOS
from masks55 import SCHEMA
from infer import filtered

V=len(VOCAB)
IDX={a:i for i,a in enumerate(SCHEMA)}
CHUNK=8192

def summary_logits(z,m,y,aux=False,detail=False):
    """Unscaled NLL/r and optional native temperature/mask/filter statistics."""
    p=np.exp(z.astype(np.float64)-logsumexp(z.astype(np.float64),axis=1,keepdims=True))
    z_lse=logsumexp(z.astype(np.float64),axis=1)
    y0=np.maximum(y,0)
    v=z_lse-z[np.arange(len(y)),y0]
    v[y<0]=np.nan
    top=np.argmax(z,axis=1)
    out=dict(nll=v,hits=(top==y),entropy=-(p*np.log(np.maximum(p,1e-300))).sum(1))
    if aux:
        return out
    out.update(r=(p*(~m)).sum(1).clip(0,1),eos_prob=p[:,EOS],top=top,
               top1_blocked=(~m[np.arange(len(y)),top]))
    if detail:
        a=torch.from_numpy(np.array(z,copy=True))/.9
        b=torch.from_numpy(m)
        full=filtered(a,50,.9)
        top_k_only=torch.isfinite(filtered(a,50,0)).numpy()
        p0=torch.softmax(full,dim=-1).numpy()
        unc=torch.isfinite(full).numpy()
        okay=m.any(1)
        # Empty native state has no feasible probability; fallback is logged separately.
        masked=torch.where(b,a,float("-inf"))
        masked[~torch.from_numpy(okay)]=a[~torch.from_numpy(okay)]
        raw2=filtered(masked,50,.9)
        p2=torch.softmax(raw2,dim=-1).numpy()
        con=torch.isfinite(raw2).numpy()
        assert np.all(con[okay]<=m[okay])
        m_n=np.arange(len(m))
        out.update(k_blocked=(top_k_only&~m).sum(1),
                   p_blocked=(unc&~m).sum(1),nucleus_raw=unc.sum(1),nucleus_c2=con.sum(1),
                   candidate_xor=(unc^con).sum(1),candidate_change=(unc^con).sum(1)/(unc|con).sum(1),
                   sample_tv=np.abs(p0-p2).sum(1)*.5,
                   tv_no_filter=out["r"],sample_raw_allowed=(unc&m).sum(1),
                   score_c0=p0[m_n,y0],score_c2=p2[m_n,y0],
                   sampled_c0_in_support=unc[m_n,y0],sampled_c2_in_support=con[m_n,y0],
                   eos_sampler_c0=p0[:,EOS],eos_sampler_c2=p2[:,EOS],
                   removed_sampler_mass=(p0*(~m)).sum(1))
        for a in ("candidate_change","sample_tv","score_c2","eos_sampler_c2","removed_sampler_mass"):
            out[a][~okay]=np.nan
        return out,p
    return out

def get_npy(prefix,h):
    return np.load(DATA/f"{prefix}_{h}_logits.npy",mmap_mode="r",allow_pickle=False)

def combine(dicts):
    return {k:np.concatenate([d[k] for d in dicts]) for k in dicts[0]}

def scope(seed,name):
    is_roll=name=="rollout"
    basis=f"rollout_{seed}" if is_roll else name
    with np.load(DATA/f"{basis}_masks.npz",allow_pickle=False) as archive:
        positions=archive["positions"];legal=archive["legal"];reasons=archive["reasons"]
    reports={}
    for arm in ARMS if is_roll else (*ARMS,"M0"):
        prefix=f"{seed}_{arm}_{name}" if arm!="M0" else f"M0_{name}"
        z=get_npy(prefix,"H1")
        f=get_npy(prefix,"H2") if arm=="M3" else None
        assert len(z)==len(positions)
        fields=[]; aux=[]
        for low in range(0,len(z),CHUNK):
            high=min(low+CHUNK,len(z));s=slice(low,high)
            allow=np.unpackbits(legal[s],count=V,axis=-1,bitorder="little").astype(bool)
            y=positions[s,IDX["target"]]
            t=positions[s,IDX["future"]]
            info=summary_logits(z[s],allow,y,detail=arm!="M0" and name!="A_train")
            if isinstance(info,tuple):
                info,p=info
                why=np.unpackbits(reasons[s],count=V,axis=-1,bitorder="little")
                info["by_rule_mass"]=np.einsum("ij,irj->ir",p,why,optimize=True).astype(np.float32)
                # Source classes overlap. The exclusive contribution is a
                # diagnostic of attribution, and unassigned mass is retained.
                info["exclusive_by_rule_mass"]=np.einsum(
                    "ij,irj->ir",p,why*(why.sum(1)==1)[:,None,:],optimize=True).astype(np.float32)
                info["by_rule_applies"]=why.any(2)
            fields.append(info)
            if f is not None:
                aux.append(summary_logits(f[s],allow,t,aux=True))
        result=combine(fields)
        if aux: result.update({f"H2_{k}":a for k,a in combine(aux).items()})
        reports.update({f"{arm}_{k}":a for k,a in result.items()})
    if not is_roll:
        mle=reports["M1_nll"]
        # At t+1, ordinary MLE H1 has observed true intermediate Token.
        if name=="A_val":
            reports["M1_TF_next2"]=np.where(positions[:,IDX["future"]]>=0,np.roll(mle,-1),np.nan)
    stage=DATA/f"metrics_{seed}_{name}.partial.npz"
    np.savez_compressed(stage,**reports)
    stage.replace(DATA/f"metrics_{seed}_{name}.npz")
    print(seed,name,len(z),flush=True)

def main():
    torch.set_num_threads(3)
    seed=int(sys.argv[1]);assert seed in SEEDS
    for split in sys.argv[2:] or ("A_train","A_val","rollout"):
        scope(seed,split)

if __name__=="__main__":
    main()
