"""Evaluate the archived H1 reference and historical K=2 on the frozen prefix states."""
import time

import numpy as np
import torch
from torch.nn import functional as F

from arch46 import Replica
from data45 import batch, aux_targets
from prefix47 import replay
from resources47 import device, guard, sync
from study47 import DATA, PLAN, WIDTH, WINDOW, atomic_npz, dump, get, key, weight_path
from weights47 import from_r, read, seal
from model27 import read_weight


def pressure(logits,allowed):
    probabilities=torch.softmax(logits.float(),dim=-1)
    r=probabilities.masked_fill(allowed,0).sum(-1)
    if not torch.isfinite(r).all() or r.max()>1.000001 or r.min()<0.:
        raise FloatingPointError("Nonfinite or invalid reference probability pressure")
    return r.clamp(0,1)


def observations(ref,k2,split,d):
    a=read(split)
    rows=get(split)
    n=len(rows)
    assert a["group"].tolist()==[r["group"] for r in rows]
    fields={k:np.zeros((n,WINDOW),dtype=np.float32) for k in ("r","ref_nll","ref_ok","k2_next_nll","k2_next_ok","k2_future_nll","k2_future_ok")}
    refsecs=k2secs=0.
    ids=sorted(range(n),key=lambda i:(a["length"][i],i))
    for off in range(0,n,PLAN["batch"]):
        ixs=ids[off:off+PLAN["batch"]]
        xx,yy,_,pp,ss,sw=batch([rows[i] for i in ixs])
        x,y,p,s,swap=(q.to(d) for q in (xx,yy,pp,ss,sw))
        T=x.shape[1]
        allowed=torch.from_numpy(np.unpackbits(a["legal"][ixs,:T],axis=-1,count=WIDTH,bitorder="little")).to(d,dtype=torch.bool)
        st=sync(d)
        z=ref(x,p,s)
        invalid=pressure(z,allowed)
        refsecs+=sync(d)-st
        fields["r"][ixs,:T]=invalid.cpu().numpy()
        fields["ref_nll"][ixs,:T]=F.cross_entropy(z.transpose(1,2),y,ignore_index=-100,reduction="none").cpu().numpy()
        fields["ref_ok"][ixs,:T]=z.argmax(-1).eq(y).cpu().numpy()
        st=sync(d)
        q,f,_=k2(x,p,s,aux=True)
        k2secs+=sync(d)-st
        y2=aux_targets(y,swap)[0]
        for k,logits,target in (("k2_next",q,y),("k2_future",f[0],y2)):
            fields[k+"_nll"][ixs,:T]=F.cross_entropy(logits.transpose(1,2),target,ignore_index=-100,reduction="none").cpu().numpy()
            fields[k+"_ok"][ixs,:T]=logits.argmax(-1).eq(target).cpu().numpy()
        if off%(PLAN["batch"]*8)==0:
            if d.type=="cuda":
                guard()
            print(split,off,n,flush=True)
    atomic_npz(DATA/f"{split}_observations.npz",**fields)
    return refsecs,k2secs


@torch.inference_mode()
def causal(ref,d):
    vals=sorted(get("A_val"),key=lambda r:(key("causal",r["group"])))[:12]
    with np.load(DATA/"training_ecdf.npz",allow_pickle=False) as f:
        ranks=f["ranks"]
        denom=float(f["normalizer"])
    errors=[]
    max_delta=0.
    for r in vals:
        x,_,_,p,s,_=batch([r])
        x,p,s=(v.to(d) for v in (x,p,s))
        right=x.clone()
        cut=x.shape[1]//2
        right[:,cut:]=(right[:,cut:]+31)%WIDTH
        a,legal=replay(x[0,:cut].tolist())
        b,legal2=replay(right[0,:cut].tolist())
        assert a==b and legal==legal2
        m=torch.zeros((1,cut,WIDTH),device=d,dtype=torch.bool)
        for t,ids in enumerate(legal):
            m[0,t,list(ids)]=True
        z=ref(x,p,s)[:,:cut]
        z2=ref(right,p,s)[:,:cut]
        ra=pressure(z,m).cpu().numpy().ravel()
        rb=pressure(z2,m).cpu().numpy().ravel()
        pa,_,=from_r(ranks,ra,np.array(a)[:,11]==1)
        pb,_,=from_r(ranks,rb,np.array(b)[:,11]==1)
        pa=pa/denom
        pb=pb/denom
        e=[float((z-z2).abs().max()),float(abs(ra-rb).max()),float(abs(pa-pb).max())]
        assert e[0]<=1e-6 and e[1]<=1e-7 and e[2]<=1e-6,(r["group"],e)
        max_delta=max(max_delta,e[-1])
        errors.append(dict(group=r["group"],shared_prefix=cut,logit_max=e[0],r_max=e[1],effective_weight_max=e[2]))
    return errors


@torch.inference_mode()
def main():
    d=device()
    begin=time.monotonic()
    ref=Replica("M0",42).eval().to(d)
    k2=Replica("M3",42).eval()
    path,_,_=weight_path("A2")
    k2.load_state_dict(read_weight(path),strict=True)
    k2.to(d)
    split={sp:observations(ref,k2,sp,d) for sp in ("A_train","A_val")}
    mark=time.monotonic()
    seal()
    build=time.monotonic()-mark
    sign=causal(ref,d)
    primary=split["A_train"][0]+build
    rec=dict(status="PASS",device=str(d),teacher_dtype="float32",split_forward_secs=split,
            weight_build_s=build,recurring_train_aux_setup_s=primary,total_wall_s=time.monotonic()-begin,
            peak_allocated_bytes=torch.cuda.max_memory_allocated() if d.type=="cuda" else 0,
            suffix_cases=sign)
    dump(DATA/"reference_receipt.json",rec)
    print("P47 causal and pressure PASS",rec["total_wall_s"],flush=True)


if __name__=="__main__":
    main()
