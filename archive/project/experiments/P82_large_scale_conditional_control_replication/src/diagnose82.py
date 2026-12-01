"""Independent held-out conditional NLL and native C2 token sensitivity."""
import argparse
from collections import Counter
import os
import time

import numpy as np
import torch

from generate82 import model_for,evaluation_card
from constraints import Grammar
from mask30 import Masks,Prefix
from data45 import BOS,EOS,STOI,ROLES,batch,get,P27
from data81 import split_graph
from core82 import OUT,SWAP,TARGETS,dump,read,sha,verify,fields
from panels82 import manifest
import train82
import trainx

PROBS=("js","sym_kl","top1_flip","top3_turnover","true_abs","eos_abs")
PHASE_ROLES=("HEADER","NODE","U","V","PERIOD","EOS","EOS_opportunity")


def mask_for(rows):
    g=Grammar(STOI)
    masks=Masks(g)
    length=max(len(r["roles"]) for r in rows)
    legal=np.zeros((len(rows),length,len(STOI)),dtype=bool)
    categ=np.full((len(rows),length),-1,dtype=np.int8)
    mismatch=np.zeros((len(rows),length),dtype=bool)
    opportunity=np.zeros_like(mismatch)
    for j,r in enumerate(rows):
        p=Prefix(g)
        for t,token in enumerate(r["ids"][1:]):
            c=r["roles"][t]
            assert r["ids"][0]==BOS
            categ[j,t]=c
            allow=masks.allowed_ids(p,415-t)
            if allow:
                legal[j,t,list(allow)]=True
            mismatch[j,t]=token not in allow
            opportunity[j,t]=EOS in allow and len(allow)>1
            p.append(g.itos[token])
    return legal,categ,mismatch,opportunity


def distribution(a,b,idx,allowed=None):
    if allowed is not None:
        ok=allowed.any(-1,keepdim=True)
        use=allowed | ~ok
        a=a.masked_fill(~use,-torch.inf)
        b=b.masked_fill(~use,-torch.inf)
    x=a.log_softmax(-1)
    y=b.log_softmax(-1)
    w,z=x.exp(),y.exp()
    finite=torch.isfinite(x)&torch.isfinite(y)
    x=torch.where(finite,x,0.)
    y=torch.where(finite,y,0.)
    mean_log=((w+z)*.5).clamp_min(torch.finfo(w.dtype).tiny).log()
    js=.5*((w*(x-mean_log)).sum(-1)+(z*(y-mean_log)).sum(-1))
    kl=.5*((w*(x-y)).sum(-1)+(z*(y-x)).sum(-1))
    top_a=a.topk(3,dim=-1).indices
    top_b=b.topk(3,dim=-1).indices
    turnover=1-(top_a[...,None]==top_b[...,None,:]).any(-1).sum(-1)/3
    if allowed is not None:
        cap=allowed.sum(-1).clamp(min=1,max=3)
        ka=allowed.gather(-1,top_a)
        kb=allowed.gather(-1,top_b)
        overlap=((top_a[...,None]==top_b[...,None,:]) & ka[...,None] & kb[...,None,:]).any(-1).sum(-1)
        turnover=1-overlap/cap
    gather=lambda v:v.gather(-1,idx[...,None]).squeeze(-1)
    return torch.stack([js.clamp_min(0),kl.clamp_min(0),(a.argmax(-1)!=b.argmax(-1)).float(),
        turnover,(gather(w)-gather(z)).abs(),(w[...,EOS]-z[...,EOS]).abs()],-1).cpu().numpy()


@torch.inference_mode()
def evaluate(model,rows):
    output=[]
    calls=0
    start=time.monotonic()
    for i in range(0,len(rows),16):
        trainx.budget()
        group=rows[i:i+16]
        x,y,_,p,s,_=batch(group)
        x,y,p,s=[q.cuda() for q in (x,y,p,s)]
        target=y.clamp_min(0)
        p_bad=torch.tensor([r["wrong"] for r in group],device=x.device,dtype=p.dtype)[:,None]
        want=model(x,prop=p,sym=s)[0].float()
        bad=model(x,prop=p_bad,sym=s)[0].float()
        calls+=2
        a=-want.log_softmax(-1).gather(-1,target[...,None]).squeeze(-1)
        b=-bad.log_softmax(-1).gather(-1,target[...,None]).squeeze(-1)
        a,b=a.cpu().numpy(),b.cpu().numpy()
        legal,role,c2_miss,eos=mask_for(group)
        mask=torch.from_numpy(legal).cuda()
        raws=[]
        kept=[]
        for lo,hi in sorted({tuple(sorted((k,v))) for k,v in SWAP.items()}):
            u=model(x,prop=torch.full_like(p,lo),sym=s)[0].float()
            v=model(x,prop=torch.full_like(p,hi),sym=s)[0].float()
            calls+=2
            raws.append(distribution(u,v,target))
            kept.append(distribution(u,v,target,mask))
        raw=(raws[0]+raws[1])*.5
        masked=(kept[0]+kept[1])*.5
        assert np.isfinite(raw).all() and np.isfinite(masked).all()
        count=legal.sum(-1)
        for j,r in enumerate(group):
            n=len(r["roles"])
            by={}
            for name in PHASE_ROLES:
                ok=role[j]==ROLES.index(name) if name in ROLES else eos[j]
                mu=ok & (count[j]>1)
                forced=ok & (count[j]==1)
                zero=ok & (count[j]==0)
                by[name]=dict(positions=int(ok.sum()),multi=int(mu.sum()),forced=int(forced.sum()),
                    zero_support=int(zero.sum()),actual_target_outside_mask=int((ok & c2_miss[j]).sum()),
                    metrics_raw=dict(zip(PROBS,raw[j,ok].sum(0).tolist())),
                    metrics_same_prefix_multichoice_raw=dict(zip(PROBS,raw[j,mu].sum(0).tolist())),
                    metrics_c2_multichoice=dict(zip(PROBS,masked[j,mu].sum(0).tolist())),
                    metrics_c2_forced=dict(zip(PROBS,masked[j,forced].sum(0).tolist())))
            output.append(dict(group=r["group"],condition=r["energy"],condition_wrong=r["wrong"],system=r["system"],
                n_tokens=n,nll_correct_sum=float(a[j,:n].sum()),nll_wrong_sum=float(b[j,:n].sum()),roles=by))
    return dict(rows=output,physical_forwards=calls,wall_s=time.monotonic()-start)


def heldout_rows():
    source=P27/"data_manifest/A_test.csv"
    output=[]
    for r in fields(source):
        words=r["SLICES"].split()
        elements,edges,header=split_graph(r["SLICES"])
        roles=[0]*len(header.split())+[1]*len(elements)+[x for _ in edges for x in (2,3,4)]+[5]
        ids=[BOS,*map(STOI.__getitem__,words),EOS]
        assert len(roles)==len(ids)-1<=415
        output.append(dict(group=r["Group_ID"],ids=ids,roles=roles,swap=[],
              energy=float(r["Energy"]),system=r["Crystal_System"],source_cif_sha256=r["CIF_SHA256"]))
    return output


def freeze():
    d=heldout_rows()
    assert len(d)==238
    known={q["group"] for q in get("A_val")}
    assert not known&{r["group"] for r in d}
    for r in d:
        r["wrong"]=max(TARGETS,key=lambda x:abs(x-r["energy"]))
        assert abs(r["wrong"]-r["energy"])>=.75
    p=OUT/"manifests/heldout_condition_inputs.json"
    if p.exists():
        assert read(p)==d
    else:
        dump(p,d)
        dump(OUT/"manifests/heldout_condition_source.json",dict(path=str(P27/"data_manifest/A_test.csv"),sha256=sha(P27/"data_manifest/A_test.csv")))
        (OUT/"manifests/heldout_condition_inputs.sha256").write_text(f"{sha(p)}  {p.relative_to(OUT)}\n")
    print("Frozen independent original test groups",len(d),flush=True)


def run():
    verify(OUT/"manifests/selection.sha256")
    verify(OUT/"manifests/heldout_condition_inputs.sha256")
    req=read(OUT/"manifests/heldout_condition_inputs.json")
    card=int(os.environ["P82_CARD"])
    train82.bind("condition-diagnostic")
    for key,c in manifest("test").items():
        if c["arm"]=="F1" or evaluation_card("test",c)!=card:
            continue
        out=OUT/"diagnostic"/f"{key}.json"
        if out.exists():
            assert read(out)["sha256"]==c["sha256"]
            continue
        model=model_for(c)
        val=evaluate(model,req)
        val.update(sha256=c["sha256"],case=key,card=card,raw_probability_temperature=1.,
                   no_sampling_filter=True,mask="frozen C2 allowed IDs before top-k/top-p")
        dump(out,val)
        print("CONDITION",key,len(req),val["physical_forwards"],round(val["wall_s"],2),flush=True)
        del model
        torch.cuda.empty_cache()
    trainx.sample_gpu("diagnostics:end")


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("work",choices=("freeze","run"))
    a=q.parse_args().work
    (freeze if a=="freeze" else run)()
