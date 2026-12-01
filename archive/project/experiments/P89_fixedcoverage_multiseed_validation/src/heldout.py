"""Measure prefix behavior and structured-head interventions on frozen validation texts."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import fcntl
import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

from run_panel import TRACK, TOP, SEEDS, bind, read, dump, sha, uid
from data45 import START_SHA, STOI, VOCAB, ROLES, batch
from architecture86 import build as source
from probability86 import groups, numbers, FEATURES


def checkpoint(conf, seed):
    method = conf["method"]
    if method in ("Frozen","MLE","K2"):
        net=source("MLE" if method=="Frozen" else method)
    elif TRACK=="P89":
        net=source("AdaMTP")
    else:
        from models92 import build
        net=build(method,seed)
    if method!="Frozen":
        path=Path(conf["path"])
        assert sha(path)==conf["sha256"]
        obj=torch.load(path,map_location="cpu",weights_only=True)
        assert (obj["seed"],obj["arm"],obj["step"],obj["source_sha256"])==(seed,method,conf["step"],START_SHA)
        net.load_state_dict(obj["model"],strict=True)
    return net.eval()


def accrue(stats,k,subset,values):
    m=values[subset]
    stats[k]+=np.array([int(subset.sum()),*m.sum(0,dtype=torch.float64).tolist()])


def one(pair):
    seed, arm = pair
    run,_=bind(seed)
    meta=read(run/"manifests/input_identity.json")
    path=Path(meta["validation_path"])
    assert sha(path)==meta["validation_sha256"]
    v=sorted(read(path),key=lambda r:uid(seed,"held-prefix-diagnostic", r["group"]))[:128]
    tbl=read(run/"test/configs/cases.json")
    case=read(run/"manifests/test_owners.json")["selected"][arm]
    c=tbl[case]
    model=checkpoint(c,seed)
    torch.set_num_threads(2)
    tags={}
    details=defaultdict(lambda:np.zeros(5,np.float64))
    mechanism={"pointer":[],"event_delta":[],"state_delta":[],"role_delta":[],"edge_event_exact":[],"disabled_nll":[]}
    p0_stats=defaultdict(list)

    def save(name):
        def capture(_,in_,out):
            tags[name]=out.detach().float()
        return capture

    is_new=hasattr(model.base,"structure")
    head=model.base.structure if is_new else None
    handles=[]
    if head is not None:
        for name in ("gate","key","query","up","role_gate","affine","value","qkv"):
            if hasattr(head,name):
                handles.append(getattr(head,name).register_forward_hook(save(name)))
    event_total=0
    with torch.inference_mode():
        for i,(x,y,p,s,legal,r,_,_) in enumerate(groups(v)):
            tags.clear()
            z=model.base(x,prop=p,sym=s)[0].float()
            nll=F.cross_entropy(z.transpose(1,2),y,reduction="none",ignore_index=-100)
            actual=y.clamp_min(0)
            valid=y>=0
            ztop=z.argmax(-1)
            frac=(z.softmax(-1)*legal).sum(-1)
            contain=legal.gather(-1,actual.unsqueeze(-1)).squeeze(-1)
            lr=z.masked_fill(~legal,-torch.inf).argmax(-1)
            tape=torch.stack((nll,ztop.eq(y),frac,lr.eq(y)&contain),-1)
            yy=np.asarray(r)
            for k,mask in {"All":valid,**{name:torch.from_numpy(yy==j) for j,name in enumerate(ROLES)}}.items():
                accrue(details,k,mask,tape)
            refs=(torch.from_numpy(yy==ROLES.index("U"))|torch.from_numpy(yy==ROLES.index("V")))
            far=torch.zeros_like(refs)
            medium=torch.zeros_like(refs)
            for b,t in zip(*torch.where(refs),strict=True):
                declaration=torch.where(torch.from_numpy(yy[b]==ROLES.index("NODE")))[0]+1
                node=int(VOCAB[int(y[b,t])])
                gap=int(t-declaration[node])
                far[b,t]=gap>96
                medium[b,t]=32<gap<=96
            for name,sel in (("ref_gt96",far),("ref_33_96",medium),("ref_le32",refs&~(far|medium))):
                accrue(details,name,sel,tape)
            u,vp=torch.where(torch.from_numpy(yy==ROLES.index("U")))
            w=ztop.eq(y)
            edge=(w[u,vp]&w[u,vp+1]&w[u,vp+2])
            event_total+=edge.numel()
            mechanism["edge_event_exact"].append(int(edge.sum()))
            from models_readout import summarize
            summarize(is_new, c["method"], model, x,y,p,s,valid,refs,far,tags,z,mechanism,p0_stats)
    for h in handles:
        h.remove()
    dest=run/"manifests"/f"heldout_{arm}.json"
    summaries={k:dict(n=int(a),nll=b/a if a else None,top1=c/a if a else None,legal_mass=d/a if a else None,
                      legal_top1=e/a if a else None) for k,(a,b,c,d,e) in details.items()}
    trace=[]
    for f in sorted((run/"test"/"generation"/case).glob("block_*.json")):
        trace.extend(read(f)["records"])
    trace_stat=dict(n=len(trace),parse_count=sum(bool(z.get("slices")) for z in trace),
          dead=sum(z.get("dead_step") is not None for z in trace),masked_steps=sum(z.get("masked_steps",0) for z in trace),
          argmax_changed=sum(z.get("changed_top_choice",0) for z in trace),
          no_eos=sum(z.get("first_eos") is None for z in trace),mean_eos_position=float(np.mean([z["first_eos"] for z in trace if z.get("first_eos") is not None])))
    dump(dest,dict(seed=seed,arm=arm,case=case,n_structures=len(v),group_ids=[r["group"] for r in v],weights=c["sha256"],
         structure_summaries=summaries,mechanism=mechanism,auxiliary=dict(p0_stats),event_total=event_total,live_C2=trace_stat))
    print("HELDOUT",seed,arm,flush=True)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    pairs=[]
    for s in SEEDS[TRACK]:
        run=TOP/"runs"/str(s)
        for arm in read(run/"configs/protocol.json")["arms"]:
            if not (run/"manifests"/f"heldout_{arm}.json").exists():
                pairs.append((s,arm))
    with ProcessPoolExecutor(max_workers=5) as pool:
        list(pool.map(one,pairs))


if __name__=="__main__":
    main()
