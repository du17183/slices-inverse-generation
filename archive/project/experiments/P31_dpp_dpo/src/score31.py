"""Teacher-forced CPU scores on immutable P30 checkpoints; no generation."""
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
import time

import torch
import torch.nn.functional as F

from io31 import DATA,D,ROOT,EOS,BOS,SYSTEMS,read,dump,digest,rows
from core import build
from model24 import load_m1


def model_for(rec):
    if rec["cohort"]=="P30-A":
        m,info=build(rec["task"],rec["train_seed"],"M0",None)
        assert info["weight_sha256"]==rec["weight_sha"]
    else:
        m,origin=load_m1("eform",rec["train_seed"])
        ck=ROOT/rec["model_path"]
        assert digest(ck)==rec["weight_sha"]
        m.load_state_dict(torch.load(ck,map_location="cpu",weights_only=True),strict=True)
    return m.eval()


def pack(rows):
    n=[r["first_eos"]+1 for r in rows]
    width=max(n)
    x=[]
    y=[]
    for r,k in zip(rows,n,strict=True):
        ids=r["token_ids"][:k]
        assert ids[-1]==EOS and all(w not in (BOS,EOS) for w in ids[:-1])
        end=[EOS]*(width-k)
        x.append([BOS,*ids[:-1],*end])
        y.append([*ids,*end])
    x,y,order=map(torch.tensor,(x,y,n))
    p=torch.tensor([list(r["condition"].values()) for r in rows],dtype=torch.float32)
    cs=torch.eye(7)[[SYSTEMS.index(r["target_system"]) for r in rows]]
    return x,y,p,cs,(torch.arange(width)<order[:,None]),order


@torch.inference_mode()
def score(leaf):
    started=time.monotonic()
    cpu=time.process_time()
    torch.set_num_threads(D["torch_cpu_threads_per_scorer"])
    m=model_for(leaf[0])
    tokens=sorted(leaf,key=lambda r:r["first_eos"])
    out=[]
    for i in range(0,len(tokens),12):
        group=tokens[i:i+12]
        x,y,p,cs,active,n=pack(group)
        logits=m(x,prop=p,sym=cs)[0]
        target_lp=logits.float().log_softmax(dim=-1).gather(-1,y[...,None]).squeeze(-1)
        lp=(target_lp*active).sum(1)
        assert torch.isfinite(lp).all() and (lp<0).all()
        for r,v,k in zip(group,lp.tolist(),n.tolist(),strict=True):
            out.append(dict(sample_id=r["sample_id"],n_tokens=k,sequence_logp=v,
                            mean_logp=v/k,weight_sha=r["weight_sha"]))
    return dict(model=leaf[0]["model_path"],n=len(out),results=out,
                seconds=time.monotonic()-started,cpu_seconds=time.process_time()-cpu)


def main():
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    start=time.monotonic()
    cohorts=defaultdict(list)
    for r in read(DATA/"p30_request_index.json"):
        if r["arm"]=="C2" and r["reasonable"]:
            assert r["readout_status"]=="OK"
            cohorts[r["model_path"]].append(r)
    assert len(cohorts)==18
    all_results=[]
    with ProcessPoolExecutor(max_workers=D["parallel_scorers"],mp_context=get_context("fork")) as executor:
        for x in executor.map(score,cohorts.values()):
            all_results.append(x)
            print(x["model"],x["n"],round(x["seconds"],2),flush=True)
    dump(DATA/"scores.json",dict(cpu_wall_s=time.monotonic()-start,
         cpu_seconds=sum(r["cpu_seconds"] for r in all_results),
         models=all_results,total=sum(r["n"] for r in all_results)))
    print("UNMASKED TEACHER FORCED CPU SCORES",sum(r["n"] for r in all_results),flush=True)

if __name__=="__main__":
    main()
