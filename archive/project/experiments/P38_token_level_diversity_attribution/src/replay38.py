"""Exact fixed-weight GPU replay of P30's saved C0/C2 batches."""
import argparse
from collections import defaultdict
import os
import time

import numpy as np
import torch

from core38 import A,BLOCKS,DATA,EOS,HERE,N,RUN,STOI,WINDOW,digest,dump,probabilities,read,stream
from gpu30 import GPU
from kv import KVDecoder
import infer as p15


def check(gpu,hard_seconds):
    if gpu.elapsed()>hard_seconds:
        raise TimeoutError("P38 GPU elapsed limit")
    gpu.validate()


def load(block,identity):
    m,g,samples,prov=p15.load_run(block["run"])
    assert g.stoi==STOI and prov["weight_sha256"]==identity[block["run"]]["sha256"]
    return m,g


@torch.inference_mode()
def replay(model,g,block,arm,gpu):
    raw=read(A/"runs"/arm/block/"raw.json")
    expected=torch.tensor([r["token_ids"] for r in raw],device="cuda")
    r0=raw[0]["rng_seed"]
    assert all(r["rng_seed"]==r0 for r in raw)
    by_slot={r["sample_id"]:i for i,r in enumerate(raw)}
    masks=np.zeros((len(raw),WINDOW,N),dtype=bool)
    prefix_set=list(stream(DATA/"events"/arm/f"{block}.jsonl.gz"))
    ends=np.array([WINDOW if r["first_eos"] is None else r["first_eos"]+1 for r in raw])
    for row in prefix_set:
        masks[by_slot[row["sample_id"]],row["position"],row["legal"]]=True
    c2_mask=masks.copy()
    for i,end in enumerate(ends):
        c2_mask[i,end:,EOS]=True
        assert arm!="C2" or c2_mask[i].any(-1).all()
    mask_device=torch.as_tensor(c2_mask,device="cuda")
    x,prop,sym=p15.inputs(raw,g)
    xs=torch.cat((x,expected),dim=1)
    kv=KVDecoder(model)
    p15.set_seed(r0)
    result=[]
    samples=[]
    for t in range(WINDOW):
        if t%32==0:
            check(gpu,1150)
        z=kv(xs[:,:t+1],prop=prop,sym=sym)[0][:,-1,:]
        prob=probabilities(z,mask_device[:,t,:] if arm=="C2" else None)
        samples.append(torch.multinomial(prob,1)[:,0])
        result.append(z)
    same=torch.stack(samples,1).cpu().numpy()
    target=expected.cpu().numpy()
    if not np.array_equal(same,target):
        i,t=map(int,np.argwhere(same!=target)[0])
        dump(DATA/"replay_failure.json",dict(block=block,arm=arm,mismatches=int((same!=target).sum()),
             sample=raw[i]["sample_id"],position=t,observed=int(same[i,t]),expected=int(target[i,t])))
        raise AssertionError(f"Historical tokens differ at {arm}/{block}/{i}/{t}")
    logits=torch.stack(result,1)
    start=np.arange(WINDOW)[None,:]<ends[:,None]
    m=c2_mask[start]
    logits=logits[torch.from_numpy(start).to(logits.device)]
    valid=np.flatnonzero(m.any(-1))
    prob1=probabilities(logits)
    qmask=torch.zeros_like(prob1)
    q=torch.zeros_like(prob1)
    if len(valid):
        v=torch.from_numpy(valid).to(logits.device)
        mm=torch.from_numpy(m[valid]).to(logits.device)
        qmask[v]=probabilities(logits[v],mm,trunc=False)
        q[v]=probabilities(logits[v],mm,trunc=True)
    assert torch.isfinite(logits).all()
    ptr=np.concatenate(([0],np.cumsum(ends)))
    path=RUN/"replay"/arm/f"{block}.npz"
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez(path,logits=logits.cpu().numpy(),p0=prob1.cpu().numpy(),p2_mask=qmask.cpu().numpy(),
             p2=q.cpu().numpy(),legal=m,token_ids=target[start],offsets=ptr)
    if arm=="C2":
        z=logits.argmax(-1).cpu().numpy()
        for i,x in enumerate(raw):
            lo,hi=ptr[i:i+2]
            assert np.count_nonzero(~m[np.arange(lo,hi),z[lo:hi]])==x["changed_top_choice"]
            assert [int(t) for t in np.flatnonzero(~m[lo:hi,EOS])]==x["eos_rejected_steps"]
    return dict(arm=arm,block=block,request_count=len(raw),exact_tokens=same.size,stored_positions=int(start.sum()),
                path=str(path.relative_to(HERE)),sha256=digest(path),rng_seed=r0)


def main(uuid):
    locks=read(DATA/"historical_lock.json")["checkpoints"]
    assert os.environ["CUDA_VISIBLE_DEVICES"]==uuid
    results=[]
    gpu=GPU(uuid,HERE/"logs/replay_gpu_telemetry.csv")
    start=time.monotonic()
    try:
        model=None
        last=None
        for block,b in BLOCKS.items():
            if b["run"]!=last:
                del model
                model,g=load(b,locks)
                last=b["run"]
            for arm in ("C0","C2"):
                check(gpu,1150)
                result=replay(model,g,block,arm,gpu)
                results.append(result)
                print(result["arm"],result["block"],result["stored_positions"],flush=True)
                dump(DATA/"replay_progress.json",results)
        assert len(results)==54 and sum(r["exact_tokens"] for r in results)==249000
        dump(DATA/"replay_receipt.json",dict(status="PASS",uuid=uuid,within_process_s=time.monotonic()-start,
             max_cuda_allocated=torch.cuda.max_memory_allocated(),batches=results))
    finally:
        gpu.finish()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("uuid")
    main(parser.parse_args().uuid)
