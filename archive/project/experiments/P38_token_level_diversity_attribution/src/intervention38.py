"""Resume frozen C2 from selected P30 prefixes with legal forced actions."""
from collections import defaultdict
from pathlib import Path
import argparse
import time

import numpy as np
import torch

from core38 import A,DATA,EOS,HERE,N,RUN,VOCAB,WINDOW,digest,dump,probabilities,read,seed_for
from gpu30 import GPU
from kv import KVDecoder
from mask30 import Masks,Prefix
from readout28 import decode_completion
from replay38 import check,load
import infer as p15


def batch(targets):
    raw={}
    rows=[]
    audit={}
    for r in targets:
        block=r["block"]
        if block not in raw:
            raw[block]={s["sample_id"]:s for s in read(A/"runs/C2"/block/"raw.json")}
        hist=raw[block][r["sample_id"]]
        t=r["position"]
        token=hist["token_ids"][t]
        assert token==r["reference"]
        with np.load(HERE/r["tape"],allow_pickle=False) as tape:
            j=r["tape_index"]
            base=tape["p2"][j].copy()
            legal=tape["legal"][j].copy()
            initial_logits=tape["logits"][j].copy()
        assert all(legal[v] and base[v]>0 for v in (token,*r["alternatives"]))
        audit[r["prefix_id"]]=(base,legal,initial_logits)
        for slot,action in enumerate((token,*r["alternatives"])):
            for group,seed in enumerate(r["seeds"]):
                rows.append(dict(**r,action=action,action_role=f"F{slot}",replicate=group,cf_seed=seed,
                                 history=hist["token_ids"][:t]))
    return rows,audit


@torch.inference_mode()
def rollout(model,g,targets,gpu):
    rows,reference=batch(targets)
    size=len(rows)
    words=torch.full((size,WINDOW+1),EOS,device="cuda",dtype=torch.long)
    bos,p,s=p15.inputs(rows,g)
    words[:,:1]=bos
    kv=KVDecoder(model)
    states=[Prefix(g) for _ in rows]
    masks=Masks(g)
    done=[False]*size
    dead=[None]*size
    prefix_logged=set()
    tol=[]
    supports=[]
    times=0
    # Common uniform tape indexed by continuation offset. Different prefixes and replicates have independent seeds.
    rng_rows={seed:np.random.default_rng(seed).random(WINDOW) for row in rows for seed in [row["cf_seed"]]}
    uniforms=torch.from_numpy(np.stack([rng_rows[r["cf_seed"]] for r in rows])).to("cuda")
    rr=np.arange(size)
    tape_idx=torch.arange(size,device="cuda")
    t0=time.monotonic()
    for t in range(WINDOW):
        if t%32==0:
            check(gpu,1760)
        if all(done):
            break
        allowed=np.zeros((size,N),dtype=bool)
        forced=np.full(size,EOS)
        random=[]
        interventions=[]
        for i,(r,state) in enumerate(zip(rows,states,strict=True)):
            if done[i]:
                allowed[i,EOS]=True
                continue
            allow=masks.allowed_ids(state,WINDOW-t)
            if not allow:
                dead[i]=t
                done[i]=True
                allowed[i,EOS]=True
                continue
            allowed[i,list(allow)]=True
            if t<r["position"]:
                forced[i]=r["history"][t]
            elif t==r["position"]:
                forced[i]=r["action"]
                interventions.append(i)
            else:
                random.append(i)
                continue
            assert allowed[i,forced[i]],(r["prefix_id"],i,t,r["action_role"])
        z=kv(words[:,:t+1],p,s)[0][:,-1,:].float()
        p_next=probabilities(z,torch.from_numpy(allowed).to("cuda"))
        actions=torch.from_numpy(forced).to("cuda")
        if random:
            chosen=torch.as_tensor(random,device="cuda")
            probs=p_next[chosen]
            whole=probs.cumsum(-1,dtype=torch.float64)
            labels=torch.arange(N,device="cuda").expand_as(probs)
            last=torch.where(probs>0,labels,0).max(-1).values
            whole=torch.where(labels>=last[:,None],1.,whole)
            offsets=torch.as_tensor([t-rows[j]["position"]-1 for j in random],device="cuda")
            randomized=torch.searchsorted(whole.contiguous(),uniforms[chosen,offsets,None].contiguous(),right=True).flatten()
            actions[chosen]=torch.minimum(randomized,last).to(actions.dtype)
        deployed=actions.tolist()
        if interventions:
            lookup=p_next[interventions].cpu().numpy()
            logits=z[interventions].cpu().numpy()
            for k,i in enumerate(interventions):
                r=rows[i]
                first=r["prefix_id"]
                base,legal,original_z=reference[first]
                assert np.array_equal(allowed[i],legal)
                delta=float(np.max(np.abs(lookup[k]-base)))
                tv=float(.5*np.abs(lookup[k]-base).sum())
                logit_error=float(np.max(np.abs(logits[k]-original_z)))
                same_support=bool(np.array_equal(lookup[k]>0,base>0))
                assert delta<2e-5 and lookup[k,deployed[i]]>0,(first,delta)
                tol.append((delta,tv,logit_error))
                supports.append(same_support)
                prefix_logged.add(first)
        for i,(action,state) in enumerate(zip(deployed,states,strict=True)):
            assert allowed[i,action]
            if not done[i]:
                state.append(VOCAB[action])
                done[i]=action==EOS
        words[:,t+1]=actions
        times+=1
    assert prefix_logged==set(reference)
    results=[]
    made=words[:,1:].tolist()
    elapsed=time.monotonic()-t0
    for i,(r,ids) in enumerate(zip(rows,made,strict=True)):
        seed=seed_for(r["prefix_id"],r["replicate"],"reconstruction")%(2**32-2048)
        request=dict(candidate_id=i,condition=r["condition"],target_system=r["target_system"])
        raw=p15.readout(request,dict(enumerate(VOCAB)),ids,"C2",dict(dead_step=dead[i]),seed)
        body,first,status=decode_completion(ids)
        assert ids[:r["position"]]==r["history"] and ids[r["position"]]==r["action"]
        raw.update({k:v for k,v in r.items() if k not in ("history","truncated_logits")})
        raw.update(sample_id=f"{r['prefix_id']}:{r['action_role']}:{r['replicate']}",
            task=r["checkpoint"].split("_")[1],train_seed=int(r["checkpoint"].rsplit("seed",1)[1]),
            slices=body or "",readout_status=status,decode_this=True)
        # Structure worker RNG is seed+candidate_id. Remove arm-dependent slot offsets.
        raw["rng_seed"]=seed-i
        raw["reconstruction_seed"]=seed
        results.append(raw)
    return results,dict(gpu_batch_s=elapsed,forward_steps=times,requests=size,prefixes=len(targets),
        max_probability_error=max(x[0] for x in tol),max_TV=max(x[1] for x in tol),
        max_logit_error=max(x[2] for x in tol),same_probability_support=sum(supports),support_checks=len(supports))


def main(uuid):
    targets=read(DATA/"counterfactual_selection.json")
    assert len(targets["positions"]) and targets["planned_branches"]<=540
    locks=read(DATA/"historical_lock.json")["checkpoints"]
    by_checkpoint=defaultdict(list)
    for r in targets["positions"]:
        by_checkpoint[r["checkpoint"]].append(r)
    dest=RUN/"intervention"
    dest.mkdir(parents=True,exist_ok=False)
    gpu=GPU(uuid,HERE/"logs/intervention_gpu_telemetry.csv")
    events=[]
    try:
        for k,prefixes in sorted(by_checkpoint.items()):
            check(gpu,1760)
            model,g=load(dict(run=k),locks)
            results,meta=rollout(model,g,prefixes,gpu)
            del model
            path=dest/k/"raw.json"
            dump(path,results)
            row=dict(checkpoint=k,raw=str(path.relative_to(HERE)),raw_sha=digest(path),**meta)
            events.append(row)
            dump(DATA/"intervention_gpu_progress.json",events)
            print(row,flush=True)
        assert sum(x["requests"] for x in events)==targets["planned_branches"]
        dump(DATA/"intervention_receipt.json",dict(status="PASS",uuid=uuid,events=events,max_cuda=torch.cuda.max_memory_allocated()))
    finally:
        gpu.finish()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("uuid")
    main(p.parse_args().uuid)
