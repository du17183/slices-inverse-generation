"""Fresh natural parent discovery and four-arm frozen MatterGPT inference."""
import argparse
from collections import Counter,defaultdict
from itertools import accumulate
import os
import time

import numpy as np
import torch

import infer
from cache33 import BlockCache
from core39 import *
from cpu39 import fork
from gpu30 import GPU


def model_for(task,seed,lock):
    key=f"baseline_{task}_seed{seed}"
    m,g,_,p=infer.load_run(key)
    assert p["weight_sha256"]==lock[key]["sha256"] and g.stoi==STOI
    return key,m,g,p


def cache_for(m,g,requests):
    _,p,s=infer.inputs(requests,g)
    return BlockCache(m,p,s)


def step_prob(z,allow):
    active=np.zeros((len(allow),N),dtype=bool)
    for i,tokens in enumerate(allow):
        active[i,list(tokens or (EOS,))]=True
    return probabilities(z,torch.from_numpy(active).to(z.device)).cpu().numpy()


def physical(cache):
    return cache.requests+cache.init_calls


def cost(cache):
    return dict(forwards=physical(cache),row_tokens=cache.row_tokens if cache.init_calls==0 else cache.n+cache.row_tokens)


@torch.inference_mode()
def run_suffix(cache,cursors,seqs,streams,mask,gpu,record=None):
    failures=[None]*len(seqs)
    started=[len(ss) for ss in seqs]
    parser=0.
    for i in range(WINDOW):
        if i%32==0:
            gpu.validate()
        t0=time.monotonic()
        allow=[]
        todo=[]
        for j,c in enumerate(cursors):
            enabled=c.phase!="ended" and len(seqs[j])<WINDOW and failures[j] is None
            legal=(mask.allowed_ids(c,WINDOW-len(seqs[j])) if enabled else None)
            if enabled and not legal:
                failures[j]=len(seqs[j])
            allow.append(legal)
            if legal:
                todo.append(j)
        parser+=time.monotonic()-t0
        if not todo:
            break
        selected=set(todo)
        feed=[([ss[-1]] if ss else [BOS]) if j in selected else [] for j,ss in enumerate(seqs)]
        z=cache.verify(feed)[:,0]
        q=step_prob(z,allow)
        original=record is not None
        before=z.cpu().numpy() if original else None
        cache.settle(list(map(len,feed)))
        t0=time.monotonic()
        for j in todo:
            row=q[j]
            c=cursors[j]
            if original and EOS in allow[j] and len(allow[j])>1:
                record(j,c,allow[j],before[j],row)
            token=draw(row,streams[j][len(seqs[j])-started[j]])
            assert token in allow[j]
            c.push(token)
            seqs[j].append(token)
        parser+=time.monotonic()-t0
    return failures,parser


def tape(seed):
    return np.random.default_rng(seed).random(WINDOW)


def parent_template(key,task,train_seed,p,n,split):
    return dict(parent_request_id=f"P39:{split}:s{train_seed}:{task}:p{n:04d}",checkpoint=key,
                task=task,train_seed=train_seed,weight_sha=p["weight_sha256"],target_system=SYSTEMS[n%7],
                condition=TARGETS[task],condition_id=f"{task}:{SYSTEMS[n%7]}",source_index=n,
                parent_seed=seed_for(split,train_seed,task,"PARENT",n),split=split)


@torch.inference_mode()
def discover(m,g,requests,gpu):
    started=time.monotonic()
    cache=cache_for(m,g,requests)
    cursors=[Cursor(g) for _ in requests]
    seq=[[] for _ in requests]
    manifest=[[] for _ in requests]
    invalid=Counter()

    def capture(j,c,allowed,z,q):
        # Same lexical state and actual parse are required. Native final graph validation remains downstream.
        try:
            n,e=parse_boundary(g,c)
        except (ValueError,IndexError,AssertionError,KeyError) as failure:
            invalid[type(failure).__name__]+=1
            return
        row=requests[j]
        ids=c.ids.copy()
        ph=prefix_identity(row,ids)
        allowed=sorted(allowed)
        state=state_for(g,c)
        live=float(np.sum(q[np.arange(N)!=EOS],dtype=np.float64))
        native=set(c.allowed(WINDOW-len(ids),2))
        assert {STOI[v] for v in native}==set(allowed)
        manifest[j].append(dict(prefix_id=ph,state_sha=hash_record(state),ids=ids,state=state,EOS_logit=float(z[EOS]),
              p_eos=float(q[EOS]),p_continue=live,legal_mask_ids=allowed,
              n_legal_non_eos=len(allowed)-1,sampling_non_eos=int((q>0).sum())-int(q[EOS]>0),
              c2_support={str(k):float(q[k]) for k in np.flatnonzero(q)},sampling={"T":.9,"k":50,"p":.9,"window":415}))

    stop,parser=run_suffix(cache,cursors,seq,[tape(r["parent_seed"]) for r in requests],Masks(g),gpu,capture)
    torch.cuda.synchronize()
    result=[dict(r,token_ids=y,first_eos=len(y)-1 if y and y[-1]==EOS else None,dead_step=d,eligible_prefixes=o)
            for r,y,d,o in zip(requests,seq,stop,manifest,strict=True)]
    return result,dict(seconds=time.monotonic()-started,parser_s=parser,generated_tokens=sum(map(len,seq)),invalid_prescreen=invalid,
                       requests=len(seq),**cost(cache))


def allocate(parents,needed,old,globally_seen):
    available=[]
    f=Counter()
    for row in parents:
        opts=[]
        for pre in row["eligible_prefixes"]:
            if pre["prefix_id"] in old or pre["prefix_id"] in globally_seen:
                f["historical_or_previous_exact_prefix"]+=1
            elif not (pre["p_eos"]>0 and pre["p_continue"]>0):
                f["zero_support_stop_or_continue"]+=1
            else:
                opts.append(pre)
        if not opts:
            f["no_both_positive_position"]+=1
            continue
        rng=np.random.default_rng(seed_for(row["split"],row["parent_request_id"],"choose-position"))
        choice=opts[int(rng.integers(len(opts)))]
        item={k:v for k,v in row.items() if k not in ("token_ids","eligible_prefixes")}
        available.append(dict(item,**choice,within_parent_candidates=len(opts)))
    assert len(available)>=needed,(len(available),needed)
    selected=[]
    counts=Counter()
    def bins(r):
        t=len(r["ids"])
        n=r["state"]["n"]
        e=r["state"]["edge_count"]
        p=r["p_eos"]
        return (("length",int(np.searchsorted([100,200,300],t,side="right"))),
                ("node",int(np.searchsorted([9,15],n,side="right"))),
                ("edge",int(np.searchsorted([21,51],e,side="right"))),
                ("prob",int(np.searchsorted([.20,.50],p,side="right"))))
    while len(selected)<needed:
        provision=[r for r in available if r["prefix_id"] not in globally_seen]
        if not provision:
            raise ValueError("Distinct prefix quota unavailable")
        item=min(provision,key=lambda r:(sum(counts[k] for k in bins(r)),seed_for(r["prefix_id"],"balance")))
        selected.append(item)
        globally_seen.add(item["prefix_id"])
        counts.update(bins(item))
    return selected,dict(available_parents=len(available),excluded=dict(f),
        selected_bins={str(k):v for k,v in counts.items()})


@torch.inference_mode()
def prefill(model,g,roots,gpu):
    started=time.monotonic()
    cache=cache_for(model,g,roots)
    cursors=[]
    for row in roots:
        c=make_cursor(g,row["ids"])
        assert hash_record(state_for(g,c))==row["state_sha"]
        cursors.append(c)
    words=[[BOS]+r["ids"] for r in roots]
    zs=cache.verify(words)
    z=zs[torch.arange(len(roots),device=zs.device),
               torch.tensor([len(s)-1 for s in words],device=zs.device)]
    cache.settle(list(map(len,words)))
    masks=Masks(g)
    q=step_prob(z,[masks.allowed_ids(s,WINDOW-len(s.ids)) for s in cursors])
    for r,x in zip(roots,q,strict=True):
        historic=np.zeros(N)
        for k,p in r["c2_support"].items():
            historic[int(k)]=p
        assert np.array_equal(historic>0,x>0),(r["unit_id"],"support")
        assert np.max(np.abs(historic-x))<=2e-5,(r["unit_id"],"cache replay")
    return cache,cursors,q,dict(seconds=time.monotonic()-started,parser_s=0.,generated_tokens=0,**cost(cache))


@torch.inference_mode()
def child(m,g,parents,gpu,arm,prefix=None):
    started=time.monotonic()
    masks=Masks(g)
    rows=[]
    for i,r in enumerate(parents):
        for rep in (0,1):
            # Paired across B1/B2 only. Native B0/B3 remain disjoint.
            domain="PAIR" if arm in ("B1","B2") else arm
            random_seed=seed_for(r["split"],r["train_seed"],r["unit_id"],domain,rep)
            rows.append((i,r,rep,random_seed,tape(random_seed)))
    assigned={}
    memory=None
    inputs=[]
    if prefix is not None:
        src,parent_cursor,q,pre_cost=prefix
        for i,r,rep,s,u in rows:
            if arm=="B2":
                cprob=conditioned(q[i])
                action=EOS if rep==0 else draw(cprob,u[0])
            else:
                action=draw(q[i],u[0])
            cursor=parent_cursor[i].fork()
            cursor.push(action)
            sequence=r["ids"]+[action]
            if action==EOS:
                assigned[i,rep]=package(r,arm,sequence,None if arm=="B2" else s,rep)
            else:
                inputs.append((i,r,rep,s,u[1:],cursor,sequence))
        if inputs:
            memory=fork(src,[r[0] for r in inputs])
        met=dict(pre_cost)
        computed_suffix_tokens=0
        cpu_parser=0.
    else:
        inputs=[(i,r,rep,s,u,Cursor(g),[]) for i,r,rep,s,u in rows]
        memory=cache_for(m,g,[r[1] for r in inputs])
        met=dict(seconds=0.,parser_s=0.,generated_tokens=0,forwards=0,row_tokens=0)
    if memory:
        seq=[r[-1] for r in inputs]
        cur=[r[-2] for r in inputs]
        prefix_lens=[len(s) for s in seq]
        failures,extra=run_suffix(memory,cur,seq,[r[4] for r in inputs],masks,gpu)
        for v,y,d in zip(inputs,seq,failures,strict=True):
            i,request,rep,s,*_=v
            assigned[i,rep]=package(request,arm,y,s,rep,d)
        for k,val in cost(memory).items():
            met[k]+=val
        met["parser_s"]+=extra
    torch.cuda.synchronize()
    final=[assigned[i,rep] for i,r,rep,s,u in rows]
    met["seconds"]+=time.monotonic()-started
    met["generated_tokens"]=sum(r["generated_positions"]-r["prefix_positions"] for r in final) if prefix else sum(
        r["generated_positions"] for r in final)
    met.update(requests=len(final),arm=arm,task=parents[0]["task"],train_seed=parents[0]["train_seed"],
               block=parents[0]["block"],shared_prefill_seconds=prefix[3]["seconds"] if prefix else 0.)
    if arm=="B2":
        for row,(i,r,rep,s,u) in zip(final,rows,strict=True):
            first=row["token_ids"][len(r["ids"])]
            row.update(first_action=first,p_eos_frozen=r["p_eos"],p_continue_frozen=r["p_continue"],
                       conditional_first_probability=float(conditioned(q[i])[first]) if rep==1 else 1.0)
            assert (first==EOS)==(rep==0)
    return final,met


@torch.inference_mode()
def main(uuid,split,seed,total_units):
    if split=="pilot_v1":
        assert (seed,total_units)==(42,128)
    else:
        assert split=="confirm_v1" and seed in (42,43,44) and total_units in (300,500)
        assert read(DATA/"decision_pilot.json")["decision"]=="GO"
    stage=f"{split}_s{seed}"
    based=RUN/stage
    based.mkdir(parents=True,exist_ok=False)
    gpu=GPU(uuid,HERE/"logs"/f"{stage}_gpu_telemetry.csv")
    lock=read(DATA/"frozen_inputs.json")["checkpoints"]
    prior=[]
    for r in read(OLD/"data/counterfactual_selection.json")["positions"]:
        if r["category"]!="EOS":
            continue
        source=ROOT/"experiments/P30_constrained_decoding/runs/C2"/r["block"]/"raw.json"
        a=next(a for a in read(source) if a["sample_id"]==r["sample_id"])
        parent=dict(checkpoint=r["checkpoint"],condition=r["condition"],target_system=r["target_system"])
        prior.append(prefix_identity(parent,a["token_ids"][:r["position"]]))
    if split=="confirm_v1":
        prior.extend(r["prefix_id"] for r in read(RUN/"pilot_v1_s42/prefix_manifest.json"))
    all_parents=[]
    prefixes=[]
    seen=set()
    progress=[]
    groups={}
    parents_cost=[]
    try:
        for ti,task in enumerate(TASKS):
            key,model,g,prov=model_for(task,seed,lock)
            count=112 if split=="pilot_v1" else (450 if total_units==500 else 280)
            tasks=[parent_template(key,task,seed,prov,i,split) for i in range(count)]
            streamed=[]
            for i in range(0,count,24):
                a,b=discover(model,g,tasks[i:i+24],gpu)
                streamed.extend(a)
                parents_cost.append(dict(b,task=task,batch=i//24))
            dump(based/f"parents_{task}.json",streamed)
            quota=total_units//3+int(ti<total_units%3)
            chosen,account=allocate(streamed,quota,set(prior),seen)
            for index,x in enumerate(chosen,start=len(prefixes)):
                x["index"]=index
                x["unit_id"]=f"P39:{split}:s{seed}:u{index:04d}"
                x["block"]=f"{task}_{(index-len(prefixes))//12:03d}"
            prefixes.extend(chosen)
            all_parents.extend(streamed)
            groups[task]=account
            del model
        assert len(prefixes)==total_units
        dump(based/"prefix_manifest.json",prefixes)
        dump(based/"parent_discovery_receipt.json",dict(groups=groups,cost=parents_cost,parents=len(all_parents),
             all_eos_legal_nontrivial=sum(len(r["eligible_prefixes"]) for r in all_parents),
             passed_total=len(prefixes),p38_excluded_prefixes=len(set(prior))))
        seal=digest(based/"prefix_manifest.json")
        (based/"prefix_SHA256").write_text(f"{seal}  prefix_manifest.json\n")
        print("Cohort frozen",len(prefixes),"parents",len(all_parents),flush=True)
        for task in TASKS:
            _,model,g,_=model_for(task,seed,lock)
            blocks=defaultdict(list)
            for r in prefixes:
                if r["task"]==task:
                    blocks[r["block"]].append(r)
            for block,units in blocks.items():
                gpu.validate()
                prem=prefill(model,g,units,gpu)
                for arm in ARMS:
                    result,met=child(model,g,units,gpu,arm,prem if arm in ("B1","B2") else None)
                    path=based/arm/block/"raw.json"
                    dump(path,result)
                    progress.append(dict(met,raw=str(path.relative_to(HERE)),raw_sha=digest(path)))
                    dump(based/"generation_progress.json",progress)
                del prem
                print("Generated",stage,block,"units",len(units),flush=True)
            del model
        assert sum(p["requests"] for p in progress)==total_units*8
        dump(based/"generation_receipt.json",dict(prefix_manifest_sha=seal,uuid=uuid,training_seed=seed,stage=stage,
               physical_gpu_s=gpu.elapsed(),batches=progress,requests=total_units*8,peak_bytes=torch.cuda.max_memory_allocated()))
    finally:
        gpu.finish()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("uuid")
    p.add_argument("--split",default="pilot_v1")
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--units",type=int,default=128)
    a=p.parse_args()
    main(a.uuid,a.split,a.seed,a.units)
