"""Matched paused-state completion using the original FP32 backbone and SlotKV."""
from collections import defaultdict
import os
import socket
import sys
import time
import numpy as np
import torch
from inference.locked_entrypoint import load_frozen_inputs
from kv_cache_compaction import SlotKV
from benchmark import p16,tensor_inputs,draw
from mask30 import Masks,Prefix
from semantic_prefix_aligner import scan
from readout28 import decode_completion
from io110 import *

BATCH=20
WINDOW=415
def stream(row,seed):
    a=int(digest(f"P110|{row['structure_id']}|{seed}")[:32],16)
    return np.random.Generator(np.random.PCG64DXSM(a)).random(WINDOW)

def paired_cases(plan):
    for row in plan:
        for view in ("A","B"):
            yield row,view

@torch.inference_mode()
def batch(cases,model,g,policy,seed,prior):
    ids=[list(r[k]) for r,k in cases]
    dev=next(model.parameters()).device
    bos,eos=g.stoi[">"],g.stoi["<"]
    amounts,systems=tensor_inputs([dict(condition=r["condition"][0],target_system=r["condition"][1]) for r,_ in cases],g,dev)
    cache=SlotKV(model,len(cases))
    cache.prefill(list(range(len(cases))),amounts,systems)
    prompts=[[bos]+a for a in ids]
    first=np.full((len(ids),183),np.nan,dtype=np.float32)
    for step in range(max(map(len,prompts))):
        lab=[j for j,a in enumerate(prompts) if step<len(a)]
        z=cache.decode(lab,[step]*len(lab),torch.tensor([[prompts[j][step]] for j in lab],device=dev))[:,0]
        last=[k for k,j in enumerate(lab) if step+1==len(prompts[j])]
        if last:first[[lab[k] for k in last]]=z[last].cpu().numpy()
    if not np.isfinite(first).all():raise ValueError("Invalid initial logits")
    initial=max(float(np.abs(z-prior[(r["group_id"],v)]).max()) for z,(r,v) in zip(first,cases))
    if initial>1e-4:raise ValueError(f"P109 first-logit parity failed: {initial}")
    states=[Prefix(g) for _ in ids]
    masks=Masks(g)
    for x,state,(r,view) in zip(ids,states,cases,strict=True):
        for t in x:state.append(g.itos[t])
        assert tuple(sorted(masks.allowed_ids(state,WINDOW-len(x))))==tuple(r["legal"])
    tokens=[a.copy() for a in ids]
    uniforms=[stream(r,seed) for r,_ in cases] if seed is not None else None
    active=list(range(len(cases)))
    out=first
    reasons={}
    traces=[]
    while active:
        gates=np.zeros((len(active),183),np.bool_)
        supports=[]
        for i,j in enumerate(active):
            allow=tuple(masks.allowed_ids(states[j],WINDOW-len(tokens[j]))) if policy=="C2" else tuple(range(183))
            supports.append(allow)
            gates[i,list(allow)]=True
            if not allow:reasons[j]="C2_EMPTY_SUPPORT"
        if not np.isfinite(out).all():raise ValueError("Nonfinite completion logits")
        z=torch.as_tensor(out,device=dev).masked_fill(~torch.as_tensor(gates,device=dev),-torch.inf)
        if seed is None:
            truncated=z
            chosen=z.argmax(-1).tolist()
        else:
            truncated=p16.p15.filtered(z/.9,50,.9)
            dead=~torch.as_tensor(gates.any(1),device=dev)
            truncated[dead,0]=0.
            choices=torch.softmax(truncated,dim=-1)
            u=torch.tensor([uniforms[j][len(tokens[j])-len(ids[j])] for j in active],dtype=torch.float64,device=dev)
            chosen=draw(choices,u).tolist()
        fs=torch.isfinite(truncated).cpu().numpy()
        kept=[]
        for i,j in enumerate(active):
            k=chosen[i] if supports[i] else -1
            traces.append((j,len(tokens[j]),k,out[i],gates[i],fs[i]&gates[i]))
            if not supports[i]:continue
            assert k in supports[i]
            tokens[j].append(k)
            if k==eos:
                reasons[j]="NATURAL_EOS"
            elif len(tokens[j])>=WINDOW:
                reasons[j]="TOKEN_LIMIT"
            else:
                if policy=="C2":states[j].append(g.itos[k])
                kept.append(j)
        if kept:
            at=[len(tokens[j]) for j in kept]
            nxt=torch.tensor([[tokens[j][-1]] for j in kept],device=dev)
            out=cache.decode(kept,at,nxt)[:,0].cpu().numpy()
        active=kept
    results=[]
    for j,(r,view) in enumerate(cases):
        t=tokens[j]
        if reasons[j]=="NATURAL_EOS":
            body,e,status=decode_completion(t+[eos]*(WINDOW-len(t)))
        else:
            body,e,status=None,None,reasons[j]
        scope="greedy" if seed is None else str(seed)
        results.append(dict(row_id=f"{policy}_{scope}_{r['group_id']}_{view}",group_id=r["group_id"],
           structure_id=r["structure_id"],material_id=r["material_id"],split=r["split"],view=view,decode=policy,
           sampling_seed=seed,condition=r["condition"],reference_gap=r["reference_gap"],position=r["position"],
           reference_next_type=r["reference_next_type"],phase=r["phase"],reconstruction_seed=r["reconstruction_seed"],
           token_ids=t,suffix=t[len(ids[j]):],prefix_sha256=r[view+"_prefix_sha256"],slices=body,
           terminal=reasons[j],first_eos=e,readout_status=status))
    return results,traces,first,initial

def main(stage):
    assert socket.gethostname().split(".")[0]=="compute-2" and os.environ["CUDA_VISIBLE_DEVICES"]==os.environ["P110_LEASE_UUID"]
    lock=read(M/"plan.json")
    assert protocol()==lock["protocol_sha256"]
    src=M/f"{stage}_pairs.json"
    assert sha(src)==lock["pairs"][stage]["sha256"]
    if stage=="test":assert read(M/"pilot_gate.json")["formal_go"]
    plan=read(src)
    cases=sorted(paired_cases(plan),key=lambda x:(x[0]["position"],x[0]["group_id"],x[1]))
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(9,0)
    model,g,conf=load_frozen_inputs()
    assert conf.checkpoint_sha256==lock["identity"]["checkpoint_sha256"]
    model=model.cuda()
    with np.load(Q/f"data/{stage}_logits.npz",allow_pickle=False) as a:
        prior={(r,v):z[j] for r,z in zip(a["group_id"],a["logits"],strict=True) for v,j in (("A",0),("B",2))}
    dst=D/stage/"generation"
    dst.mkdir(parents=True)
    started=time.monotonic()
    ledger=[]
    stash=[]
    anchor={}
    torch.cuda.reset_peak_memory_stats()
    for policy in ("C2","C0"):
        for seed in (None,*lock[f"{stage}_seeds"]):
            starts=time.monotonic()
            for i in range(0,len(cases),BATCH):
                spec=cases[i:i+BATCH]
                result,tr,first,cross=batch(spec,model,g,policy,seed,prior)
                for j,row in enumerate(result):
                    sk=(row["group_id"],row["view"])
                    if sk in anchor and not np.array_equal(anchor[sk],first[j]):
                        raise ValueError("A-A repeated prefix diverged across decoding paths")
                    anchor[sk]=first[j]
                label=f"{policy}_{seed or 'g'}_{i:04d}"
                path=dst/(label+".npz")
                np.savez_compressed(path,batch_index=np.array([r[0] for r in tr]),position=np.array([r[1] for r in tr]),
                   chosen_index=np.array([r[2] for r in tr]),logits=np.stack([r[3] for r in tr]),
                   legal=np.packbits(np.stack([r[4] for r in tr]),axis=1),filter=np.packbits(np.stack([r[5] for r in tr]),axis=1),
                   row_id=np.array([r["row_id"] for r in result]))
                rowfile=dst/(label+".json")
                save(rowfile,result)
                stash.extend(result)
                ledger.append(dict(path=str(path.relative_to(H)),sha256=sha(path),logits_shape=[len(tr),183],
                                   records=str(rowfile.relative_to(H)),records_sha256=sha(rowfile),max_p109_logit_error=cross))
            print(stage,policy,seed,len(stash),f"{time.monotonic()-starts:.2f}s",flush=True)
    assert len(stash)==len({r["row_id"] for r in stash})==len(plan)*2*2*(1+len(lock[f"{stage}_seeds"]))
    save(D/stage/"generated.json",stash)
    save(D/stage/"generation_receipt.json",dict(status="PASS",stage=stage,records=len(stash),wall_s=time.monotonic()-started,
         checkpoint_sha256=conf.checkpoint_sha256,c2_sha256=conf.c2_source_sha256,manifest_sha256=sha(src),
         same_prefix_repeat_bitwise=True,peak_allocated_bytes=torch.cuda.max_memory_allocated(),resources=ledger,
         raw_logits_rows=sum(x["logits_shape"][0] for x in ledger),model_training=False,teacher_forced_future_steps=0,
         seed_contract="same PCG64DXSM variate at relative suffix index; no cross-view teacher forcing"))

if __name__=="__main__":main(sys.argv[1])
