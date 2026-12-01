"""First-EOS paired sampling with exact frozen C2 masks and pre/post-filter teacher tapes."""
from collections import defaultdict
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from common36 import BOS, EOS, WINDOW, STOI, VOCAB, PLAN, CFG, constrained_logp, rng_seed, dump, csv_out, digest
from common36 import padded, prop_syms
from constraints import State
from cache33 import BlockCache
from mask30 import Masks
from policy33 import Cursor
from infer import filtered
from sample30 import package


@torch.inference_mode()
def generate(model,g,requests,mode,root,label,identity,guard,teacher_tape):
    root.mkdir(parents=True,exist_ok=False)
    if mode not in ("C0","C2") or teacher_tape and mode!="C2":
        raise ValueError("Unsupported sampling mode")
    results,meters,tapes=[],[],[]
    masks=Masks(g)
    begun=time.monotonic()
    for start in range(0,len(requests),PLAN["generation_batch"]):
        guard.validate()
        t0=time.monotonic()
        ro=requests[start:start+PLAN["generation_batch"]]
        props,syms=prop_syms([dict(target=r["condition"]["formation_energy_per_atom"],system=r["target_system"]) for r in ro],
                            model.head.weight.device)
        dev=props.device
        cache=BlockCache(model,props,syms)
        n=len(ro)
        seed=rng_seed("teacher" if label=="teacher" else "eval",start)
        rng=torch.Generator(device=dev).manual_seed(seed)
        streams=[[] for _ in ro]
        states=[Cursor(g) for _ in ro]
        reference=[State(g) for _ in ro] if mode=="C2" else None
        traces=[[] for _ in ro]
        logs=[dict(dead_step=None,changed_top_choice=0,eos_rejected_steps=[],masked_steps=0) for _ in ro]
        tensors=[]
        while True:
            active=[len(ids)<WINDOW and (not ids or ids[-1]!=EOS) for ids in streams]
            if not any(active):
                break
            if cache.requests%32==0:
                guard.validate()
            words=[[s[-1] if s else BOS] if ok else [] for s,ok in zip(streams,active)]
            logits=cache.verify(words)[:,0].float()
            if not logits.isfinite().all():
                raise ValueError("nonfinite sampling logits")
            legal=np.ones((n,len(VOCAB)),dtype=bool)
            if reference is not None:
                legal[:]=False
                for i,(on,c,s) in enumerate(zip(active,states,reference,strict=True)):
                    if not on:
                        legal[i,EOS]=True
                        continue
                    remaining=WINDOW-len(streams[i])
                    keep=sorted(masks.allowed_ids(c,remaining))
                    oracle=sorted(STOI[w] for w in s.allowed(remaining,2))
                    if keep!=oracle or not keep:
                        raise ValueError(f"C2 mask mismatch or empty: {ro[i]['sample_id']} at {len(streams[i])}")
                    legal[i,keep]=True
                    logs[i]["masked_steps"]+=1
                    if EOS not in keep:
                        logs[i]["eos_rejected_steps"].append(len(streams[i]))
                    if teacher_tape:
                        traces[i].append(dict(phase=s.phase,header=s.header,n=s.n,u=s.u,v=s.v,
                             covered=sum(1<<v for v in s.covered),edges=len(s.keys)+s.duplicates))
            L=torch.from_numpy(legal).to(dev)
            sample_logits=filtered((logits/CFG[0]).masked_fill(~L,-torch.inf),*CFG[1:])
            sample_prob=sample_logits.softmax(dim=-1)
            sample_lp=sample_prob.log()
            sample=torch.multinomial(sample_prob,1,generator=rng)
            lp=sample_lp.gather(1,sample).flatten()
            top=logits.argmax(dim=-1)
            blocked=(~L).gather(1,top[:,None]).flatten()
            if teacher_tape:
                q=constrained_logp(logits,L,PLAN["T_kd"])
                # Transfer once per step. Each tensor stores native logits, KL target and sampling logp.
                tensors.append((torch.stack((logits,q,sample_lp)).cpu().numpy(),legal,sample.flatten().tolist(),lp.tolist()))
            for i,(on,token) in enumerate(zip(active,sample.flatten().tolist(),strict=True)):
                if on:
                    streams[i].append(token)
                    logs[i]["changed_top_choice"]+=int(blocked[i])
                    if reference is not None:
                        states[i].push(token)
                        reference[i].append(VOCAB[token])
            cache.settle([int(a) for a in active])
        block=dict(id=f"{label}_{start:03d}",task="eform",train_seed=PLAN["model_seed"],requests=ro,rng=seed)
        raw=[s+[EOS]*(WINDOW-len(s)) for s in streams]
        for i,s in enumerate(streams):
            logs[i]["generated_before_padding"]=len(s)
            logs[i]["final_phase"]=reference[i].phase if reference else None
            logs[i]["n_nodes"]=reference[i].n if reference else None
            logs[i]["covered"]=len(reference[i].covered) if reference else None
        rec=list(package(block,mode,raw,logs,g,identity,label))
        for rr,q,x in zip(rec,ro,streams,strict=True):
            rr.update({k:v for k,v in q.items() if k!="sample_id"})
            rr.update(raw_generated_ids=x,request_id=q["sample_id"],decoder=mode)
        if teacher_tape:
            batch_path=root/f"teacher_prob_{start:03d}.npz"
            logits,q,sampled=np.stack([r[0] for r in tensors],axis=2)
            legal=np.stack([r[1] for r in tensors],axis=1)
            draws=np.array([r[2] for r in tensors],dtype=np.int32).T
            draw_logp=np.array([r[3] for r in tensors],dtype=np.float32).T
            length=np.array(list(map(len,streams)),dtype=np.int32)
            active_mask=np.arange(draws.shape[-1])[None,:]<length[:,None]
            if not all(draws[i,:int(l)].tolist()==s for i,(s,l) in enumerate(zip(streams,length,strict=True))):
                raise ValueError("Commit/tape token mismatch")
            temp=batch_path.with_suffix(".partial")
            with temp.open("xb") as f:
                np.savez_compressed(f,logits=logits,kd_logp=q,sample_logp=sampled,legal=legal,drawn=draws,
                                   chosen_logp=draw_logp,active=active_mask,length=length,
                                   sample_id=np.array([r["sample_id"] for r in rec]))
            temp.rename(batch_path)
            tape_sha=digest(batch_path)
            for i,rr in enumerate(rec):
                rr.update(prob_path=str(batch_path.relative_to(root)),prob_row=i,prob_sha=tape_sha,prefix_states=traces[i],
                          sampled_logp=draw_logp[i,:int(length[i])].tolist())
                tapes.append({k:rr[k] for k in ("sample_id","prob_path","prob_row","prob_sha","generated_before_padding")})
        results.extend(rec)
        dump(root/f"raw_{start:03d}.json",rec)
        meters.append(dict(start=start,requests=len(ro),wall_s=time.monotonic()-t0,
                           first_eos_tokens=sum(map(len,streams)),physical_forwards=cache.requests+cache.init_calls,
                           model_slots=cache.row_tokens,seed=seed))
        print(label,mode,start+len(ro),"/",len(requests),"forwards",cache.requests,flush=True)
    dump(root/"all_raw.json",results)
    dump(root/"generation.json",dict(n=len(results),wall_s=time.monotonic()-begun,batches=meters))
    if teacher_tape:
        csv_out(root/"probability_manifest.csv",tapes)
    return results


@torch.inference_mode()
def prefix_parity(model,g,record):
    """One complete real sequence checked against native full-model logits."""
    x,y,valid,p,s=padded([record],model.head.weight.device)
    raw=model(x,prop=p,sym=s)[0][0].float()
    cache=BlockCache(model,p,s)
    advance=[]
    state=State(g)
    for k,token in enumerate(x[0].tolist()):
        z=cache.verify([[token]])[0,0].float()
        cache.settle([1])
        keep=sorted(STOI[w] for w in state.allowed(WINDOW-k,2))
        if not keep or int(y[0,k]) not in keep:
            raise ValueError("Native replay does not support truth")
        mask=torch.zeros_like(z,dtype=torch.bool)
        mask[keep]=True
        pa=filtered((raw[k]/CFG[0]).masked_fill(~mask,-torch.inf)[None],*CFG[1:]).softmax(-1)
        pb=filtered((z/CFG[0]).masked_fill(~mask,-torch.inf)[None],*CFG[1:]).softmax(-1)
        advance.append((float((raw[k]-z).abs().max()),float((pa-pb).abs().sum()/2),
                        int(not torch.equal(pa>0,pb>0))))
        state.append(VOCAB[int(y[0,k])])
    d,tv,match=np.max(advance,axis=0)
    if d>2e-4 or tv>1e-5 or match:
        raise ValueError(f"GPU parity failed: {d}, {tv}, {match}")
    return dict(positions=len(advance),max_abs_logit=float(d),max_tv=float(tv),support_changes=int(match),
                native_full_forward=1,cache_forwards=cache.requests+cache.init_calls)
