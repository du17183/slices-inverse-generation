"""Fixed-C2 incremental generation and audited C0 rollout probabilities."""
from collections import Counter
from time import monotonic

import numpy as np
import torch
from constraints import Grammar
from mask30 import Masks
from cache33 import BlockCache
from policy33 import Cursor
from infer import filtered
from io34 import EOS,BOS,VOCAB,STOI,SYSTEMS,WINDOW,dump

def make_conditions(rows,device):
    prop=torch.tensor([[r["condition"]["formation_energy_per_atom"]] for r in rows],dtype=torch.float32,device=device)
    sym=torch.eye(7,device=device)[[SYSTEMS.index(r["target_system"]) for r in rows]]
    return prop,sym

def verify_prefix(g,ids,reference=False):
    from constraints import State
    state=Cursor(g)
    masks=Masks(g)
    other=State(g) if reference else None
    for k,token in enumerate(ids):
        valid=masks.allowed_ids(state,WINDOW-k)
        if other is not None:
            assert set(valid)=={STOI[w] for w in other.allowed(WINDOW-k,2)}
            other.append(VOCAB[token])
        if token not in valid or token==EOS:
            raise ValueError(f"Illegal/terminal restart at {k}: {VOCAB[token]}")
        state.push(token)
    return state

@torch.inference_mode()
def decode(model,grammar,rows,seed,mode,prefix=None, *, trunc=True,logps=False):
    if mode!="C0" and (not trunc or logps):
        raise ValueError("This pilot trains only the coherent full-support C0 policy")
    begin=monotonic()
    r=rows
    n=len(r)
    prop,sym=make_conditions(r,model.head.weight.device)
    cache=BlockCache(model,prop,sym)
    pr=[list(s) for s in (prefix if prefix is not None else [[] for _ in r])]
    sequences=[s.copy() for s in pr]
    masks=Masks(grammar)
    states=[verify_prefix(grammar,s) for s in pr] if mode=="C2" else None
    logs=[dict(dead_step=None,changed_top_choice=None,eos_rejected_steps=[],masked_steps=0) for _ in r]
    collected=[[] for _ in r]
    rnd=torch.Generator(device=prop.device).manual_seed(seed)
    arrays=[[BOS,*s[:-1]] if s else [] for s in pr]
    for j in range(0,max(map(len,arrays)),8):
        chunk=[s[j:j+8] for s in arrays]
        cache.verify(chunk)
        cache.settle(list(map(len,chunk)))
    prefill_slots=cache.row_tokens
    prefill_calls=cache.requests
    prep=monotonic()-begin
    cpu_mask=0.
    for _ in range(WINDOW):
        active=[len(s)<WINDOW and (not s or s[-1]!=EOS) for s in sequences]
        if not any(active):
            break
        words=[[s[-1] if s else BOS] if a else [] for s,a in zip(sequences,active)]
        v=cache.verify(words)[:,0,:]/.9
        if states is not None:
            t=monotonic()
            m=np.ones((n,len(VOCAB)),dtype=bool)
            for i,(state,a) in enumerate(zip(states,active)):
                if a:
                    keep=masks.allowed_ids(state,WINDOW-len(state.ids))
                    if not keep:
                        raise RuntimeError("Reachable empty C2 mask")
                    logs[i]["masked_steps"]+=1
                    if EOS not in keep:
                        logs[i]["eos_rejected_steps"].append(len(state.ids))
                else:
                    keep=(EOS,)
                m[i,list(keep)]=False
            cpu_mask+=monotonic()-t
            v=v.masked_fill(torch.from_numpy(m).to(v.device),-torch.inf)
        if trunc:
            v=filtered(v,50,.9)
        p=v.softmax(-1)
        sample=torch.multinomial(p,1,generator=rnd)
        if logps:
            lp=v.log_softmax(-1).gather(1,sample)
            w,l=torch.cat((sample.float(),lp),dim=1).tolist(),None
        else:
            w=sample.tolist()
        for i,x in enumerate(w):
            if not active[i]:
                continue
            token=int(x[0])
            sequences[i].append(token)
            if states is not None:
                states[i].push(token)
            if logps:
                collected[i].append(x[1])
        cache.settle([int(a) for a in active])
    assert all(len(s)==WINDOW or s[-1]==EOS for s in sequences)
    for i,s in enumerate(sequences):
        if states is not None:
            st=states[i]
            logs[i].update(n_nodes=st.n,covered=len(st.covered),duplicates=st.duplicates,
                           final_phase=st.phase,first_unaddressable_node=st.n>len(grammar.indices))
        else:
            logs[i].update(n_nodes=None,covered=None,duplicates=None,final_phase=None,first_unaddressable_node=None)
    metric=dict(requests=n,forward_calls=cache.requests,init_calls=cache.init_calls,prefill_calls=prefill_calls,
                prefill_slots=prefill_slots,padded_model_slots=cache.row_tokens,sampled_tokens=sum(len(s)-len(x) for s,x in zip(sequences,pr)),
                committed_tokens=sum(map(len,sequences)),prefix_tokens=sum(map(len,pr)),wall_s=monotonic()-begin,
                mask_s=cpu_mask,prepare_s=prep)
    z=[s+[EOS]*(WINDOW-len(s)) for s in sequences]
    return z,logs,collected,metric

def generated(model,g,pipeline,out,rows,seed,mode,identity,code,*,prefix=None,trunc=True,logps=False):
    from sample30 import package
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    batch,log,lp,t=decode(model,g,rows,seed,mode,prefix,trunc=trunc,logps=logps)
    block=dict(id=code,rng=seed,task="eform",train_seed=42,requests=rows)
    r=list(package(block,mode,batch,log,g,identity,code))
    for i,record in enumerate(r):
        record.update({k:v for k,v in rows[i].items() if k not in record})
        record.update(prefix_input=(prefix[i] if prefix else []),old_token_logp=(lp[i] if logps else None))
        pipeline.send(out/"evaluation",record)
    dump(out/"raw.json",r)
    dump(out/"generation.json",t)
    return t
