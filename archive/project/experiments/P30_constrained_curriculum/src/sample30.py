"""Frozen decoder settings with instrumented exact C2 mask and batching variants."""
from collections import Counter
import time

import torch

import generate as p16
from constraints import State
from io30 import EOS, WINDOW
from mask30 import Masks, Prefix
from policies import allowed
from readout28 import decode_completion


@torch.inference_mode()
def decode(model, grammar, rows, seed, arm, fast=True, fused=True):
    p16.p15.set_seed(seed)
    start = time.perf_counter()
    x, props, sym = p16.p15.inputs(rows, grammar)
    n = len(rows)
    opt = Masks(grammar) if arm=="C2" and fast else None
    states = [(Prefix if opt else State)(grammar) for _ in range(n)] if arm!="C0" else []
    logs = [dict(changed_top_choice=0,eos_rejected_steps=[],dead_step=None,masked_steps=0,
                 raw_argmax_element_at_cap_steps=0) for _ in rows]
    blank = torch.zeros((n,len(grammar.stoi)),dtype=torch.bool)
    full = torch.ones_like(blank)
    eos_tensor = torch.tensor([EOS])
    checks=mask_ns=state_ns=0
    for step in range(WINDOW):
        logits=model(x,prop=props,sym=sym)[0][:,-1,:]/p16.PLAN["t"]
        if states:
            t=time.perf_counter_ns()
            mask=blank.clone()
            active=[]
            for i,(s,r) in enumerate(zip(states,logs)):
                if r["dead_step"] is not None:
                    allow=(EOS,)
                else:
                    if s.phase!="ended":
                        checks+=1
                    if opt:
                        allow=opt.allowed_ids(s,WINDOW-step)
                    else:
                        words=allowed(s,WINDOW-step,arm)
                        allow=None if words is None else tuple(grammar.stoi[w] for w in words)
                    if allow==():
                        r["dead_step"]=step
                        allow=(EOS,)
                if allow is None:
                    continue
                mask[i]=full[i]
                mask[i,eos_tensor if allow==(EOS,) else list(allow)]=False
                if s.phase!="ended" and r["dead_step"] is None:
                    active.append(i)
                    r["masked_steps"]+=1
                    if EOS not in allow:
                        r["eos_rejected_steps"].append(step)
            mask_ns+=time.perf_counter_ns()-t
            mask=mask.to(x.device)
            top=logits.argmax(dim=1)
            blocked=mask.gather(1,top[:,None]).flatten()
            logits=logits.masked_fill(mask,float("-inf"))
        prob=torch.softmax(p16.p15.filtered(logits,p16.PLAN["k"],p16.PLAN["p"]),dim=-1)
        new=torch.multinomial(prob,1)
        if states:
            if fused:
                words,best,changed=torch.stack((new[:,0],top,blocked.to(top.dtype))).tolist()
            else:
                words,best,changed=new[:,0].tolist(),top.tolist(),blocked.tolist()
            t=time.perf_counter_ns()
            for i in active:
                r,s=logs[i],states[i]
                r["changed_top_choice"]+=int(changed[i])
                r["raw_argmax_element_at_cap_steps"]+=int(
                    s.phase=="atoms" and s.n>=len(grammar.indices) and grammar.itos[best[i]] in grammar.elements)
            for idx,s in zip(words,states):
                s.append(grammar.itos[idx])
            state_ns+=time.perf_counter_ns()-t
        x=torch.cat((x,new),dim=1)
    raw=x[:,1:].tolist()
    for words,record in zip(raw,logs):
        state=State(grammar)
        for i in words:
            state.append(grammar.itos[i])
        record.update(final_phase=state.phase,n_nodes=state.n,covered=len(state.covered),duplicates=state.duplicates,
                      first_unaddressable_node=state.n>len(grammar.indices))
    result=dict(wall_s=time.perf_counter()-start,requests=n,physical_steps=WINDOW,
                calculated_row_tokens=WINDOW*n,checks=checks,mask_cpu_s=mask_ns/1e9,update_cpu_s=state_ns/1e9,
                cache_hits=opt.hits if opt else 0,interval_reuse=opt.saved_intervals if opt else 0)
    return raw,logs,result


def package(block,arm,raw,logs,grammar,checkpoint,prefix):
    for condition,ids,rec in zip(block["requests"],raw,logs,strict=True):
        r=p16.p15.readout(condition,grammar.itos,ids,arm,rec,block["rng"])
        body,first,status=decode_completion(ids)
        assert first==r["first_eos"]
        # Re-evaluate readiness at the sampled first EOS on the actual prefix.
        prior=State(grammar)
        for idx in ids[:first]:
            prior.append(grammar.itos[idx])
        ended=first is not None and prior.ready(2)
        r.update(slices=body or "",sample_id=f"{prefix}:{arm}:{condition['candidate_id']:03d}",
                 block=block["id"],task=block["task"],train_seed=block["train_seed"],weight_sha=checkpoint,
                 readout_status=status,eos_prefix_legal=ended,
                 early_eos_uncovered=first is not None and (prior.phase!="edge" or len(prior.covered)<prior.n),
                 first_eos_nodes=prior.n,first_eos_covered=len(prior.covered),decode_this=True)
        yield r
