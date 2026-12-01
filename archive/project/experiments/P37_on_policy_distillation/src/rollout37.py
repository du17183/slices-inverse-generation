"""Native C0 sampling, first-violation stopping, and fixed-C2 evaluation."""
from collections import Counter
import time

import numpy as np
import torch

from common37 import STOI,VOCAB,WINDOW,BOS,EOS,PLAN,prop_syms,seed37
from cache33 import BlockCache
from constraints import State
from mask30 import Masks
from policy33 import Cursor
from infer import filtered


class Scan:
    def __init__(self,grammar,oracle=True):
        self.native=State(grammar)
        self.fast=Cursor(grammar) if oracle else None
        self.masks=Masks(grammar) if oracle else None
        self.first=None
        self.empty=None
        self.ended=False

    def legal(self,t):
        if self.first is not None or self.ended or self.empty is not None:
            return None
        valid=sorted(STOI[s] for s in self.native.allowed(WINDOW-t,2))
        if self.fast is not None and sorted(self.masks.allowed_ids(self.fast,WINDOW-t))!=valid:
            raise ValueError("Frozen incremental and native C2 disagree")
        if not valid:
            self.empty=t
        return valid

    def record(self):
        a=self.native
        return dict(phase=a.phase,header=a.header,n=a.n,u=a.u,v=a.v,
                    covered=sum(1<<v for v in a.covered),edges=len(a.keys)+a.duplicates)

    def action(self,t,idx,allow):
        if not allow:
            return
        word=VOCAB[idx]
        if idx not in allow:
            a=self.native
            if idx==EOS:
                kind="EOS_IN_PARTIAL_EDGE" if a.phase in ("second","image") else "EARLY_EOS"
            elif a.phase=="image":
                kind="WRONG_PERIODIC_TOKEN_OR_BUDGET"
            elif word in a.g.indices and int(word)>=a.n:
                kind="NODE_OUT_OF_RANGE"
            elif a.phase in ("second","image"):
                kind="WRONG_EDGE_ROLE_OR_BUDGET"
            else:
                kind="VOCABULARY_PHASE_OR_BUDGET"
            self.first=dict(position=t,token_id=idx,token=word,reason=kind,
                            legal_teacher_exists=True,prefix=self.record())
            return
        self.native.append(word)
        if self.fast is not None:
            self.fast.push(idx)
        self.ended=idx==EOS


@torch.inference_mode()
def rollout(model,g,rows,seed,mode,guard,truncate=False):
    if truncate and mode!="C0":
        raise ValueError("Training uses unmasked C0 only")
    if mode not in ("C0","C2"):
        raise ValueError("Unknown model sampling mode")
    t0=time.monotonic()
    device=model.head.weight.device
    p,s=prop_syms(rows,device)
    cache=BlockCache(model,p,s)
    rng=torch.Generator(device=device).manual_seed(seed)
    n=len(rows)
    scans=[Scan(g) for _ in rows]
    ys=[[] for _ in rows]
    masks=[[] for _ in rows]
    states=[[] for _ in rows]
    captured=[]
    counts=Counter()
    parser_s=0.
    for t in range(WINDOW):
        if t%32==0:
            guard.validate()
        active=[not y or y[-1]!=EOS for y in ys]
        if truncate:
            active=[a and x.first is None and x.empty is None for a,x in zip(active,scans)]
        if not any(active):
            break
        start=time.monotonic()
        allow=[sc.legal(t) if on else None for sc,on in zip(scans,active)]
        if mode=="C2" and any(on and not k for on,k in zip(active,allow)):
            raise ValueError("C2 empty legal set or illegal continuation")
        if truncate:
            active=[on and bool(k) for on,k in zip(active,allow)]
            if not any(active):
                break
        parser_s+=time.monotonic()-start
        z=cache.verify([[seq[-1] if seq else BOS] if a else [] for seq,a in zip(ys,active)])[:,0].float()
        gm=np.zeros((n,len(VOCAB)),dtype=bool)
        for i,k in enumerate(allow):
            if k:
                gm[i,k]=True
        legal=torch.from_numpy(gm).to(device)
        vals=z/PLAN["sampling_temperature"]
        if mode=="C2":
            mask=legal.clone()
            mask[torch.tensor([not a for a in active],device=device),EOS]=True
            vals=vals.masked_fill(~mask,-torch.inf)
        roll=filtered(vals,PLAN["sampling_top_k"],PLAN["sampling_top_p"]).softmax(-1)
        sample=torch.multinomial(roll,1,generator=rng).flatten()
        lp=roll.gather(1,sample[:,None]).flatten().log()
        raw_illegal=(z.softmax(-1)*~legal).sum(-1)
        best=z.argmax(-1)
        captured.append(torch.cat((z,lp[:,None],raw_illegal[:,None],best.float()[:,None],sample.float()[:,None]),dim=1).cpu().numpy())
        start=time.monotonic()
        for i,(value,on,k) in enumerate(zip(captured[-1],active,allow,strict=True)):
            if not on:
                continue
            token=int(value[-1])
            if k:
                if len(ys[i])!=len(masks[i]):
                    raise ValueError("prefix tape re-entered after failure")
                masks[i].append(gm[i])
                states[i].append(scans[i].record())
                counts["raw_argmax_blocked"]+=int(int(value[-2]) not in k)
                scans[i].action(t,token,k)
            ys[i].append(token)
        parser_s+=time.monotonic()-start
        cache.settle(list(map(int,active)))
    z_and_lps=np.stack(captured,axis=1)
    out=[]
    for i,(row,seq,scan) in enumerate(zip(rows,ys,scans,strict=True)):
        length=len(masks[i])
        out.append(dict(**row,ids=seq,first_violation=scan.first,empty_at=scan.empty,legal_eos=scan.ended,
                        valid_length=length,states=states[i],legal=np.asarray(masks[i],dtype=bool).reshape(-1,len(VOCAB)),
                        student_logits=z_and_lps[i,:length,:len(VOCAB)],
                        student_sample_logp=z_and_lps[i,:length,-4],raw_illegal=z_and_lps[i,:length,-3],
                        sampled_before_padding=len(seq)))
    return out,dict(seconds=time.monotonic()-t0,parser_seconds=parser_s,cache_forwards=cache.requests+cache.init_calls,
                    model_slots=cache.row_tokens,requests=n,raw_argmax_blocked=counts["raw_argmax_blocked"])
