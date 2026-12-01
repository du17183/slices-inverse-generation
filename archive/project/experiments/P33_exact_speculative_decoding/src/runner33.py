"""Exact stochastic C2 block sampling with auditable commit and timing."""
from collections import Counter
from time import perf_counter

import numpy as np
import torch

from cache33 import BlockCache
from io33 import BOS,EOS,VOCAB,WINDOW,normalize
from mask30 import Masks
from policy33 import Cursor,choose,commit,filter_native


@torch.inference_mode()
def decode(model,grammar,prop,sym,draft,variant,k,seeds,*,c0=False,strict=False,retain_trace=True):
    n=len(prop)
    start=perf_counter()
    c=BlockCache(model,prop,sym)
    m=Masks(grammar)
    cursors=[Cursor(grammar) for _ in range(n)]
    seqs=[[] for _ in range(n)]
    rng=[np.random.default_rng(x) for x in seeds]
    history=[]
    times=Counter()
    cnt=Counter()
    for _ in range(WINDOW):
        now=perf_counter()
        active=[len(s)<WINDOW and (not s or s[-1]!=EOS) for s in seqs]
        if not any(active):
            break
        proposed=[[] for _ in range(n)]
        laws=[[] for _ in range(n)]
        legal=[]
        index=[]
        queries=[]
        views=[]
        for i,key in enumerate(active):
            if not key:
                queries.append([])
                views.append([])
                continue
            rem=WINDOW-len(seqs[i])
            # Always leave one target bonus position if the draft survives.
            s=cursors[i]
            if k and not c0:
                s=s.fork()
            reserved=[]
            for j in range(min(k,rem-1)+1):
                t=perf_counter()
                a=m.allowed_ids(s,rem-j) if not c0 else ()
                times["parser_s"]+=perf_counter()-t
                if not c0 and not a:
                    # Frozen C2 emits EOS and records the failure. A legal C2 path
                    # from BOS must never need that fallback.
                    raise ValueError(f"C2 dead prefix (request {i}, slots {rem-j})")
                reserved.append(a)
                if j==min(k,rem-1):
                    break
                t=perf_counter()
                q=draft.p(s,a,variant)
                token=choose(q,rng[i])
                times["draft_s"]+=perf_counter()-t
                t=perf_counter()
                s.push(token)
                times["parser_s"]+=perf_counter()-t
                proposed[i].append(token)
                laws[i].append(q)
                if token==EOS:
                    break
            queries.append([seqs[i][-1] if seqs[i] else BOS,*proposed[i]])
            index.extend((i,j) for j,a in enumerate(reserved))
            legal.extend(reserved)
            views.append(reserved)
        times["preparation_s"]+=perf_counter()-now
        t=perf_counter()
        logits=c.verify(queries)
        idx=torch.tensor(index,dtype=torch.long,device=logits.device)
        picked=filter_native(logits[idx[:,0],idx[:,1]],legal,c0=c0)
        p=picked.to(dtype=torch.float64).cpu().numpy()
        times["target_verification_and_transfer_s"]+=perf_counter()-t
        if strict and (not np.isfinite(p).all() or np.max(np.abs(p.sum(-1)-1.))>1e-6):
            raise ValueError("Target sampler returned non-finite or unnormalized rows")
        consume=[]
        offset=0
        for i,(xs,qs,upper) in enumerate(zip(proposed,laws,views)):
            if not active[i]:
                consume.append(0)
                continue
            t=perf_counter()
            before=len(seqs[i])
            take=[]
            counts=Counter(draft=len(xs))
            for j,(v,q) in enumerate(zip(xs,qs)):
                x,passed=commit(normalize(p[offset+j]),q,v,rng[i])
                take.append(x)
                if not passed:
                    counts["rejected"]+=1
                    counts["corrected"]+=1
                    counts["discarded"]+=len(xs)-j-1
                    break
                counts["accepted"]+=1
            else:
                if not take or take[-1]!=EOS:
                    assert len(upper)==len(xs)+1
                    take.append(choose(normalize(p[offset+len(xs)]),rng[i]))
                    counts["extra"]+=1
            if not c0:
                for j,token in enumerate(take):
                    if token not in upper[j]:
                        raise ValueError("Committed token not legal under C2")
                    cursors[i].push(token)
            seqs[i].extend(take)
            consume.append(len(take))
            cnt.update(counts)
            if retain_trace:
                history.append(dict(request=i,cycle=c.requests,prefix_before=before,committed=take,proposed=xs,
                    **counts))
            offset+=len(upper)
            times["commit_s"]+=perf_counter()-t
        assert offset==len(p)
        t=perf_counter()
        c.settle(consume)
        times["kv_settle_s"]+=perf_counter()-t
    assert all(len(s)==WINDOW or s[-1]==EOS for s in seqs)
    runtime=perf_counter()-start
    length=sum(map(len,seqs))
    raw=[s+[EOS]*(WINDOW-len(s)) for s in seqs]
    d=dict(wall_s=runtime,committed=length,physical_calls=c.requests,condition_init_calls=c.init_calls,
           calculated_row_tokens=c.row_tokens,**times)
    d.update({key:cnt[key] for key in ("draft","accepted","rejected","corrected","extra","discarded")})
    d["acceptance"]=cnt["accepted"]/cnt["draft"] if cnt["draft"] else None
    return raw,history,d
