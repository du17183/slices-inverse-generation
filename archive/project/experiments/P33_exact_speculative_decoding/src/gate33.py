"""Verify the frozen target, rollback, and exact categorical law before timing."""
import argparse
from collections import Counter,defaultdict
import time

import numpy as np
from scipy.stats import chisquare
import torch

from cache33 import BlockCache
from draft33 import build,graph_key
from io33 import EXP,DATA,D,VOCAB,STOI,EOS,BOS,WINDOW,SYSTEMS,dump,normalize,read,check_frozen
from kv import KVDecoder
from mask30 import Masks
from model24 import load_m1
from policy33 import Cursor,certificate,choose,commit,filter_native
from constraints import State
from runner33 import decode


def source():
    a=EXP/"P32_mrt_graph_dbs"
    f=a/"runs/pilot/M0/outcomes.json"
    check_frozen(a,f)
    selected=sorted([r for r in read(f) if r["arm"]=="C2" and r["readout_status"]=="OK" and r["reasonable"]],
                    key=lambda r:r["candidate_id"])
    rng=np.random.default_rng(D["seed"])
    use=[selected[i] for i in sorted(rng.choice(len(selected),48,replace=False))]
    return use


def conditions(r,device):
    p=torch.tensor([[x["condition"]["formation_energy_per_atom"]] for x in r],dtype=torch.float32,device=device)
    s=torch.eye(7,device=device)[[SYSTEMS.index(x["target_system"]) for x in r]]
    return p,s


def metrics(count,expected):
    p=np.array(expected,dtype=np.float64)
    a=count/count.sum()
    if np.any(count[p==0]):
        raise AssertionError("Samples outside the target support")
    m=(a+p)/2
    def kl(s,q):
        nz=s>0
        return float(np.sum(s[nz]*np.log(s[nz]/q[nz])))
    e=p*count.sum()
    big=e>=10
    n=count[big]
    x=e[big]
    if e[(~big)&(p>0)].sum()>0:
        n=np.append(n,count[~big].sum())
        x=np.append(x,e[~big].sum())
    if len(n)>1 and x[-1]>=5:
        stat,pval=map(float,chisquare(n,x))
    else:
        stat,pval=None,None
    return dict(tv=float(.5*np.abs(a-p).sum()),kl=kl(a,p),js=.5*(kl(a,m)+kl(p,m)),
                chi2=stat,p_value=pval,max_token_error=float(np.abs(a-p).max()),observed=a.tolist())


def empirical(p,q,rng,n):
    proposed=rng.choice(len(q),p=q,size=n)
    accept=rng.random(n)<np.minimum(1.,p[proposed]/q[proposed])
    residual=np.maximum(p-q,0.)
    if not accept.all():
        proposed[~accept]=rng.choice(len(q),p=normalize(residual),size=int((~accept).sum()))
    return np.bincount(proposed,minlength=len(p))


def tiny(g):
    # Tiny SLICES tree: optional edge, legal EOS and distinct periodic labels.
    a,b,c,e=[STOI[z] for z in ("0","+oo","o+o","oo+")]
    prefix=tuple(STOI[z] for z in ("Si","0","0"))
    alphabet={prefix:[b,c]}
    for first in (b,c):
        s=prefix+(first,)
        alphabet.update({s:[EOS,a],s+(a,):[a],s+(a,a):[e,c]})
        for k in (e,c):
            alphabet[s+(a,a,k)]=[EOS]
    pos={}
    gmask=Masks(g)
    for j,(x,legal) in enumerate(alphabet.items()):
        s=Cursor(g)
        for t in x:
            s.push(t)
        assert set(legal)<=set(gmask.allowed_ids(s,8-len(x)))
        p=np.zeros(len(VOCAB)); q=p.copy()
        vals=([.28,.72],[.67,.33]) if j%2==0 else ([.6,.4],[.2,.8])
        p[legal]=vals[0] if len(legal)==2 else [1]
        q[legal]=vals[1] if len(legal)==2 else [1]
        pos[x]=p,q
    truth={}
    def exhaust(x,p):
        if x[-1]==EOS:
            truth[x]=p
        else:
            for i in np.flatnonzero(pos[x][0]):
                exhaust(x+(int(i),),p*pos[x][0][i])
    exhaust(prefix,1.)
    small={key:(np.flatnonzero(p+q),normalize(p[p+q>0]),normalize(q[p+q>0])) for key,(p,q) in pos.items()}
    rng=np.random.default_rng(D["seed"]+4)
    samples=Counter()
    ordinary=Counter()
    for _ in range(D["sequence_draws"]):
        x=prefix
        while x[-1]!=EOS:
            toks,p,q=small[x]
            x+=int(toks[choose(p,rng)]),
        ordinary[x]+=1
        x=prefix
        while x[-1]!=EOS:
            past=x
            leaf=[]
            for _ in range(4):
                tokens,p,q=small[past]
                i=choose(q,rng)
                leaf.append((tokens,p,q,i))
                past+=int(tokens[i]),
                if past[-1]==EOS:
                    break
            for tokens,p,q,i in leaf:
                token,ok=commit(p,q,i,rng)
                x+=int(tokens[token]),
                if not ok:
                    break
            else:
                if x[-1]!=EOS:
                    tokens,p,q=small[x]
                    x+=int(tokens[choose(p,rng)]),
        samples[x]+=1
    keys=sorted(truth)
    p=np.array([truth[k] for k in keys])
    assert set(samples)==set(ordinary)==set(keys)
    base=metrics(np.array([ordinary[k] for k in keys]),p)
    spec=metrics(np.array([samples[k] for k in keys]),p)
    expected_order={len(k):sum(truth[x] for x in keys if len(x)==len(k)) for k in keys}
    result=dict(n=D["sequence_draws"],enumerated=len(keys),baseline=base,speculative=spec,
                 expected_eos_positions=expected_order,terminals=[" ".join(VOCAB[i] for i in k) for k in keys],target=p.tolist())
    assert all(x["p_value"] is not None and x["p_value"]>0.0001 for x in (base,spec))
    assert spec["tv"]<.02 and base["tv"]<.02
    return result


@torch.inference_mode()
def parity(model,g,rr,device):
    p,s=conditions(rr,device)
    native=KVDecoder(model)
    raw=[[BOS,*r["token_ids"][:r["first_eos"]]] for r in rr]
    words=[r[:50+i*19] for i,r in enumerate(raw)]
    base=[]
    for i,r in enumerate(words):
        row=model(torch.tensor([r],device=device),prop=p[i:i+1],sym=s[i:i+1])[0][0].cpu()
        base.append(row)
    errors=[]
    tvs=[]
    mismatch=0
    c=BlockCache(model,p,s)
    done=[0]*len(words)
    m=Masks(g)
    cursors=[Cursor(g) for _ in rr]
    checked=0
    fallback=0
    rounds=0
    for i,r in enumerate(words):
        # Audit the frozen single-token KV path independently of the new verifier.
        row=KVDecoder(model)
        for j in (0,1,2,8,16):
            if j>=len(r): break
            for jj in range(row.index,j+1):
                v=row(torch.tensor([r[:jj+1]],device=device),prop=p[i:i+1],sym=s[i:i+1])[0][0,0].cpu()
            allowed=m.allowed_ids(cursors[i],WINDOW)
            errors.append(float((v-base[i][j]).abs().max()))
    while any(f<len(r) for f,r in zip(done,words)):
        proposed=[r[f:f+1+(rounds+i)%8] for i,(r,f) in enumerate(zip(words,done))]
        retain=[max(0,len(r)-((rounds+i)%3)) for i,r in enumerate(proposed)]
        if not any(retain):
            retain=[len(r) for r in proposed]
        before=[x.evidence() for x in cursors]
        forks=[x.fork() for x in cursors]
        # Poison unused cache slots with different token IDs, then reprocess genuine suffix.
        poisoned=[r[:h]+[(v+31)%len(VOCAB) for v in r[h:]] for r,h in zip(proposed,retain)]
        z=c.verify(poisoned)
        for i,(row,t,shell) in enumerate(zip(proposed,retain,forks)):
            masks=[]
            simple=State(g)
            for token in cursors[i].ids:
                simple.append(VOCAB[token])
            for j in range(t):
                if done[i]+j:
                    token=row[j]
                    shell.push(token)
                    simple.append(VOCAB[token])
                a=m.allowed_ids(shell,WINDOW-len(shell.ids))
                assert set(a)=={STOI[q] for q in simple.allowed(WINDOW-len(shell.ids),2)}
                masks.append(a)
            if t:
                x=z[i,:t]
                y=base[i][done[i]:done[i]+t].to(device)
                errors.append(float((x-y).abs().max()))
                u=filter_native(x,masks)
                v=filter_native(y,masks)
                mismatch+=int(((u>0)!=(v>0)).any(dim=-1).sum())
                tvs.extend((.5*(u-v).abs().sum(-1)).cpu().tolist())
                checked+=t
                fallback+=len(row)-t
            assert before[i]==cursors[i].evidence()
            cursors[i]=shell
        c.settle(retain)
        done=[k+n for k,n in zip(done,retain)]
        assert c.next==[x+1 for x in done]
        rounds+=1
    obj=dict(logits_max=max(errors),max_probability_tv=max(tvs),support_mismatches=mismatch,
             positions=checked,poisoned_discarded_positions=fallback,transactions=rounds,requests=len(rr))
    assert obj["logits_max"]<=D["max_logits_error"] and obj["max_probability_tv"]<=D["max_target_tv"] and not mismatch,obj
    return obj


@torch.inference_mode()
def high_level(model,d,device):
    seed=D["seed"]
    src=source()
    p,s=conditions(src[:2],device)
    out,trace,met=decode(model,d.g,p,s,d,"D1",4,[seed+11,seed+13],strict=True)
    assert met["rejected"] and met["accepted"] and met["extra"]
    for i,answer in enumerate(out):
        cur=Cursor(d.g)
        masks=Masks(d.g)
        for j,token in enumerate(answer):
            assert token in masks.allowed_ids(cur,WINDOW-j)
            cur.push(token)
            if token==EOS:
                assert all(w==EOS for w in answer[j:])
                break
        solo=decode(model,d.g,p[i:i+1],s[i:i+1],d,"D1",4,[seed+(11,13)[i]],strict=True)
        assert solo[0][0]==answer
    return {k:met[k] for k in ("committed","accepted","rejected","extra","physical_calls")}


@torch.inference_mode()
def predictions(model,d,src,device):
    g=d.g
    m=Masks(g)
    rng=np.random.default_rng(D["seed"])
    baseline=[]
    pp=[]
    allow_all=[]
    draw=[]
    scores=defaultdict(list)
    test=defaultdict(list)
    for n in range(0,len(src),6):
        bunch=src[n:n+6]
        p,s=conditions(bunch,device)
        seqs=[r["token_ids"][:r["first_eos"]+1] for r in bunch]
        length=max(map(len,seqs))
        block=torch.tensor([[BOS,*r[:-1],*[EOS]*(length-len(r))] for r in seqs],device=device)
        z=model(block,prop=p,sym=s)[0].cpu()
        for j,r in enumerate(bunch):
            state=Cursor(g)
            seen=set()
            local_avg=defaultdict(list)
            for at,t in enumerate(seqs[j]):
                legal=m.allowed_ids(state,WINDOW-at)
                assert t in legal
                phase=state.phase
                cats=[phase]
                if state.ready(2): cats.append("eos_legal")
                if state.n and len(state.covered)==state.n-1 and phase!="atoms":
                    cats.append("nearly_closed")
                if phase=="second": cats.append("pending_endpoint")
                if phase=="image": cats.append("pending_periodic")
                every=at%2==0 or t==EOS or at<10
                want=every or any(c not in seen for c in cats)
                if want:
                    raw=z[j,at]
                    p0=normalize(filter_native(raw,[legal])[0].numpy())
                    qdata={key:d.p(state,legal,key) for key in ("D0","D1")}
                    for key,q in qdata.items():
                        if not every:
                            continue
                        local_avg[key].append(float(np.minimum(p0,q).sum()))
                    for cat in cats:
                        if cat in seen:
                            continue
                        seen.add(cat)
                        if len(test[cat])>=4:
                            continue
                        masks=np.zeros(len(VOCAB),dtype=bool)
                        masks[list(legal)]=True
                        out={}
                        for key,q in qdata.items():
                            overlap,err=certificate(p0,q)
                            assert err<1e-13 and not q[~masks].any()
                            e=metrics(empirical(p0,q,rng,D["single_draws"]),p0)
                            assert e["p_value"] is None or e["p_value"]>D["single_mc_max_corrected_p"]/60
                            out[key]=dict(**e,theoretical_accept=float(overlap),exact_law_error=float(err))
                        test[cat].append(len(baseline))
                        baseline.append(dict(case_id=len(baseline),sample_id=r["sample_id"],mask_ids=legal,
                            category=cat,position=at,state=state.evidence(),verification=out))
                        pp.append(p0)
                        allow_all.append(masks)
                        draw.append(raw.numpy())
                state.push(t)
            for a,values in local_avg.items():
                scores[a].append(float(np.mean(values)))
    assert all(k in test for k in ("header","atoms","edge","second","image","eos_legal","nearly_closed"))
    spot=np.array([np.asarray(v) for v in scores.values()])
    rng=np.random.default_rng(D["seed"]+9)
    sel=rng.integers(0,spot.shape[1],size=(4000,spot.shape[1]))
    paired=(spot[1]-spot[0])[sel].mean(1)
    info={a:dict(mean_overlap=float(np.mean(vals)),request_means=vals) for a,vals in scores.items()}
    pick=max(info,key=lambda v:info[v]["mean_overlap"])
    np.savez_compressed(DATA/"prefix_reference.npz",logits=np.array(draw),mask=np.asarray(allow_all),target=np.asarray(pp))
    dump(DATA/"prefix_reference.json",baseline)
    return dict(n_cases=len(baseline),n_requests=len(src),charts={k:len(v) for k,v in test.items()},
                drafter=info,selected=pick,paired_ci=np.quantile(paired,[.025,.975]).tolist())


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.monotonic()
    d,ident=build()
    dump(DATA/"draft_receipt.json",ident)
    print("Training-only Draft tables",ident,flush=True)
    m,model_identity=load_m1("eform",D["checkpoint_seed"])
    m.eval()
    r=source()
    q=parity(m,d.g,r[:4],"cpu")
    print("CPU causal/cache parity",q,flush=True)
    unit=high_level(m,d,"cpu")
    print("CPU sampler rollback",unit,flush=True)
    seq=tiny(d.g)
    print("CPU tiny grammar sequence gate",seq["speculative"]["tv"],flush=True)
    p=predictions(m,d,r,"cpu")
    print("CPU frozen C2 output overlap",p["selected"],[x["mean_overlap"] for x in p["drafter"].values()],flush=True)
    assert len(p["drafter"])==2
    dump(DATA/"cpu_gate.json",dict(passed=True,resources_admitted=p["drafter"][p["selected"]]["mean_overlap"]>=D["cpu_acceptance_min"],
         rollback=q,sampler=unit,sequence=seq,target=p,model=model_identity,wall_s=time.monotonic()-start))


if __name__=="__main__":
    main()
