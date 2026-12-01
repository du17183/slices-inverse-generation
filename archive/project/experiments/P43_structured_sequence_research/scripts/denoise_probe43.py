"""CPU frequency-model recovery tested on an identical held-out corruption mixture."""
from functools import lru_cache
from math import log
from time import monotonic
import bisect

from common43 import *
from event43 import G,VOCAB,BOS,EOS,read_events
from corrupt43 import trace_path
from predict43 import Counts

METHODS=("D0","D1","D2","D3","D4","D5")
VERSIONS=("D1","D2","D3","D4","D5")
SUPPORT=tuple(v for v in sorted(VOCAB) if v not in (BOS,EOS))
INV={v:i for i,v in enumerate(SUPPORT)}


def rough(tok):
    if tok==-1:return "NONE"
    w=VOCAB[tok]
    if tok==BOS:return "BOS"
    if tok==EOS:return "EOS"
    if w in G.elements:return "ATOM"
    if w in G.indices:return "INDEX"
    if w in G.labels:return "PERIOD"
    return "HEADER"


def visible_context(ids,hide,d0=False,full_left=False):
    absent=set(hide)
    pos=[i for i in range(len(ids)) if i not in absent]
    for k in hide:
        i=bisect.bisect_left(pos,k)
        l=pos[i-1] if not full_left else k-1
        l2=pos[i-2] if i>=2 else -1
        if full_left:l2=max(-1,k-2)
        r=pos[i] if i<len(pos) and not d0 else -1
        r2=pos[i+1] if i+1<len(pos) and not d0 else -1
        ri=ids[r] if r>=0 else -1
        li=ids[l]
        a=(rough(li),rough(ri),min(3,k-l),min(3,r-k) if r>=0 else 0)
        b=(a,li,ri)
        c=(b,ids[l2] if l2>=0 else -1,ids[r2] if r2>=0 else -1)
        yield a,b,c


def chunks(split):
    for a,b in zip(stream(splitpath(split)),stream(trace_path(split)),strict=True):
        assert a["group"]==b["group"]
        yield a,b


def fit(chosen):
    models={m:Counts(len(SUPPORT)) for m in METHODS}
    for a,b in chunks("B_external_train"):
        if a["group"] not in chosen:continue
        arm={r["method"]:r for r in b["arms"]}
        for method in METHODS:
            src=arm["D1" if method=="D0" else method]
            p=src["positions"]
            y=src["targets"]
            for ctx,t in zip(visible_context(a["ids"],p,d0=method=="D0",full_left=method=="D0"),y,strict=True):
                models[method].add(ctx,t)
    assert len({sum(m.total.values()) for m in models.values()})==1
    return models


def make_predictor(model):
    @lru_cache(maxsize=18000)
    def pred(key):
        p=model.probabilities(key,SUPPORT)
        return p,SUPPORT[int(np.argmax(p))]
    return pred


def evaluate(rows,models,split):
    winners={m:make_predictor(c) for m,c in models.items()}
    results=[]
    for a,b in rows:
        group=a["group"]
        for record in b["arms"]:
            c=record["method"]
            h=record["positions"]
            z=record["targets"]
            edge=record["edge_spans"]
            cx=list(visible_context(a["ids"],h))
            causal=list(visible_context(a["ids"],h,d0=True))
            for m in METHODS:
                ans=[]
                nll=0.
                exact=0
                cache=winners[m]
                for key,y in zip(causal if m=="D0" else cx,z,strict=True):
                    pred,win=cache(key)
                    ans.append(win)
                    nll-=log(pred[INV[y]])
                    exact+=win==y
                positions=dict(zip(h,ans,strict=True))
                truth={k:v for k,v in zip(h,z,strict=True)}
                n_edge=sum(all(positions[i]==truth[i] for i in range(lo,hi)) for lo,hi in edge)
                if exact==len(h):
                    parse=1
                else:
                    restored=a["ids"].copy()
                    for i,p in positions.items():restored[i]=p
                    try: read_events(restored)
                    except ValueError: parse=0
                    else: parse=1
                results.append(dict(split=split,group=group,eval_mask=c,train_mask=m,targets=len(h),token_nll=nll/len(h),
                       token_acc=exact/len(h),complete_edge_slots=len(edge),edges_exact=n_edge,
                       full_record_exact=int(exact==len(h)),restored_C2_lexical=parse))
    return results


def ratio_by_group(vs,groups, num,den):
    ix={g:j for j,g in enumerate(groups)}
    a=np.zeros(len(groups));b=np.zeros(len(groups))
    for r in vs:
        j=ix[r["group"]];a[j]+=r[num];b[j]+=r[den]
    count=b>0
    return grouped_sample(np.where(count,a/np.maximum(1,b),np.nan))


def summarize(r,groups):
    subject={}
    matrix=[]
    for method in METHODS:
        grouped={}
        for row in r:
            if row["train_mask"]==method:grouped.setdefault(row["group"],[]).append(row)
        main=[e for z in grouped.values() for e in z]
        nll=np.array([np.mean([z["token_nll"] for z in grouped[g]]) for g in groups])
        acc=np.array([np.mean([z["token_acc"] for z in grouped[g]]) for g in groups])
        exact=np.array([np.mean([z["full_record_exact"] for z in grouped[g]]) for g in groups])
        lex=np.array([np.mean([z["restored_C2_lexical"] for z in grouped[g]]) for g in groups])
        edge=[]
        for g in groups:
            candidates=grouped[g]
            e=sum(x["complete_edge_slots"] for x in candidates)
            edge.append(sum(x["edges_exact"] for x in candidates)/e if e else np.nan)
        subject[method]=dict(nll=nll,accuracy=acc,full_exact=exact,parse=lex,edge_exact=np.asarray(edge))
        for mask in VERSIONS:
            selected=[r for r in main if r["eval_mask"]==mask]
            matrix.append(dict(train_mask=method,eval_mask=mask,n=len(selected),token_nll=grouped_sample([x["token_nll"] for x in selected]),
                               token_accuracy=grouped_sample([x["token_acc"] for x in selected]),
                               edge_exact=ratio_by_group(selected,groups,"edges_exact","complete_edge_slots")))
    metrics={m:{k:grouped_sample(v) for k,v in q.items()} for m,q in subject.items()}
    effects={m:{key:grouped_sample(subject[m][key]-subject["D2"][key]) for key in subject[m]}
             for m in ("D3","D4","D5")}
    return dict(metrics=metrics,matrix=matrix,relative_to_D2=effects)


def main():
    begin=monotonic()
    chosen=set(data(M/"probe_train_ids.json"))
    assert len(chosen)==8192
    models=fit(chosen)
    all_=[]
    out={}
    for split in ("B_external_validation","A_val"):
        res=evaluate(chunks(split),models,split)
        groups=sorted({r["group"] for r in res})
        assert len(res)==len(groups)*len(VERSIONS)*len(METHODS)
        out[split]=summarize(res,groups)
        all_+=res
        print(split,{k:(v["nll"],v["edge_exact"]) for k,v in out[split]["relative_to_D2"].items()},flush=True)
    tab(M/"denoise_probe_rows.csv",all_)
    write(M/"denoise_probe.json",dict(data=out,fit_groups=len(chosen),masked_targets_per_arm=sum(models["D1"].total.values()),
                   context_counts={m:c.parameters() for m,c in models.items()},seconds=monotonic()-begin))


if __name__=="__main__":main()
