"""CPU conditional-count probe and frozen-logit factorization controls."""
from collections import defaultdict
from math import log
from time import monotonic

from scipy.special import logsumexp

from common43 import *
from event43 import BOS,EOS,G,VOCAB
from mask30 import Prefix,Masks


class Counts:
    """A fixed three-level Dirichlet backoff over a shared vocabulary."""
    def __init__(self,n):
        self.n=n
        self.values=[defaultdict(Counter) for _ in range(3)]
        self.total=Counter()

    def add(self,keys,target):
        self.total[target]+=1
        for table,key in zip(self.values,keys,strict=True): table[key][target]+=1

    def probabilities(self,keys,support):
        support=tuple(support)
        if len(support)==1:return np.ones(1)
        p=np.asarray([self.total[x]+.5 for x in support],dtype=float)
        p/=p.sum()
        for tables, key, weight in zip(self.values,keys,(4.,7.,12.),strict=True):
            counts=tables.get(key)
            if not counts:continue
            z=np.fromiter((counts[x] for x in support),dtype=float,count=len(support))
            p=(z+weight*p)/(z.sum()+weight)
        return p

    def parameters(self):
        return dict(contexts=[len(t) for t in self.values],nonzero_counts=[sum(len(c) for c in t.values()) for t in self.values])


def cpu_select():
    rows=csvrows(M/"event_manifest.csv")
    ids=[r["group"] for r in rows if r["split"]=="B_external_train"]
    assert len(ids)==21680
    chosen=sorted(ids,key=lambda r:seed("probe",r))[:8192]
    write(M/"probe_train_ids.json",chosen)
    return set(chosen)


def before_type(st,token):
    w=VOCAB[int(token)]
    if w=="<":return 3
    if w in G.elements:return 1
    if w in G.indices:return 2
    return 0


def contexts(st, prev, suffix, pos, saved_edges):
    phase=st.phase
    prior=prev[-1] if prev else "start"
    c0=(phase,prior)
    remain=415-pos+1
    c1=(c0,st.n//4,(st.n-st.coverage_bits.bit_count())//3,min(7,pos//55),
           min(5,saved_edges//max(1,st.n)),remain<=20)
    tail=tuple(suffix[-2:])
    c2=(c1,prev[-2] if len(prev)>1 else "start", tail, st.u if phase=="image" else None)
    return c0,c1,c2


def iter_sample(rec,mask=None):
    st=Prefix(G)
    raw_edges=0
    prev=[]
    suffix=[BOS]
    for event in rec["events"]:
        ty=event[1]
        for offset,t in enumerate(event[4]):
            pos=event[2]+offset
            pv=contexts(st,prev,suffix,pos,raw_edges)
            legal=mask.allowed_ids(st,415-pos+1) if mask else None
            if mask and t not in legal:raise AssertionError((rec["group"],ty,pos,t))
            yield st, event, offset, t, pv, legal
            st.append(VOCAB[t])
            suffix.append(t)
        prev.append(ty)
        raw_edges+=ty=="EDGE"


def fit(keep):
    flat=Counts(183);types=Counts(4)
    for r in stream(splitpath("B_external_train")):
        if r["group"] not in keep:continue
        for st,event,offset,t,pv,_ in iter_sample(r):
            flat.add(pv,t)
            if offset==0:types.add(pv,TYPES.index(event[1]))
    assert sum(types.total.values())>0
    return flat,types


def assessment(rec,flat,types,masks):
    scores=defaultdict(float)
    event_ok=baseline_ok=payload_ok=True
    total_payload=0
    errors_type=Counter()
    counts_type=Counter()
    max_equal=0.
    for st,e,off,t,pv,legal in iter_sample(rec,masks):
        p=flat.probabilities(pv,legal)
        ii=legal.index(t)
        guess=int(np.argmax(p))
        scores["token_total"]+=1
        scores["token_accuracy"]+=guess==ii
        scores["token_nll"]+=-log(p[ii])
        final=off==len(e[4])-1
        if off==0:
            tag=TYPES.index(e[1])
            cat=np.asarray([before_type(st,k) for k in legal])
            assert cat[ii]==tag
            ax=sorted(set(cat))
            count=np.bincount(cat,weights=p,minlength=4)
            r=types.probabilities(pv,ax)
            a=np.zeros(4);a[ax]=r
            mode0=int(count.argmax());mode1=int(a.argmax())
            chosen=np.flatnonzero(cat==tag)
            payload_guess=chosen[p[chosen].argmax()]
            p1=p*a[cat]/count[cat]
            ratio=np.log(a[cat]/count[cat])
            alt=np.exp(np.log(p)+ratio-logsumexp(np.log(p)+ratio))
            max_equal=max(max_equal,float(np.max(abs(p1-alt))))
            scores["base_type_correct"]+=mode0==tag
            scores["hier_type_correct"]+=mode1==tag
            scores["base_type_nll"]+=-log(count[tag])
            scores["hier_type_nll"]+=-log(a[tag])
            scores["hier_nll_first"]+=-log(p1[ii])
            scores["flat_nll_first"]+=-log(p[ii])
            scores["marginal_type_accuracy"]+=cat[guess]==tag
            counts_type[e[1]]+=1
            errors_type[e[1]]+=mode1!=tag
            event_ok=mode1==tag and payload_guess==ii
            baseline_ok=guess==ii
            payload_ok=payload_guess==ii
        else:
            event_ok &= guess==ii
            baseline_ok &= guess==ii
            payload_ok &= guess==ii
        if final:
            scores["events_total"]+=1
            scores["base_event_exact"]+=baseline_ok
            scores["hier_event_exact"]+=event_ok
            scores["payload_exact_given_type"]+=payload_ok
            if e[1]=="EDGE":
                scores["edges_total"]+=1
                scores["base_edge_exact"]+=baseline_ok
                scores["hier_edge_exact"]+=event_ok
    n=scores["events_total"]
    nt=scores["token_total"]
    e=scores["edges_total"]
    row=dict(group=rec["group"],events=int(n),tokens=int(nt),type_counts=counts_type,type_errors=errors_type,max_flat_reweight_parity=max_equal,
             sequence_exact_flat=int(scores["base_event_exact"]==n),sequence_exact_event=int(scores["hier_event_exact"]==n))
    for k in ("base_type_correct","hier_type_correct","base_type_nll","hier_type_nll","hier_nll_first","flat_nll_first",
              "base_event_exact","hier_event_exact","payload_exact_given_type","marginal_type_accuracy"):
        row[k]=scores[k]/n
    for k in ("token_accuracy","token_nll"):row[k]=scores[k]/nt
    for k in ("base_edge_exact","hier_edge_exact"):row[k]=scores[k]/e
    row["delta_nll"]=row["hier_type_nll"]-row["base_type_nll"]
    row["delta_exact"]=row["hier_event_exact"]-row["base_event_exact"]
    return row


def archive_checkpoint():
    teacher=next(z for z in data(P40/"data/teacher_probe_receipt.json") if z["kind"]=="raw")
    existing={r["group"]:r for r in stream(splitpath("A_val"))}
    results=[]
    for b in teacher["batches"]:
        p=P40/b["path"]; assert sha(p)==b["sha256"]
        with np.load(p,allow_pickle=False) as arc:
            z=arc["logits"][0]; t=arc["target_ids"]; ll=arc["lengths"]
        for i,r in enumerate(b["rows"]):
            rec=existing[r["group"]]
            scores=Counter()
            mx=0.
            for st,evt,off,tid,_,ok in iter_sample(rec,Masks(G)):
                pos=evt[2]+off-1
                assert pos<ll[i] and t[i,pos]==tid
                ix=ok.index(tid)
                logits=z[i,pos,list(ok)].astype(float)
                p1=np.exp(logits-logsumexp(logits))
                scores["token_nll"]-=log(p1[ix]);scores["tokens"]+=1
                if off:continue
                cat=np.asarray([before_type(st,k) for k in ok]);this=cat[ix]
                c=np.bincount(cat,weights=p1,minlength=4)
                scores["types"]+=1
                scores["type_correct"]+=this==int(np.argmax(c))
                scores["type_nll"]-=log(c[this])
                mx=max(mx,float(np.max(abs((p1[:,None]/c[cat,None])[:,0]*c[cat]-p1))))
            results.append(dict(group=r["group"],token_nll=scores["token_nll"]/scores["tokens"],
                event_type_accuracy=scores["type_correct"]/scores["types"],event_type_nll=scores["type_nll"]/scores["types"],
                max_decomposition_difference=mx))
    write(M/"frozen_logits_event_metrics.json",results)
    return {"n":len(results),"max_decomposition_error":max(z["max_decomposition_difference"] for z in results),
            **{k:grouped_sample([r[k] for r in results]) for k in ("token_nll","event_type_accuracy","event_type_nll")}}


def main():
    begin=monotonic(); choose=cpu_select(); flat,types=fit(choose)
    metadata={};all_rows=[]
    tr=[int(x["n_event"]) for x in csvrows(M/"event_manifest.csv") if x["split"]=="B_external_train"]
    cutoff=int(np.quantile(tr,.8,method="higher"))
    for split in ("B_external_validation","A_val"):
        results=[]; masks=Masks(G)
        for rec in stream(splitpath(split)):
            row=assessment(rec,flat,types,masks)
            results.append(row)
            all_rows.append(dict(split=split,**row))
        c=Counter(); err=Counter()
        for result in results:c.update(result["type_counts"]);err.update(result["type_errors"])
        keys=[k for k in results[0] if k not in {"group","type_counts","type_errors","tokens","events","max_flat_reweight_parity"}]
        groups=[r for r in results if r["events"]>=cutoff]
        metadata[split]=dict(results={k:grouped_sample([r[k] for r in results]) for k in keys},
                     per_type={k:dict(event_n=c[k],error_n=err[k],error_rate=err[k]/c[k]) for k in TYPES},
                     long={k:grouped_sample([r[k] for r in groups]) for k in ("base_event_exact","hier_event_exact","delta_exact","delta_nll")},
                     long_cutoff=cutoff,number_events=sum(r["events"] for r in results),
                     factorization_flat_reweight_maxdiff=max(r["max_flat_reweight_parity"] for r in results))
        print(split,metadata[split]["results"]["delta_nll"],metadata[split]["results"]["delta_exact"],flush=True)
    write(M/"event_probe.json",dict(train=len(choose),support="shared frozen C2 mask",flat_storage=flat.parameters(),
        type_storage=types.parameters(),result=metadata,frozen_reference=archive_checkpoint(),seconds=monotonic()-begin))
    tab(M/"event_probe_rows.csv",[dict(x,type_counts=json.dumps(x["type_counts"],sort_keys=True),type_errors=json.dumps(x["type_errors"],sort_keys=True)) for x in all_rows])


if __name__=="__main__":main()
