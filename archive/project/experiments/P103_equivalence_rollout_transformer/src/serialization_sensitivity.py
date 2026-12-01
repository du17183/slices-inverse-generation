"""Compare only paired historical NLL and stored pooled activations."""
from collections import defaultdict,Counter
import time

import numpy as np
from scipy.stats import spearmanr

from common103 import *


def ci(a):
    a=np.asarray(a,dtype=float)
    rng=np.random.default_rng(103)
    boot=a[rng.integers(len(a),size=(2000,len(a)))].mean(1)
    return np.quantile(boot,[.025,.975]).tolist()

def simple(v):
    return dict(n=len(v),mean=float(np.mean(v)),median=float(np.median(v)),sd=float(np.std(v,ddof=1)))

def calculate(rows_by_group,tag,source):
    data=[]
    pooled=[]
    for g,v in sorted(rows_by_group.items()):
        orig=[x for x in v if x["canonical"]]
        assert len(orig)==1
        vals=[x["loss"]/x["targets"] for x in v]
        other=[x["loss"]/x["targets"] for x in v if not x["canonical"]]
        if not other:continue
        assert all(x["targets"]==orig[0]["targets"] for x in v)
        data.append(dict(model=tag,structure_id=g,K=len(v),tokens=orig[0]["targets"],canonical_nll_per_token=vals[0],
            mean_alt_nll_per_token=float(np.mean(other)),delta=float(np.mean(other)-vals[0]),group_mean=float(np.mean(vals)),
            finite_view_variance=float(np.var(vals))))
        pooled.extend(x|dict(model=tag,structure_id=g,full_eos_nll=x["loss"],per_token=x["loss"]/x["targets"]) for x in v)
    assert data
    summary=dict(model=tag,groups=len(data),views=sum(r["K"] for r in data),source=source,
        group_equal_canonical=float(np.mean([q["canonical_nll_per_token"] for q in data])),
        group_equal_alt=float(np.mean([q["mean_alt_nll_per_token"] for q in data])),
        view_variance_mean=float(np.mean([q["finite_view_variance"] for q in data])),
        view_variance_median=float(np.median([q["finite_view_variance"] for q in data])),
        between_group_mean_variance=float(np.var([q["group_mean"] for q in data])),
        mean_delta=float(np.mean([q["delta"] for q in data])),paired95=ci([q["delta"] for q in data]),
        fraction_alt_worse=float(np.mean([q["delta"]>0 for q in data])))
    for case in ("canonical","alternate"):
        q=[r for r in pooled if r["canonical"]==(case=="canonical")]
        summary[case+"_token_weighted"]=sum(r["loss"] for r in q)/sum(r["targets"] for r in q)
        summary[case+"_full_nll_mean"]=float(np.mean([r["loss"] for r in q]))
    return data,pooled,summary


def p29():
    roster={r["group"]:r for r in read(auth(29,"data/validation_views.json")) if r["alternate"]}
    for arm in ("A0","A1","A2","A3"):
        base=f"runs/42/{arm}/"
        by=defaultdict(list)
        for f in ("validation_aux_canonical.csv","validation_alternate.csv"):
            p=auth(29,base+f)
            for r in rows(p):
                g,sep,idx=r["group"].partition("|")
                is_original=not bool(sep)
                views=roster[g]
                vi=views["canonical"]["id"] if is_original else int(idx)
                obj=next(v for v in [views["canonical"],*views["alternate"]] if v["id"]==vi)
                assert len(obj["slices"].split())+1==int(r["targets"])
                by[g].append(dict(view_id=vi,length_including_eos=int(r["targets"]),canonical=is_original,
                                targets=int(r["targets"]),loss=float(r["loss"]),eos_nll=float(r["EOS_NLL"]),
                                correct=int(r["correct"]),text_sha256=digest(obj["slices"]),file=str(p)))
        assert len(by)==len(roster)==223
        yield calculate(by,"P29-"+arm,str(P[29]/base))


def p63():
    identity=read(auth(63,"manifests/input_lock.json"))
    source=auth(63,"metrics/validation_init.json")
    view_file=Path(identity["views"]["val"]["path"])
    assert sha(view_file)==identity["views"]["val"]["sha"]
    view={r["group"]:r for r in read(view_file)}
    historical=auth(62,"metrics/validation_init.json")
    data=read(source)
    duplicate_identical=read(historical)==data
    by=defaultdict(list)
    for q in data:
        g=q["group"]
        a,b=view[g]["A0"],view[g]["A1"]
        if a==b:continue
        assert Counter(a)==Counter(b) and len(a)==len(b)
        for i,(v,x) in enumerate(zip((a,b),q["detail"],strict=True)):
            assert x["tokens"]==len(v)-1
            by[g].append(dict(view_id=i,canonical=i==0,targets=x["tokens"],loss=x["nll"],eos_nll=None,
                             correct=x["correct"],text_sha256=digest(stable(v)),file=str(source),same_counts=True))
    x,y,z=calculate(by,"Frozen P17-M1 eform",str(source))
    z.update(checkpoint_sha256=identity["initial"]["sha"],same_token_multiset_in_all_pairs=True,P62_duplicate=duplicate_identical)
    return x,y,z


def pooled_features():
    roster={r["group"]:r for r in read(auth(29,"data/validation_views.json")) if r["alternate"]}
    identity=read(auth(20,"data/embedding_manifest.json"))
    keep={}
    for f in identity["files"]:
        p=P[20]/f["path"]
        assert sha(p)==f["sha256"]
        with np.load(p,allow_pickle=False) as a:
            for j,(g,v) in enumerate(zip(a["group"],a["view_id"],strict=True)):
                if g in roster:
                    keep[g,int(v)]=(a["mean"][j].astype(float),a["eos"][j].astype(float) if a["eos_ok"][j] else None)
    exist=[]
    measures={}
    def center(z):return z-z.mean(0)
    def cka(x,y):
        x,y=center(x),center(y)
        return float(np.sum((x.T@y)**2)/np.sqrt(np.sum((x.T@x)**2)*np.sum((y.T@y)**2)))
    def cos(x,y):
        return np.sum(x*y,axis=1)/np.linalg.norm(x,axis=1)/np.linalg.norm(y,axis=1)
    for channel,name in enumerate(("mean","EOS")):
        x,y,labels=[],[],[]
        for g,u in sorted(roster.items()):
            a=keep.get((g,u["canonical"]["id"]))
            v=next((q for q in sorted(u["alternate"],key=lambda r:r["id"]) if (g,q["id"]) in keep and keep[g,q["id"]][channel] is not None),None)
            if a is None or a[channel] is None or v is None:continue
            x.append(a[channel]);y.append(keep[g,v["id"]][channel]);labels.append((g,v["id"]))
        x,y=np.asarray(x),np.asarray(y)
        ones=cos(x,y)
        zeros=cos(x,np.roll(y,1,axis=0))
        dist=np.linalg.norm(x-y,axis=1)
        for (g,v),c,j,d in zip(labels,ones,zeros,dist,strict=True):
            exist.append(dict(group=g,view=v,channel=name,positive_cosine=c,cyclic_different_group_cosine=j,euclidean=d))
        samples=np.triu_indices(len(x),1)
        corr=spearmanr((x@x.T)[samples],(y@y.T)[samples]).statistic
        measures[name]=dict(n=len(x),paired_cosine=simple(ones),cyclic_mismatch_cosine=simple(zeros),linear_cka=cka(x,y),
                     cyclic_mismatch_cka=cka(x,np.roll(y,1,axis=0)),paired_distance=simple(dist),pairwise_gram_spearman=float(corr))
    csvout(R/"P103_archived_pooled_representation.csv",exist)
    return dict(checkpoint=identity["checkpoint_sha256"],condition=identity["fixed_prop"],system=identity["fixed_external_system"],
                measures=measures,local_nodes_edges="NOT AVAILABLE")


def main():
    t=time.monotonic()
    summary=[];bys=[];individual=[]
    for a,b,c in [*p29(),p63()]:
        bys+=a;individual+=b;summary.append(c)
    csvout(R/"P103_sensitivity_per_view.csv",individual)
    csvout(R/"P103_sensitivity_per_structure.csv",bys)
    csvout(R/"P103_sensitivity_aggregate.csv",summary)
    other=[]
    bases={}
    for s in (9301,9302,9303):
        f=auth(93,f"runs/{s}/test/configs/cases.json")
        for name,case in read(f).items():
            if not name.endswith("u2000"):continue
            v=case["validation"]
            bases[s,name]=case["sha256"]
            other.append(dict(seed=s,method=case["method"],matched_multiview_nll="NOT AVAILABLE",
                    canonical_only_nll=v["nll"],canonical_valid_tokens=v["valid_tokens"],path=str(f),checkpoint_sha=case["sha256"]))
    csvout(R/"P103_P93_single_view_NLL.csv",other)
    c2=read(auth(53,"data/graph_audit.json"))
    write(D/"sensitivity.json",dict(nll=summary,pooled=pooled_features(),
            semantically_aligned_prefixes=dict(P53_strict_views=c2["aligned_views"],P53_alt_views=7788,
                available_event_comparisons=c2["available_events"],strict_events=c2["strict_events"],
                paired_transformer_logits="NOT AVAILABLE"),wall_s=time.monotonic()-t))
    print("P103 archival sensitivity PASS",len(bys),len(individual),len(other),flush=True)

if __name__=="__main__":
    main()
