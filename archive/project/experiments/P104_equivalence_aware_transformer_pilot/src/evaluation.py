"""CPU re-evaluation of frozen paired NLL and seed-level comparison."""
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import spearmanr, t
from common104 import *
from equivalent_view_validator import parse, verify

def paired_seed_summary(model, baseline):
    """95% t interval for three independent paired training seeds."""
    differences = np.asarray(model, dtype=float) - np.asarray(baseline, dtype=float)
    if differences.shape != (3,) or not np.isfinite(differences).all():
        raise ValueError("requires three finite paired seed results")
    d = differences.mean()
    sd = differences.std(ddof=1)
    h = t.ppf(.975, 2) * sd / np.sqrt(3)
    return dict(paired=list(differences), mean=d, sd=sd, ci95=[d-h,d+h], positive=int(sum(differences>0)))

def partition(value, bounds):
    lo = 0
    for hi in bounds:
        if value <= hi:
            return f"{lo}–{hi}"
        lo = hi+1
    return f"{lo}+"

def describe(records):
    arrays = {k:np.asarray([r[k] for r in records], dtype=float) for k in
              ("original_nll_full","reordered_nll_full","original_nll_token","reordered_nll_token","view_token_variance","delta_token","delta_full")}
    diff = arrays["delta_token"]
    order = np.random.default_rng(103).integers(len(diff), size=(2000,len(diff)))
    return dict(n=len(diff),**{k:float(v.mean()) for k,v in arrays.items()},
                ci95=list(np.percentile(diff[order].mean(axis=1), [2.5,97.5])),
                positive=int((diff>0).sum()), min=float(diff.min()), max=float(diff.max()),
                median_abs_diff=float(np.median(np.abs(diff))),
                max_full=float(np.abs(arrays["delta_full"]).max()))

def baseline():
    p = asset(103, "reports/P103_sensitivity_per_view.csv")
    info={r["group"]:r for r in load(asset(62, "equivalent_views/val.json"))}
    base={r["Group_ID"]:r for r in rows(asset(26,"reports/P26_dataset_A_manifest.csv")) if r["Split"]=="val"}
    per=defaultdict(dict)
    for r in rows(p):
        if r["model"]=="Frozen P17-M1 eform":
            per[r["structure_id"]][int(r["view_id"])]=r
    assert len(per)==238 and set(per)==set(info)==set(base)
    from equivalent_view_validator import text, syntax
    data=[]
    for group, v in sorted(per.items()):
        assert set(v)=={0,1}
        a,b=v[0],v[1]
        n=int(a["targets"])
        assert n==int(b["targets"])==len(info[group]["A0"])-1==len(info[group]["A1"])-1
        assert a["same_counts"]==b["same_counts"]=="True" and Counter(info[group]["A0"])==Counter(info[group]["A1"])
        x,y=map(float,(a["full_eos_nll"], b["full_eos_nll"]))
        ori,alt=(text(info[group][tag]) for tag in ("A0","A1"))
        assert ori==base[group]["SLICES"]
        record=verify(ori, alt)
        assert record["level2_result"]=="CERTIFIED" and record["type"]=="EDGE_EVENT_PERMUTATION"
        g=parse(ori)
        degrees=2*len(g.edges)/len(g.elements)
        axes=sum(any(e[2+i] for e in g.edges) for i in range(3))
        data.append(dict(structure_id=group,nodes=len(g.elements),edges=len(g.edges),tokens=n,axis_support=axes,
                         n_elements=len(set(g.elements)),mean_degree=degrees,original_nll_full=x,reordered_nll_full=y,
                         original_nll_token=x/n,reordered_nll_token=y/n,mean_nll_token=(x+y)/(2*n),
                         delta_full=y-x,delta_token=(y-x)/n,max_view_delta_token=abs(y-x)/n,
                         view_token_variance=((y-x)/(2*n))**2, c2_seen_view=record["c2"]))
    agg=describe(data)
    old=[r for r in rows(asset(103,"reports/P103_sensitivity_aggregate.csv")) if r["model"]=="Frozen P17-M1 eform"][0]
    assert abs(float(old["mean_delta"])-agg["delta_token"])<1e-10
    assert np.allclose(load(asset(103,"data/sensitivity.json"))["nll"][-1]["paired95"], agg["ci95"],atol=1e-10,rtol=0)
    specs=dict(nodes=[5,10,15,20],edges=[20,40,80],tokens=[100,200,300,415],mean_degree=[4,8],
               axis_support=None,n_elements=[1,2,3])
    out, correlations=[],[]
    for k,bounds in specs.items():
        strata=defaultdict(list)
        for point in data:
            value=point[k]
            strata[str(value) if bounds is None else partition(value,bounds)].append(point)
        for group,r in sorted(strata.items()):
            out.append(dict(factor=k,group=group,**describe(r)))
        if len(strata)>1:
            p=spearmanr([r[k] for r in data],[r["delta_token"] for r in data])
            correlations.append(dict(factor=k,rho=float(p.statistic),p_two_sided_exploratory=float(p.pvalue)))
    emit(R/"P104_baseline_per_structure.csv",data)
    emit(R/"P104_baseline_strata.csv",out)
    cut=sorted(data,key=lambda r:r["delta_token"])[:len(data)-int(np.ceil(.1*len(data)))]
    save(D/"baseline.json",dict(summary=agg,correlations=correlations,
                               trim_largest10pct=describe(cut),C2_on_alt=dict(Counter(r["c2_seen_view"] for r in data)),
                               test_model_forward=0))
    print(agg,correlations, flush=True)

if __name__=="__main__":
    baseline()
