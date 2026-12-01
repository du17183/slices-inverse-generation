"""Build paired detail, closed-label gates and train-only inner split evidence."""
from collections import defaultdict
import csv

from scipy.stats import binom, binomtest

from common42 import *
from metrics42 import ranking,interval
from model42 import groups_split,no_leak,PAIRS

path=DATA/"probe.json"
probe=read(path)
pairs=[]
for k in csvrows(DATA/"within_composition_ranking_predictions.csv"):
    for n in ("truth_gap",*PAIRS): k[n]=float(k[n])
    pairs.append(k)
probe["ranking"]={nm:ranking([r for r in pairs if r["scope"]==f"PAIR_{nm}"],PAIRS) for nm in ("A","B")}
dump(path,probe)
parts={}
D=read(DATA/"cross_validation_splits.json")
rr=csvrows(DATA/"eligible_features.csv")
keys={r["group"]:i for i,r in enumerate(rr)}
for label,sub in D.items():
    method=label[-1]
    parts[label]=[]
    for row in sub:
        train=np.array([keys[r] for r in row["fitting"]])
        outer=np.array([keys[r] for r in row["evaluation"]])
        split=groups_split(rr,train,method,SEED+601,include_singletons=True)
        assert all(set(t).isdisjoint(outer) and set(v).isdisjoint(outer) for t,v in split)
        assert len(train)==len({i for _,v in split for i in v})
        for t,v in split: no_leak(rr,t,v,method,False)
        parts[label].append(dict(outer_fold=row["fold"],folds=[
            dict(inner_fold=j,evaluation=[rr[i]["group"] for i in v]) for j,(_,v) in enumerate(split,1)]))
dump(DATA/"nested_residual_splits.json",parts)
g=defaultdict(list)
for row in csvrows(DATA/"within_composition_pairs.csv"):
    if row["scope"]=="train":g[row["comp_key"]].append(float(row["abs_delta"]))
bar=lambda d:0 if d<.01 else 1 if d<.05 else 2 if d<=.10 else 3
diff=np.array([np.bincount([bar(d) for d in g[k]],minlength=4) for k in sorted(g)])
draws=np.random.default_rng(SEED).integers(len(g),size=(10000,len(g)))
p=diff[draws].sum(1); denom=p.sum(1)
bins=[dict(label=s,count=int(diff[:,i].sum()),fraction=float(diff[:,i].sum()/diff.sum()),
           ci=interval(p[:,i]/denom)) for i,s in enumerate(("<.01","[.01,.05)","[.05,.10]",">.10"))]
power={}
for n in (1,14,27,50,60):
    allowed=[k for k in range(n+1) if binomtest(k,n,.5).pvalue<=.05]
    power[str(n)]=float(sum(binom.pmf(allowed,n,.7)))
dump(DATA/"descriptive_uncertainty.json",dict(train_pair_gap_bins=bins,exact_power_at_agreement_point70=power))
print("Combined P42 supplementary checks",power)
