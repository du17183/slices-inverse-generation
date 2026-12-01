"""Describe historical scalar probes without joining incompatible contexts."""
from collections import defaultdict
from statistics import median,mean
import gzip,json
import numpy as np
from common108 import *

def main():
    source=stage(38)/"data/request_manifest.jsonl.gz"
    with gzip.open(source,"rt") as f:
        lookup={r["sample_id"]:r for r in map(json.loads,f)}
    panel=defaultdict(list)
    for r in rows(D/"archived_prefix_pair_metrics.csv"):
        a,b=(lookup[r[t]] for t in ("left","right"))
        assert (a["train_seed"],a["task"],a["condition"],a["target_system"])==(b["train_seed"],b["task"],b["condition"],b["target_system"])
        panel[r["type"],a["train_seed"],a["task"],r["condition"]].append(r)
    emit(R/"P108_archived_p38_by_seed_condition.csv",
         (dict(grouping=k,seed=seed,task=task,condition=c,pairs=len(v),groups=len({r["group_id"] for r in v}),
          mean_raw_lexical_js=mean(float(r["raw_lexical_js"]) for r in v),
          median_raw_lexical_js=median(float(r["raw_lexical_js"]) for r in v),
          mean_left_legal_mass=mean(float(r["left_legal_mass"]) for r in v),
          mean_right_legal_mass=mean(float(r["right_legal_mass"]) for r in v),
          pairs_support_mismatch=sum(int(r["support_symdiff"])>0 for r in v),
          status="descriptive, shared requests and current states differ")
         for (k,seed,task,c),v in sorted(panel.items())))
    temporal=[]
    for f in sorted((stage(77)/"mechanism").glob("position_*.npz")):
        with np.load(f,allow_pickle=False) as a:
            col=list(a["columns"])
            for x in np.unique(a["role"]):
                mask=a["role"]==x
                for metric in ("kl_raw","kl_c2","legal_mass"):
                    y=np.asarray(a["metric"][...,col.index(metric)][mask],dtype=float)
                    y=y[np.isfinite(y)]
                    if metric=="kl_c2":
                        y=np.asarray(a["metric"][...,col.index(metric)][mask & (a["nlegal"]>1)],dtype=float)
                        y=y[np.isfinite(y)]
                    if y.size:
                        temporal.append(dict(checkpoint=f.stem,role_code=int(x),metric=metric,positions=len(y),mean=y.mean(),median=np.median(y),p95=np.quantile(y,.95),
                            scope="fixed same prefix, same condition; role codes as archived"))
    emit(R/"P108_archived_p77_temporal_roles.csv",temporal)
    comparisons=[]
    for r in rows(stage(97)/"reports/P97_condition_swap.csv"):
        if r["role"]=="TOTAL":comparisons.append(r)
    emit(R/"P108_archived_p97_condition_swap.csv",comparisons)
if __name__=="__main__":main()
