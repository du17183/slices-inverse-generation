"""Paired Crystal Group bootstrap with three fixed P17 checkpoint strata."""
import csv
import json

import numpy as np

from syntax35 import DESIGN, HERE
from heads35 import ARMS

SEEDS = DESIGN["checkpoint_seeds"]
COMPARISONS = (("H2","H1"),("H3","H0"),("H3","H4"),("H3","H0-fit"),("H3","H2"),("H1","H0"))
BINS = ("all","1","2-4","5-8","9+")
METRICS = {
    "token_accuracy":("token_correct","tokens"),
    "token_nll":("seq_nll","tokens"),
    "c2_token_accuracy":("c2_token_correct","tokens"),
    "c2_token_nll":("seq_c2_nll","tokens"),
    "sequence_nll":("seq_nll",None),
    "c2_sequence_nll":("seq_c2_nll",None),
    "edge_exact":("edge_correct","n_edges"),
    "edge_nll":("edge_nll","n_edges"),
    "edge_c2_nll":("edge_c2_nll","n_edges"),
}
for role in ("U","V","tau"):
    for bucket in (BINS if role != "tau" else ("all",)):
        for i, metric in enumerate(("top1","top5","legal_nll","mrr","brier"),start=1):
            METRICS[f"{role}:{bucket}:{metric}"] = ((f"{role}:{bucket}",i),(f"{role}:{bucket}",0))


def read(path):
    return json.loads(path.read_text())


def ratios(x,counts):
    return np.divide(x,counts,out=np.full(np.shape(x),np.nan,dtype=float),where=counts>0)


def extract(row,spec):
    if spec is None:
        return 1
    if isinstance(spec,tuple):
        return row[spec[0]][spec[1]]
    return row[spec]


def check_artifacts():
    profiles = {str(s):{a:read(HERE/"runs"/str(s)/a/"receipt.json") for a in ARMS} for s in SEEDS}
    totals, keys = {}, []
    for by_arm in profiles.values():
        for arm,profile in by_arm.items():
            if not profile["causality"]["passed"]:
                raise ValueError(f"causality failed for {arm}")
            if arm=="H3":
                if not (profile["node_key_swap"]["change"]>1e-5 and
                        profile["node_key_swap"]["permutation_error"]<=DESIGN["causal_atol"]):
                    raise ValueError("pointer key-swap contract failed")
                keys.append(profile["node_key_swap"])
            if arm=="H1" and profile["node_key_swap"]["change"]!=0:
                raise ValueError("fixed label classifier changed with key switch")
            if arm=="H0":
                if profile["updates"]:
                    raise ValueError("H0 updates")
                continue
            if profile["updates"]!=DESIGN["training_updates"]:
                raise ValueError("update counts differ")
            budget={k:sum(r[k] for r in profile["history"]) for k in ("supervised_tokens","U","V","tau")}
            totals.setdefault("shared",budget)
            if budget!=totals["shared"]:
                raise ValueError("supervised token budgets differ")
    return profiles,totals["shared"],keys


def run():
    profiles,budget,keys=check_artifacts()
    check=read(HERE/"data/contract_receipt.json")
    eng=all(check["checks"].values())
    if not eng:
        raise ValueError("grammar, probability or mask contract failed")
    data={(a,s):sorted(read(HERE/"runs"/str(s)/a/"groups.json"),key=lambda r:r["group"]) for s in SEEDS for a in ARMS}
    group_ids=[x["group"] for x in data["H0",SEEDS[0]]]
    if len(set(group_ids))!=len(group_ids) or any([r["group"] for r in rows]!=group_ids for rows in data.values()):
        raise ValueError("bootstrap Group_ID alignment failed")
    rng = np.random.default_rng(DESIGN["bootstrap_seed"])
    group_counts = rng.multinomial(len(group_ids),np.full(len(group_ids),1/len(group_ids)),size=DESIGN["bootstrap_draws"])
    point,contrast,intervals=[],[],{}
    for m,(num,den) in METRICS.items():
        totals={a:np.array([[extract(r,num) for r in data[a,s]] for s in SEEDS]) for a in ARMS}
        n=np.array([[extract(r,den) for r in data["H0",s]] for s in SEEDS])
        if any([extract(r,den) for r in data[a,s]]!=list(n[j]) for j,s in enumerate(SEEDS) for a in ARMS):
            raise ValueError(f"denominator mismatch: {m}")
        strata = (*SEEDS,"pooled")
        n_lat = np.vstack((n,n.sum(axis=0)))
        for a,v in totals.items():
            values = np.vstack((v,v.sum(axis=0)))
            for j,s in enumerate(strata):
                size=int(n_lat[j].sum())
                point.append(dict(seed=s,arm=a,metric=m,n=size,value=values[j].sum()/size if size else ""))
        for a,b in COMPARISONS:
            raw = totals[a]-totals[b]
            d = np.vstack((raw,raw.sum(axis=0)))
            for j,s in enumerate(strata):
                size=n_lat[j].sum()
                if not size:
                    continue
                samples=ratios(group_counts @ d[j],group_counts @ n_lat[j])
                lo,hi=np.nanquantile(samples,[.025,.975])
                row=dict(seed=s,arm=a,control=b,metric=m,n=int(size),
                         delta=float(d[j].sum()/size),low=float(lo),high=float(hi))
                contrast.append(row)
                intervals[a,b,m,s]=row
    def criteria(a,b,m,increased=True):
        p=intervals[a,b,m,"pooled"]
        if increased:
            return p["low"]>0 and sum(intervals[a,b,m,s]["delta"]>0 for s in SEEDS)>=2
        return p["high"]<0 and sum(intervals[a,b,m,s]["delta"]<0 for s in SEEDS)>=2
    gates={}
    for r in ("U","V"):
        gates[f"H2−H1 {r}"] = criteria("H2","H1",r+":all:top1")
        checks=[intervals["H2","H1",f"{r}:{b}:top1","pooled"] for b in BINS[2:]]
        gates[f"H2−H1 {r} support"] = sum(x["delta"]>0 for x in checks)>=2 and all(x["high"]>=0 for x in checks)
    for b in ("H0","H4"):
        for m in ("U:all:top1","V:all:top1","edge_exact"):
            gates[f"H3−{b} {m}"] = criteria("H3",b,m)
        gates[f"H3−{b} edge_nll"] = criteria("H3",b,"edge_nll",False)
    tau="tau:all:top1"
    gates["tau harm"] = (intervals["H3","H0",tau,"pooled"]["low"]>-.01 and
                        all(intervals["H3","H0",tau,s]["delta"]>=-.01 for s in SEEDS))
    fs=all(criteria("H3",b,"token_nll",False) for b in ("H0","H4"))
    summary=dict(decision=("GO" if fs else "CONDITIONAL GO") if all(gates.values()) else "STOP",
                 gates=gates, engineering_pass=eng, full_token_nll_gate=fs, test_opened=False,
                 group_n=len(group_ids),bootstrap_draws=DESIGN["bootstrap_draws"],
                 seed=DESIGN["bootstrap_seed"],budget=budget,h3_key_swap=keys)
    for path,rows in ((HERE/"reports/P35_experiment_summary.csv",point),
                      (HERE/"data/paired_contrasts.csv",contrast)):
        with path.open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (HERE/"data/decision.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    run()
