"""Aggregate CPU selection and independent held-in-fold outcome by frozen Group ID."""
from collections import defaultdict
from itertools import combinations

import numpy as np
from scipy.stats import spearmanr

from common25 import CFG,HERE,read,write

BASE=("D0","D1","D2","D3","D4")
MODES=("Q1","Q2","Q3")


def interval(fold_deltas):
    generator=np.random.default_rng(CFG["boot_seed"])
    simulations=np.zeros(CFG["boot_reps"])
    total=0
    for part in fold_deltas.values():
        a=np.asarray(part,dtype=np.float64)
        for i in range(0,len(simulations),1024):
            n=min(1024,len(simulations)-i)
            indices=generator.integers(len(a),size=(n,len(a)))
            simulations[i:i+n]+=a[indices].sum(1)
        total+=len(a)
    return np.quantile(simulations/total,(.025,.975)).tolist()


def seed_effects(run,seed):
    matches=defaultdict(dict)
    metadata={}
    for r in run["effects"]:
        key=r["fraction"],r["method"]
        metadata[r["group"]]=r["fold"]
        matches[key][r["group"]]=r
    selections=[]
    main=[]
    for fraction in CFG["less"]["fractions"]:
        for query in MODES:
            for method in (*BASE,*(f"D5_{value}" for value in MODES)):
                point=np.mean([row[query] for row in matches[fraction,method].values() if row[query] is not None])
                main.append(dict(seed=seed,fraction=fraction,query=query,method=method,reduction=float(point)))
            active=matches[fraction,f"D5_{query}"]
            for arm in BASE:
                contrast=defaultdict(list)
                for group,row in active.items():
                    if row[query] is not None:
                        base=matches[fraction,arm][group][query]
                        contrast[row["fold"]].append(row[query]-base)
                flat=[v for r in contrast.values() for v in r]
                selections.append(dict(seed=seed,query=query,baseline=arm,fraction=fraction,groups=len(flat),
                    delta=float(np.mean(flat)),ci95=interval(contrast),
                    fold_means={k:float(np.mean(v)) for k,v in contrast.items()}))
    return main,selections


def stability(runs):
    scores={}
    sets={}
    lengths=[]
    for seed,run in runs.items():
        by_group=defaultdict(list)
        for r in run["scores"]:
            by_group[r["group"]].append(r)
        scores[seed]={m:{g:float(np.mean([r[m] for r in seq])) for g,seq in by_group.items()} for m in MODES}
        sets[seed]={(fold["fold"],item["fraction"],item["method"]):set(item["rows"])
                    for fold in run["exposures"] for item in fold["sets"]}
        for f in run["exposures"]:
            assert not (set(f["score_query"])&set(f["candidates"]))
            assert not (set(f["intervention_query"])&set(f["candidates"]))
            assert not (set(f["intervention_query"])&set(f["score_query"]))
            for r in f["sets"]:
                assert set(r["rows"])<=set(f["candidates"])
                lengths.append({k:v for k,v in r.items() if k!="rows"}|dict(seed=seed,fold=f["fold"],n=len(r["rows"])))
        for g,seq in by_group.items():
            assert len(seq)==3
    comparisons=[]
    for left,right in combinations(runs,2):
        for q in MODES:
            keys=sorted(scores[left][q])
            assert keys==sorted(scores[right][q])
            rho=float(spearmanr([scores[left][q][g] for g in keys],[scores[right][q][g] for g in keys]).statistic)
            for frac in CFG["less"]["fractions"]:
                jaccard=[]
                for f in range(CFG["less"]["folds"]):
                    l,r=(sets[s][f,frac,"D5_"+q] for s in (left,right))
                    jaccard.append(len(l&r)/len(l|r))
                comparisons.append(dict(left=left,right=right,query=q,fraction=frac,
                     spearman=rho,mean_jaccard=float(np.mean(jaccard)),by_fold_jaccard=jaccard))
    return comparisons,lengths


def main():
    runs={seed:read(HERE/"data"/f"less_seed{seed}.json") for seed in (42,43,44)}
    stability_rows,lengths=stability(runs)
    tables=[seed_effects(run,seed) for seed,run in runs.items()]
    absolute=[row for estimates,_ in tables for row in estimates]
    contrast=[row for _,comparisons in tables for row in comparisons]
    arm_names=("D1","D2","D3")
    frac=CFG["less"]["main_fraction"]
    d5=[r for r in contrast if r["fraction"]==frac and r["query"]=="Q1" and r["baseline"] in arm_names]
    gate={
        "seed42_strict":all(r["delta"]>0 and r["ci95"][0]>0 for r in d5 if r["seed"]==42),
        "replicate_direction":all(r["delta"]>0 for r in d5 if r["seed"]!=42),
        "spearman":all(r["spearman"]>=CFG["less"]["cpu_seed_spearman_min"]
                   for r in stability_rows if r["query"]=="Q1" and r["fraction"]==frac)}
    write(HERE/"data/less_results.json",dict(gates=gate,passed=all(gate.values()),
        absolute=absolute,contrasts=contrast,stability=stability_rows,selection_distribution=lengths,
        costs={seed:r["info"] for seed,r in runs.items()}))
    print(gate,flush=True)


if __name__=="__main__":
    main()
