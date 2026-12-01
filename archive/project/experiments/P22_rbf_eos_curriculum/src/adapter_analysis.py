"""Matched CPU adapter comparisons with the frozen P21 grids and Group ID CIs."""
import csv
from collections import defaultdict
from statistics import mean

import numpy as np

from common import DESIGN,HERE,ROOT,load,write

SEEDS=DESIGN["seeds"]
ARMS=("M0","M1","A0L","A1_MLP","A2_RBF")
CFG=DESIGN["adapter"]


def summarize(members,family):
    c=members["conditions"]
    original=c[0]
    if not original["supported"]:
        return None
    chosen=[r for r in c[1:] if family=="all" or r["name"].startswith(family)]
    if not chosen:
        return None
    delta=np.asarray([r["nll"]-original["nll"] for r in chosen])
    win=float(np.mean((delta>1.e-6)+.5*(np.abs(delta)<=1.e-6)))
    ranking=1+int((delta<-1.e-6).sum())+.5*int((np.abs(delta)<=1.e-6).sum())
    return dict(margin=float(delta.mean()),win_pp=100*win,rank=float(ranking),
        n_candidates=len(chosen)+1,true_nll=original["nll"],
        true_best=float(all(delta>=-1.e-6)),logit_rms=mean(r["centered_logit_rms"] for r in chosen),
        tv=mean(r["tv"] for r in chosen),js=mean(r["js"] for r in chosen),
        top1_change=mean(r.get("top1_shift",r.get("argmax_shift")) for r in chosen))


def bootstrap_sample(d):
    n=len(d)
    rng=np.random.default_rng(DESIGN["bootstrap_seed"])
    u=np.asarray(d)[rng.integers(n,size=(DESIGN["bootstrap_reps"],n))].mean(1)
    return dict(n=n,delta=float(np.mean(d)),ci95=list(map(float,np.quantile(u,[.025,.975]))))


def sources():
    fixtures={}
    slot={}
    cpu=[]
    p21=ROOT/"experiments/P21_condition_curriculum/data"
    for s in SEEDS:
        origin=load(p21/f"frozen_bandgap_{s}.json")
        slot[s]={"M1":{x["group"]:dict(x,gap=x["label"]) for x in origin["groups"]}}
        for arm in ARMS:
            if arm=="M1":
                continue
            data=load(HERE/f"data/{arm}_seed{s}.json")
            slot[s][arm]={p["group"]:p for p in data["predictions"]}
            assert data["frozen_state_digest_before"]==data["frozen_state_digest_after"]
            if arm=="M0":
                assert not data["steps"]
                continue
            assert data["identity"]["sha256"]==origin["identity"]["sha256"]
            journal=data["steps"]
            assert len(journal)==CFG["steps"]
            normalized=[(x["groups"],x["tokens"]) for x in journal]
            if s in fixtures:
                assert fixtures[s]==normalized
            else:
                fixtures[s]=normalized
            cpu.append(dict(arm=arm,seed=s,seconds=data["cpu_s"],
                            steps=len(journal),tokens=sum(x["tokens"] for x in journal),
                            unique_training_groups=len({g for v in journal for g in v["groups"]})))
    source=slot[SEEDS[0]]["M1"]
    for s in SEEDS:
        for arm in ARMS:
            assert slot[s][arm].keys()==source.keys()
            for g,r in source.items():
                own=slot[s][arm][g]
                assert r["gap"]==own["gap"]
                assert [(k["value"],k["name"],k["supported"]) for k in r["conditions"]]==[
                    (k["value"],k["name"],k["supported"]) for k in own["conditions"]]
    return slot,cpu


def main():
    slot,cpu=sources()
    design=(("positive_near",True,"near"),("positive_medium",True,"medium"),("positive_far",True,"far"),
            ("zero_near",False,"near"),("zero_far",False,"far"))
    source=slot[42]["M1"]
    point={}
    comp={}
    table=[]
    max_zero_difference=0.
    for s in SEEDS:
        for arm in ("A0L","A1_MLP","A2_RBF"):
            for g,row in slot[s][arm].items():
                if row["gap"]==0:
                    reference=slot[s]["M1"][g]["conditions"][0]["nll"]
                    max_zero_difference=max(max_zero_difference,abs(reference-row["conditions"][0]["nll"]))
    for name,positive,dist in design:
        panel=defaultdict(dict)
        for g in sorted(source):
            if (source[g]["gap"]>0)!=positive:
                continue
            for seed in SEEDS:
                for arm in ARMS:
                    res=summarize(slot[seed][arm][g],dist)
                    if res is not None:
                        panel[g][seed,arm]=res
                        table.append(dict(stratum=name,group=g,seed=seed,arm=arm,**res))
        assert all(len(x)==len(ARMS)*len(SEEDS) for x in panel.values())
        fields=list(next(iter(panel.values()))[(42,"M1")])
        point[name]={a:{str(s):{k:mean(r[s,a][k] for r in panel.values()) for k in fields}
                        for s in SEEDS} for a in ARMS}
        point[name]["n"]=len(panel)
        comp[name]={}
        for baseline in ("M1","A0L","A1_MLP","M0"):
            comp[name][baseline]={}
            for k in fields:
                values=np.asarray([[r[s,"A2_RBF"][k]-r[s,baseline][k] for r in panel.values()] for s in SEEDS])
                summary=bootstrap_sample(values.mean(0))
                summary["per_seed"]={str(s):float(x.mean()) for s,x in zip(SEEDS,values,strict=True)}
                comp[name][baseline][k]=summary
    assert point["positive_near"]["n"]==103 and max_zero_difference<1.e-5
    key=comp["positive_near"]
    comparisons={}
    for name in ("M1","A0L","A1_MLP"):
        x=key[name]
        comparisons[name]=dict(margin=x["margin"]["delta"]>=CFG["min_local_nll_margin_gain"] and x["margin"]["ci95"][0]>0,
              stability=all(r>0 for r in x["margin"]["per_seed"].values()),
              win=x["win_pp"]["delta"]>=CFG["min_win_gain_pp"])
    pass_local=all(all(c.values()) for c in comparisons.values())
    guard=key["M1"]["true_nll"]["ci95"][1]<=CFG["true_nll_guard"]
    status="CONDITIONAL GO" if pass_local and guard else "STOP"
    with (HERE/"data/adapter_group_scores.csv").open("x",newline="") as file:
        w=csv.DictWriter(file,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    write("data/adapter_comparison.json",dict(point=point,contrasts=comp,budget=cpu,status=status,
        checks=dict(comparisons=comparisons,guard_true_nll=guard,guard_zero=True),
        maximum_zero_label_nll_diff_vs_P21=max_zero_difference,actual_generation=False))
    print("PASS: matched adapter exposures and P21 grid, local and guard outcome saved",flush=True)


if __name__=="__main__":
    main()
