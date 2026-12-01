"""Clustered effect intervals and gates for scientific interpretation."""
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from coordinate_perturbation import predict
from p19_common import OUT, save, store

METRICS=("stable_mean_p","critical_mean_p","absent_mean_p","stable_class_same","critical_class_same",
         "absent_class_same","edge_flip","equiv_target","equiv_baseline","new_edges","precision","recall","f1",
         "precision_distance_topk","recall_distance_topk","f1_distance_topk",
         "auroc","auprc","auroc_distance","auprc_distance","auroc_relative","auprc_relative","brier","ece_10")


def csvread(path):
    with path.open() as file:
        return list(csv.DictReader(file))


def available(row,key):
    value=row.get(key)
    return float(value) if value not in (None,"") else None


def estimate(events,replicates=10000):
    if not events:
        return dict(n=0,n_clusters=0,mean=None,lo=None,hi=None)
    groups=defaultdict(list)
    for ident,weight in events:
        groups[ident].append(weight)
    blocks=np.asarray([(sum(values),len(values)) for values in groups.values()])
    n=len(blocks)
    rng=np.random.default_rng(190319)
    all_values=[]
    for start in range(0,replicates,1000):
        picks=rng.integers(n,size=(min(1000,replicates-start),n))
        summed=blocks[picks].sum(axis=1)
        all_values.extend(summed[:,0]/summed[:,1])
    low,high=np.quantile(all_values,[.025,.975])
    return dict(n=len(events),n_clusters=n,mean=float(np.mean([v for _,v in events])),lo=float(low),hi=float(high))


def stat(rows,key):
    return estimate([(r["cluster"],v) for r in rows if (v:=available(r,key)) is not None])


def paired(rows,metric,other):
    differences=[]
    for r in rows:
        s=available(r,metric)
        t=available(r,other)
        if s is not None and t is not None:
            differences.append((r["cluster"],s-t))
    return estimate(differences)


def frac_reject(stability):
    return {**stability,"mean":1-stability["mean"],"lo":1-stability["hi"],
            "hi":1-stability["lo"]} if stability["mean"] is not None else stability


def selected(main,ident):
    return [r for r in main if r["mode"]==ident and (ident in {"parameter","parameter_stress","reference"} or r["scale_A"]=="0.01")]


def detail_strata(main):
    strata=defaultdict(list)
    for r in main:
        e=r.get("elements")
        si=[("requested_crystal_system",r["target_system"]),
            ("observed_crystal_system",r.get("observed_system") or "UNKNOWN"),
            ("encoded_space_group",r.get("sg") or "UNKNOWN"),("observed_space_group",r.get("observed_sg") or "UNKNOWN"),
            ("atom_count","1-10" if int(r["n_atoms"])<=10 else "11+"),
            ("periodic_edge_count","1-30" if int(r["n_periodic_edges"])<=30 else "31+"),
            ("edge_density","<=3" if int(r["n_periodic_edges"])/int(r["n_atoms"])<=3 else ">3")]
        if e:
            import ast
            si.extend(("element",s) for s in ast.literal_eval(e))
        for x in si:
            strata[x].append(r)
    output=[]
    for (factor,value),rows in sorted(strata.items()):
        point={"factor":factor,"value":value,"n":len(rows),"n_clusters":len({r["cluster"] for r in rows})}
        for name,base in (("AUROC","auroc"),("AP","auprc")):
            for scores,r in ((name,stat(rows,base)),(name+"_delta_distance",paired(rows,base,base+"_distance")),
                            (name+"_delta_relative",paired(rows,base,base+"_relative"))):
                point.update({scores+"_"+k:v for k,v in r.items()})
        for s in ("stable_mean_p","absent_mean_p","equiv_target"):
            point.update({s+"_"+k:v for k,v in stat(rows,s).items()})
        output.append(point)
    return output


def pair_element():
    groups=defaultdict(list)
    with (OUT/"edge_perturbation.csv").open() as f:
        for row in csv.DictReader(f):
            if row["subset"]=="generated" and row["stage"]=="S0" and row["scale_A"]=="0.01" and row["perturbation"]=="iid":
                groups[row["element_pair"],row["cluster"],row["unit"]].append(row)
    result=defaultdict(list)
    for (pair,cluster,case),rows in groups.items():
        y=np.array([r["target"]=="True" for r in rows])
        s=[np.array([float(r[name]) for r in rows]) for name in ("p_joint","raw_distance_A","locally_scaled_distance")]
        vals=predict(y,*s)
        result[pair].append(dict(cluster=cluster,n_edges=len(rows),**{k:v for k,v in vals.items() if k!="n_edges"}))
    out=[]
    for p,g in sorted(result.items()):
        line=dict(element_pair=p,n_structures=len(g),n_edges=sum(k["n_edges"] for k in g))
        for k in ("auroc","auprc","brier","precision","recall","f1"):
            for key,v in stat(g,k).items():
                line[k+"_"+key]=v
        for k in ("auroc","auprc"):
            for key,v in paired(g,k,k+"_distance").items():
                line[k+"_delta_distance_"+key]=v
        out.append(line)
    return out


def main():
    rows=csvread(OUT/"edge_confidence_robustness.csv")
    outcomes=csvread(OUT/"perturbation_status.csv")
    universe=defaultdict(list)
    for r in outcomes:
        universe[r["subset"],r["stage"]].append(r)
    bins=defaultdict(list)
    for r in rows:
        bins[r["subset"],r["stage"],r["mode"],r["scale_A"]].append(r)
    curves=[]
    for (cohort,stage,mode,scale),rr in sorted(bins.items()):
        eligible=universe[cohort,stage]
        if mode.startswith("correlated"):
            ids={r["unit"] for r in rr}
            eligible=[r for r in eligible if r["unit"] in ids]
        data=dict(subset=cohort,stage=stage,mode=mode,scale_A=float(scale),
                  n_assigned=len(eligible),n_with_any_measurement=sum(int(r["valid_reps"])>0 for r in rr),
                  n_pose_assigned=(1 if float(scale)==0 else 20)*len(eligible),
                  n_pose_completed=sum(int(r["valid_reps"]) for r in rr))
        available_ids={r["unit"] for r in rr}
        for m in METRICS:
            if m in ("equiv_target","equiv_baseline"):
                counts=[(r["cluster"],available(r,m) or 0.) for r in rr]
                counts += [(r["cluster"],0.) for r in eligible if r["unit"] not in available_ids]
                metric=estimate(counts)
            else:
                metric=stat(rr,m)
            for k,v in metric.items():
                data[m+"_"+k]=v
        curves.append(data)
    store(OUT/"adjacency_sensitivity_curves.csv",curves)
    g=[r for r in rows if r["subset"]=="generated" and r["stage"]=="S0"]
    candidates=selected(g,"iid_joint")
    external=selected(g,"iid_joint_stress")
    strat=detail_strata(candidates)
    store(OUT/"perturbation_strata.csv",strat)
    pairs=pair_element()
    store(OUT/"element_pair_prediction.csv",pairs)
    bests={}
    for name,r in (("primary",candidates),("stress",external),("coords",selected(g,"iid_fixed_coords")),
                   ("parameter",selected(g,"parameter"))):
        bests[name]={m:stat(r,m) for m in METRICS}
        for m in ("auroc","auprc"):
            for baseline in ("distance","relative"):
                bests[name][m+"_delta_"+baseline]=paired(r,m,m+"_"+baseline)
    held=bests["primary"]
    quality=all(held[m+"_delta_distance"]["mean"] is not None and held[m+"_delta_distance"]["mean"]>=.03 and
                held[m+"_delta_distance"]["lo"]>0 for m in ("auroc","auprc"))
    cross={}
    for factor in ("requested_crystal_system","element"):
        complete=sorted([r for r in strat if r["factor"]==factor and r["n_clusters"]>=10],
                        key=lambda r:(-r["n_clusters"],r["value"]))
        if factor=="element":
            complete=complete[:3]
        good=[r["value"] for r in complete if all(r[k] is not None and r[k]>0 for k in ("AUROC_delta_distance_mean","AP_delta_distance_mean"))]
        cross[factor]=dict(evaluable=[r["value"] for r in complete],positive=good)
    external_good=all(bests["stress"][m+"_delta_distance"]["mean"] is not None and
                      bests["stress"][m+"_delta_distance"]["mean"]>=0 for m in ("auroc","auprc"))
    checks=dict(coverage=held["auroc"]["n_clusters"]>=80,
                stability=held["stable_mean_p"]["mean"]>=.9 and held["absent_mean_p"]["mean"]<=.10,
                gain_over_distance=quality,across_conditions=all(len(z["positive"])>=3 for z in cross.values()),
                external_grid=external_good)
    admitted=all(checks.values())
    save(OUT/"perturbation_analysis_summary.json",dict(admitted=admitted,status="PASS" if admitted else "FAIL", checks=checks,
           stability_absent_rejection=frac_reject(held["absent_mean_p"]),ranks_and_stability=bests,cross_condition=cross,
           status_counts={"|".join(k):v for k,v in Counter((r["subset"],r["stage"],r["status"]) for r in outcomes).items()}))
    print("B registered checks",checks,flush=True)


if __name__=="__main__":
    main()
