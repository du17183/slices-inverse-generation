"""Endpoint scoring, fixed tuning receipt and Group ID paired confirmation."""
from collections import Counter, defaultdict
import csv
import gzip
import json

import numpy as np
from sklearn.metrics import f1_score

from p19_common import HERE,PLAN,dump,read

ARMS=read(HERE/"data/arms.json")
SELECTION=read(HERE/"data/tuning_selection.json")
PANELS=read(HERE/"configs/panels.json")
SUBGROUPS=("all","nontrivial","U","V","K1","K2_4","K5_8","K9_plus","U_K2_4","U_K5_8","U_K9_plus","V_K2_4","V_K5_8","V_K9_plus")


def prediction(panel,split):
    with np.load(HERE/f"data/panel{panel}_{split}_predictions.npz",allow_pickle=False) as f:
        out={k:f[k] for k in f.files}
    assert len(out["full_415_ce"][0])==len(PANELS[split])
    assert set(out["group"])==set(PANELS[split])
    out["groups_415"]=np.array(PANELS[split])
    assert (out["rank"]>=1).all() and (out["rank"]<=out["nlegal"][None]).all()
    assert np.max(np.abs(out["vocab_ce"]-out["subset_ce"]+np.log(out["mass"])))<3e-5
    return out


def combine(left,right):
    return {k:np.concatenate((left[k],right[k]),axis=1 if left[k].ndim==2 else 0) for k in left}


def select(data,key):
    roles=data["roles"]
    n=data["nlegal"]
    if key=="all":
        return np.ones_like(n,dtype=bool)
    if key=="nontrivial":
        return n>=2
    if key=="U":
        return (roles==1)&(n>=2)
    if key=="V":
        return (roles==2)&(n>=2)
    if key=="K1":
        return n==1
    if key=="K2_4":
        return (n>=2)&(n<=4)
    if key=="K5_8":
        return (n>=5)&(n<=8)
    if key=="K9_plus":
        return n>=9
    role,scope=key.split("_",1)
    return (roles==(1 if role=="U" else 2))&select(data,scope)


def metric_value(data,arm,key):
    if key=="acc":
        return 100*(data["rank"][arm]==1)
    if key=="top3":
        return 100*(data["rank"][arm]<=3)
    if key=="mrr":
        return 1/data["rank"][arm]
    if key=="mass":
        return 100*data[key][arm]
    if key=="prob_vocab_gold":
        return np.exp(-data["vocab_ce"][arm])
    return data[key][arm]


def group_average(data,values,mask):
    group=data["group"]
    roles=data["roles"]
    ans={}
    for g in sorted(set(group[mask])):
        wanted=mask&(group==g)
        by_role=[values[wanted&(roles==r)] for r in (1,2)]
        means=[x.mean(dtype=np.float64) for x in by_role if len(x)]
        ans[str(g)]=float(np.mean(means))
    return ans


def ece(conf,correct):
    ids=np.minimum((conf*10).astype(np.int64),9)
    total=0.
    for n in range(10):
        x=ids==n
        if x.any():
            total+=x.mean()*abs(conf[x].mean()-correct[x].mean())
    return float(total)


def metrics(data,arm,key):
    mask=select(data,key)
    num=int(mask.sum())
    if not num:
        return dict(n=0,groups=0)
    rank=data["rank"][arm,mask]
    data_out=dict(n=num,groups=len(set(data["group"][mask])),accuracy=float(np.mean(rank==1)),
        top3=float(np.mean(rank<=3)),mrr=float(np.mean(1/rank)),
        macro_f1=float(f1_score(data["gold"][mask],data["prediction"][arm,mask],
                                labels=np.arange(20),average="macro",zero_division=0)),
        rank_median=float(np.median(rank)),rank_p90=float(np.quantile(rank,.9)),
        ECE=ece(data["confidence"][arm,mask],rank==1))
    for x in ("subset_ce","vocab_ce","prob_gold","mass","brier","vocab_brier","prob_vocab_gold"):
        y=metric_value(data,arm,x)[mask]
        data_out[x]=float(y.mean(dtype=np.float64))
    if key in ("all","nontrivial"):
        data_out["ce_all_415"]=float(data["full_415_ce"][arm].mean(dtype=np.float64))
    return data_out


def interval(values_by_panel):
    rng=np.random.default_rng(PLAN["bootstrap_seed"])
    n=PLAN["bootstrap_repetitions"]
    boot=np.zeros(n,dtype=np.float64)
    points=[]
    group_n=[]
    for x in values_by_panel:
        if not len(x):
            return dict(delta=None,lo=None,hi=None,panel_means=[],groups=0)
        points.append(float(x.mean()))
        group_n.append(len(x))
        p=rng.integers(0,len(x),size=(n,len(x)))
        boot+=x[p].mean(1)/len(values_by_panel)
    a,b=np.quantile(boot,[.025,.975])
    return dict(delta=float(np.mean(points)),lo=float(a),hi=float(b),panel_means=points,groups=sum(group_n))


def contrast(data,left,right,subset,metric):
    values=[]
    for d in data:
        if metric=="ce_all_415":
            z=d["full_415_ce"]
            assert len(set(d["groups_415"]))==z.shape[1]
            delta=z[left]-z[right]
        else:
            mask=select(d,subset)
            delta=metric_value(d,left,metric)-metric_value(d,right,metric)
            delta=np.array(list(group_average(d,delta,mask).values()))
        values.append(delta)
    return interval(values)


def real_gradient(outputs):
    allrows={}
    key_needed={(str(g),int(t)) for d in outputs for g,t in zip(d["group"],d["t"])}
    with gzip.open(HERE/"data/full_endpoint_metadata.jsonl.gz","rt") as f:
        for line in f:
            r=json.loads(line)
            q=r["group"],r["t"]
            if q in key_needed:
                allrows[q]=r
    assert key_needed==set(allrows)
    data=combine(combine(outputs[0],outputs[1]),outputs[2])
    nodes=np.array([allrows[str(g),int(t)]["nodes"] for g,t in zip(data["group"],data["t"])])
    unf=np.sqrt(np.maximum(data["vocab_brier"][0],0))
    focus=np.sqrt(np.maximum(data["brier"][0],0))
    reference=data["subset_ce"][0]-np.log(data["nlegal"])
    a=[]
    def append(typ,role,tag,mask):
        if not mask.any():
            return
        a.append(dict(kind=typ,role=role,subgroup=tag,n=int(mask.sum()),
                      mean_nodes=float(nodes[mask].mean()),raw_vocab_ce=float(data["vocab_ce"][0,mask].mean()),
                      legal_ce=float(data["subset_ce"][0,mask].mean()),
                      minus_log_k=float(reference[mask].mean()),
                      full_gradient_l2=float(unf[mask].mean()),legal_gradient_l2=float(focus[mask].mean()),
                      true_rank_median=float(np.median(data["rank"][0,mask])),
                      mean_native_path_edges=float(np.mean([allrows[str(g),int(t)]["graph_before_first_native_eos"]
                                   for g,t in zip(data["group"][mask],data["t"][mask])]))))
    for role in (1,2):
        for subgroup in ("all","K1","K2_4","K5_8","K9_plus"):
            append("size",role,subgroup,select(data,subgroup)&(data["roles"]==role))
        for subgroup,lo,hi in (("1_4",1,4),("5_8",5,8),("9_12",9,12),("13_20",13,20)):
            append("nodes",role,subgroup,(nodes>=lo)&(nodes<=hi)&(data["roles"]==role))
    dump("data/real_logit_gradients.json",dict(scope="all 238 distinct frozen validation groups, original M1",
                                               endpoint_positions=len(nodes),notes="Brier equals squared logit gradient norm for each objective",
                                               rows=a))
    return a


def csv_write(path,table):
    with (HERE/path).open("x",newline="") as f:
        columns=list(dict.fromkeys(k for row in table for k in row))
        w=csv.DictWriter(f,fieldnames=columns)
        w.writeheader()
        w.writerows(table)


def decision(contrasts):
    g=PLAN["gates"]
    no=lambda z:z["delta"] is not None
    by0=contrasts["L2_vs_L0"]["nontrivial"]
    by1=contrasts["L2_vs_L1"]["nontrivial"]
    checks=dict(legal_CE_vs_L0=no(by0["subset_ce"]) and by0["subset_ce"]["delta"]<=-g["min_legal_ce_improvement_nats"]
                and by0["subset_ce"]["hi"]<0,
                top1_vs_L1=no(by1["acc"]) and by1["acc"]["delta"]>=g["min_top1_gain_pp_vs_L1"] and by1["acc"]["lo"]>0,
                full_CE_noninferiority=all(c[x]["hi"]<=g["max_full_ce_increase_nats"] for c in (by0,by1) for x in ("vocab_ce","ce_all_415")),
                mass_noninferiority=all(c["mass"]["lo"]>=-g["max_legal_mass_drop_pp"] for c in (by0,by1)),
                replicated_sign=all(x<0 for x in by0["subset_ce"]["panel_means"]) and all(x>0 for x in by1["acc"]["panel_means"]))
    cohorts=[]
    for name in ("L2_vs_L0","L2_vs_L1"):
        for key in ("U","V","K2_4","K5_8","K9_plus"):
            a=contrasts[name][key]
            passed=(a["acc"]["delta"] is not None and a["acc"]["delta"]>=-g["max_role_or_size_top1_drop_pp"]
                    and a["subset_ce"]["delta"]<=g["max_role_or_size_legal_ce_increase"])
            cohorts.append(dict(comparison=name,subgroup=key,passed=bool(passed),
                                delta_top1_pp=a["acc"]["delta"],delta_ce=a["subset_ce"]["delta"]))
    checks["role_and_candidate_size_guards"]=all(x["passed"] for x in cohorts)
    return dict(status="CONDITIONAL GO" if all(checks.values()) else "STOP",checks=checks,subgroups=cohorts,
                full_network_authorized=False,generation_tested=False)


def main():
    assert SELECTION["checked_before_confirm"]
    tune=[prediction(p,"tune") for p in (1,2)]
    confirm=[prediction(p,f"confirm{p}") for p in (1,2)]
    assert not set(confirm[0]["groups_415"])&set(confirm[1]["groups_415"])
    merged=combine(*confirm)
    all_tables=[]
    for stage,data in (("tune1",tune[0]),("tune2",tune[1]),("confirm1",confirm[0]),
                       ("confirm2",confirm[1]),("confirm_pooled",merged)):
        for i,a in enumerate(ARMS):
            for group in SUBGROUPS:
                all_tables.append(dict(stage=stage,arm=a["label"],lambda_value=a["weight"],subgroup=group,
                                       **metrics(data,i,group)))
    csv_write("reports/P19_experiment_summary.csv",all_tables)
    a0=next(i for i,x in enumerate(ARMS) if x["label"]=="L0")
    a1=SELECTION["picked"]["L1"]["arm"]
    a2=SELECTION["picked"]["L2"]["arm"]
    comparisons={}
    for name,left,right in (("L2_vs_L0",a2,a0),("L2_vs_L1",a2,a1),("L1_vs_L0",a1,a0)):
        comparisons[name]={}
        for subset in SUBGROUPS:
            cols=["acc","top3","mrr","subset_ce","vocab_ce","mass","brier","vocab_brier","prob_gold","prob_vocab_gold"]
            if subset=="nontrivial":
                cols+=["ce_all_415"]
            comparisons[name][subset]={m:contrast(confirm,left,right,subset,m) for m in cols}
    dump("data/confirm_contrasts.json",comparisons)
    rank_views=real_gradient([tune[0],*confirm])
    result=decision(comparisons)
    dump("data/decision.json",result)
    dump("data/analysis_receipt.json",dict(selected_labels=[ARMS[i]["label"] for i in (a0,a1,a2)],
        train_count=[len(PANELS[f"train{p}"]) for p in (1,2)],tune=len(PANELS["tune"]),
        confirm_count=[len(PANELS[f"confirm{p}"]) for p in (1,2)],
        confirm_endpoints=len(merged["gold"]),confirm_nontrivial=int((merged["nlegal"]>=2).sum()),
        per_arm_prefix_rows=len(all_tables),gradient_groups=len(rank_views)))
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=="__main__":
    main()
