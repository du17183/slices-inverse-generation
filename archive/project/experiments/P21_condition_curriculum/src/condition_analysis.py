"""Grouped likelihood contrasts plus train-only interval and basis feasibility."""
from collections import Counter
import csv
import math

import numpy as np
from scipy.stats import rankdata,spearmanr
import torch

from common import DESIGN,HERE,KEYS,load,records,write

FAMILIES=("all","near","medium","far")


def interval_ci(x):
    x=np.asarray(x,dtype=np.float64)
    if not len(x):
        return dict(n=0,point=None,ci95=[None,None])
    rng=np.random.default_rng(DESIGN["contrast_bootstrap_seed"])
    samples=x[rng.integers(len(x),size=(DESIGN["bootstrap_n"],len(x)))].mean(1)
    return dict(n=len(x),point=float(x.mean()),ci95=list(map(float,np.percentile(samples,[2.5,97.5]))))


def response_row(row,family):
    vals=row["conditions"]
    true=vals[0]
    alternatives=[c for c in vals[1:] if family=="all" or c["name"].startswith(family)]
    if not (true["supported"] and alternatives):
        return None
    differences=np.array([c["nll"]-true["nll"] for c in alternatives])
    dist=np.array([c["label_abs_error"] for c in vals])
    nll=np.array([c["nll"] for c in vals])
    a=rankdata(dist)
    b=rankdata(nll)
    corr=np.corrcoef(a,b)[0,1] if a.std() and b.std() else 0.
    minimum=min(vals,key=lambda r:(r["nll"],r["label_abs_error"]))
    return dict(signed_nll=float(differences.mean()),true_nll=true["nll"],
                true_best=float(all(v>=-1.e-6 for v in differences)),
                rank=1+int((differences<-1.e-6).sum())+.5*int((np.abs(differences)<=1.e-6).sum()),
                win=float(np.mean((differences>1.e-6)+.5*(np.abs(differences)<=1.e-6))),
                tv=float(np.mean([c["tv"] for c in alternatives])),
                js=float(np.mean([c["js"] for c in alternatives])),
                centered_logit_rms=float(np.mean([c["centered_logit_rms"] for c in alternatives])),
                argmax_shift=float(np.mean([c["argmax_shift"] for c in alternatives])),
                eos_prob_shift=float(np.mean([c["eos_probability"]-true["eos_probability"] for c in alternatives])),
                n_candidates=len(alternatives)+1,median_abs_condition_error=float(np.median([c["label_abs_error"] for c in alternatives])),
                abs_attr_error_of_mle=minimum["label_abs_error"],within_crystal_distance_nll_corr=float(corr))


def response():
    rows=[]
    result={}
    for task in KEYS:
        model_rows={}
        root={}
        for seed in DESIGN["seeds"]:
            data=load(HERE/f"data/frozen_{task}_{seed}.json")
            root["support"]=data["scope"]
            model_rows[seed]={r["group"]:r for r in data["groups"]}
            assert len(model_rows[seed])==238
        ref=model_rows[42]
        root["source_rows"]=len(ref)
        root["unsupported"]=sum(not g["conditions"][0]["supported"] for g in ref.values())
        root["without_alternatives_any"]=sum(len(g["conditions"])==1 for g in ref.values())
        root["alternative_total_by_name"]=dict(Counter(c["name"] for r in ref.values() for c in r["conditions"][1:]))
        slices={
            "all":set(ref),
            "two_sided":{g for g,r in ref.items() if any(c["value"]<r["label"] for c in r["conditions"])
                         and any(c["value"]>r["label"] for c in r["conditions"])},
        }
        if task=="bandgap":
            slices["positive"]={g for g,r in ref.items() if r["label"]>0}
            slices["zero"]={g for g,r in ref.items() if r["label"]==0}
        root["effects"]={}
        for selection,groups in slices.items():
            root["effects"][selection]={}
            for family in FAMILIES:
                common={}
                for g in sorted(groups):
                    values=[response_row(model_rows[s][g],family) for s in DESIGN["seeds"]]
                    assert all(v is None for v in values) or all(v is not None for v in values)
                    if values[0] is None:
                        continue
                    per_seed=dict(zip(DESIGN["seeds"],values,strict=True))
                    common[g]=per_seed
                    for seed,v in per_seed.items():
                        rows.append(dict(task=task,slice=selection,family=family,group=g,seed=seed,**v))
                if not common:
                    continue
                keys=list(next(iter(common.values()))[42])
                metrics={}
                for key in keys:
                    grouped=[float(np.mean([v[s][key] for s in DESIGN["seeds"]])) for v in common.values()]
                    metrics[key]=interval_ci(grouped)
                    metrics[key]["seed_means"]={str(s):float(np.mean([v[s][key] for v in common.values()]))
                                                  for s in DESIGN["seeds"]}
                root["effects"][selection][family]=metrics
        result[task]=root
    with (HERE/"data/condition_group_summary.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write("data/condition_response.json",result)


def descriptors(c):
    values=np.asarray(c,dtype=float)
    return dict(n=len(values),min=float(values.min()),max=float(values.max()),mean=float(values.mean()),
                sd=float(values.std()),q=list(map(float,np.quantile(values,[.01,.10,.25,.50,.75,.90,.99]))),
                zeros=int((values==0).sum()),distinct=int(len(np.unique(values))))


def basis_trial(x,task):
    positive=x[x>0] if task=="bandgap" else x
    center=float(positive.mean())
    scale=float(positive.std())
    q=np.quantile(positive,np.linspace(.05,.95,8))
    assert len(np.unique(q))==8
    sigma=np.empty(8)
    sigma[0]=q[1]-q[0]
    sigma[-1]=q[-1]-q[-2]
    sigma[1:-1]=(q[2:]-q[:-2])/2
    sigma=np.maximum(sigma,.10*scale)
    out={}
    sample=np.unique(x)
    t=(sample-center)/scale
    bands=np.array([.25,.5,1.,2.])*np.pi
    phases=t[:,None]*bands
    fourier=np.c_[np.cos(phases),np.sin(phases)]
    rbf=np.exp(-.5*((sample[:,None]-q)/sigma)**2)
    z=t[:,None]*np.linspace(.5,1.5,8)+np.linspace(-1,1,8)
    mlp=z/(1+np.exp(-z))
    for method,v in (("A0_raw",sample[:,None]),("A1_silu_fixture",mlp),("A2_fourier",fourier),("A3_rbf",rbf)):
        sv=np.linalg.svd(v-v.mean(0),compute_uv=False)
        eigen=sv**2
        prob=eigen[eigen>0]/eigen.sum()
        out[method]=dict(shape=list(v.shape),numerical_rank=int(np.linalg.matrix_rank(v-v.mean(0))),
                         effective_rank=float(np.exp(-np.sum(prob*np.log(prob)))),
                         frac_zero_norm_rows=float(np.mean(np.linalg.norm(v,axis=1)<1.e-8)))
    out["A2_fourier"]["alias_period_raw_units"]=8*scale
    out["A3_rbf"]["centers"]=q.tolist()
    out["A3_rbf"]["widths"]=sigma.tolist()
    out["A1_A2_A3_residual_parameter_count"]=[8*512+16,8*512,8*512]
    out["train_center_scale"]=[center,scale]
    out["bandgap_zero_atom_separate_in_train_statistics"]=(task=="bandgap")
    return out


def interval_trial(data):
    setup=DESIGN["interval"]
    summary={}
    output=[]
    all_properties={}
    for task in KEYS:
        train=np.array([r[task] for r in data.values() if r["split"]=="train"])
        ref=train[train>0] if task=="bandgap" else train
        low,high=np.quantile(ref,[.01,.99])
        if task=="bandgap":
            low=0.
        sorted_train=np.sort(train)
        train_rows=[r for r in data.values() if r["split"]=="train"]
        all_properties[task]={s:descriptors([r[task] for r in data.values() if r["split"]==s]) for s in ("train","val")}
        all_properties[task]["basis"]=basis_trial(train,task)
        rows=[]
        for r in train_rows:
            y=r[task]
            for width in setup["widths"]:
                for x in setup["anchor_shifts"]+([0.] if task=="bandgap" and y==0 else []):
                    a=y-x*width
                    b=a+width
                    assert a-1.e-10<=y<=b+1.e-10
                    n=int(np.searchsorted(sorted_train,b,"right")-np.searchsorted(sorted_train,a,"left"))
                    status=("OUTSIDE_TRAIN_SUPPORT" if a<low or b>high else
                            "TOO_FEW_DISTINCT_GROUPS" if n<setup["min_support"] else "PASS")
                    row=dict(task=task,group=r["group"],label=y,window_low=a,window_high=b,width=width,
                             position=x,train_support=n,status=status,boundary_sensitivity=x==0.)
                    rows.append(row)
        main=[r for r in rows if not r["boundary_sensitivity"]]
        ids={r["group"] for r in main if r["status"]=="PASS"}
        all_ids={r["group"] for r in rows if r["status"]=="PASS"}
        distinct_windows={(round(r["window_low"],10),round(r["window_high"],10))
                          for r in main if r["status"]=="PASS"}
        by_width={}
        for w in setup["widths"]:
            subset=[r for r in main if r["width"]==w]
            passed=[r for r in subset if r["status"]=="PASS"]
            by_width[str(w)]=dict(attempts=len(subset),pass_count=len(passed),
                distinct_groups=len({r["group"] for r in passed}),
                distinct_intervals=len({(round(r["window_low"],10),round(r["window_high"],10)) for r in passed}),
                support_quantiles=list(map(float,np.quantile([r["train_support"] for r in passed],[.05,.50,.95]))))
        summary[task]=dict(allowed_edges=list(map(float,(low,high))),train_groups=len(train),main_proposals=len(main),
            main_reason_counts=dict(Counter(r["status"] for r in main)),main_unique_groups=len(ids),
            main_unique_intervals=len(distinct_windows),boundary_count=sum(r["boundary_sensitivity"] for r in rows),
            unique_groups_with_boundary=len(all_ids),by_width=by_width)
        output.extend(rows)
    with (HERE/"data/interval_candidates_train.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    write("data/encoding_and_intervals.json",dict(stats=all_properties,intervals=summary))


def contract_test():
    torch.random.default_generator.manual_seed(2112301)
    c=torch.linspace(-3,5,24,dtype=torch.float64)
    low=c.clone()
    high=c.clone()
    q=torch.nn.Linear(1,512).double()
    w=torch.nn.Linear(9,512,bias=False).double()
    m=(low+high)/2
    width=high-low
    z=m[:,None]
    phi=torch.exp(-.5*(z-torch.linspace(-3,4,8,dtype=torch.float64))**2)
    residual=w(torch.cat((phi,torch.log1p(width[:,None])),-1))
    result=q(z)+torch.log1p(width[:,None])*residual
    delta=(result-q(c[:,None])).abs().max().item()
    assert delta==0. and torch.isfinite(result).all()
    assert not torch.cuda.is_initialized()
    write("data/interval_contract.json",dict(zero_width_max_abs_difference=delta,
                                           tested_values=24,trained_weights=False))


if __name__=="__main__":
    response()
    interval_trial(records())
    contract_test()
    print("PASS: condition strata and paired uncertainty, fixed basis and train-only intervals")
