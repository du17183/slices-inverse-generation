"""Length controls, group cross-validation, and independent historical checks."""
from collections import Counter,defaultdict
import csv
from statistics import mean

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score,roc_auc_score
from sklearn.model_selection import GridSearchCV,GroupKFold,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer,StandardScaler

from common import DESIGN,HERE,lines,load,write

SPEC=DESIGN["graph"]
SEEDS=DESIGN["seeds"]
METRICS=("nll","endpoint_error","tok_error","eos_error","eos_nll")


def spline(x,fit):
    value=np.asarray(x,dtype=float)[:,None]
    phi=SplineTransformer(n_knots=SPEC["length_knots"],degree=3,knots="quantile",extrapolation="linear")
    return phi.fit(value[fit]).transform(value)


def predictors(rows,fit):
    x=spline([r["length"] for r in rows],fit)
    cols=sorted(k for k in rows[0]["features"] if "remaining_slack" not in k and "logged_tokens_to_eos" not in k)
    g=np.asarray([[r["features"][k] for k in cols] for r in rows],dtype=float)
    s=np.asarray([[r["n_atoms"],r["n_elements"],*[int(r["system"]==q) for q in
                    ("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")]]
                    for r in rows],dtype=float)
    return dict(P0=x,P1=g,P2=np.c_[x,g],S0=np.c_[x,s],S2=np.c_[x,s,g]),cols


def grouped_ci(sse_base,sse_new):
    rng=np.random.default_rng(DESIGN["contrast_bootstrap_seed"])
    n=len(sse_base)
    inds=rng.integers(0,n,(DESIGN["bootstrap_n"],n))
    base=sse_base[inds].mean(1)
    delta=(base-sse_new[inds].mean(1))/base
    return dict(point=float(1-sse_new.mean()/sse_base.mean()),
                ci95=list(map(float,np.quantile(delta,[.025,.975]))),n=n)


def cv_regression(x,y,train,val,groups):
    # X feature basis is train-only and unsupervised. Scaling is inside the CV pipeline.
    fit=GridSearchCV(make_pipeline(StandardScaler(),Ridge()),{"ridge__alpha":SPEC["ridge_alpha"]},
                     cv=GroupKFold(SPEC["folds"]),scoring="neg_mean_absolute_error")
    fit.fit(x[train],y[train],groups=groups[train])
    pred=fit.predict(x[val])
    oof=cross_val_predict(fit.best_estimator_,x[train],y[train],groups=groups[train],cv=GroupKFold(SPEC["folds"]))
    return pred,oof,fit.best_params_["ridge__alpha"]


def auc(y,s):
    return float(roc_auc_score(y,s)) if np.unique(y).size>1 else None


def teacher():
    features=list(lines(HERE/"data/graph_features.jsonl"))
    groups=np.array([r["group"] for r in features])
    fit=np.array([r["split"]=="train" for r in features])
    val=~fit
    assert fit.sum()==1903 and val.sum()==238
    matrices,names=predictors(features,fit)
    saved=[]
    error_cache=defaultdict(dict)
    truth={}
    result={}
    diagnostics={}
    for metric in METRICS:
        result[metric]={}
        for seed in SEEDS:
            res={r["group"]:r for r in load(HERE/f"data/frozen_joint_{seed}.json")["groups"]}
            y=np.array([res[g][metric] for g in groups])
            truth[metric,seed]=y[val]
            cut=np.quantile(y[fit],.75)
            harder=y[val]>cut if metric=="eos_error" else y[val]>=cut
            if metric=="eos_error":
                harder=y[val].astype(int)
            rated={}
            for name,x in matrices.items():
                pred,oof,p_alpha=cv_regression(x,y,fit,val,groups)
                rated[name]=dict(alpha=p_alpha,val_mae=float(mean_absolute_error(y[val],pred)),
                    val_r2=float(r2_score(y[val],pred)),val_auc=auc(harder,pred),
                    cv_train_mae=float(mean_absolute_error(y[fit],oof)),cv_train_r2=float(r2_score(y[fit],oof)),
                    threshold_for_auc=float(cut))
                error_cache[metric,seed][name]=(y[val]-pred)**2
                saved.extend(dict(metric=metric,seed=seed,arm=name,split="val",
                                   group=g,truth=float(value),prediction=float(estimate))
                              for g,value,estimate in zip(groups[val],y[val],pred,strict=True))
                if metric=="nll" and name in ("P0","P1","P2"):
                    saved.extend(dict(metric=metric,seed=seed,arm=name,split="train_oof",
                                      group=g,truth=float(value),prediction=float(estimate))
                                 for g,value,estimate in zip(groups[fit],y[fit],oof,strict=True))
            result[metric][str(seed)]=rated
        paired={}
        for left,right in (("P2","P0"),("S2","S0")):
            base_e=np.stack([error_cache[metric,s][right] for s in SEEDS])
            new_e=np.stack([error_cache[metric,s][left] for s in SEEDS])
            pooled=grouped_ci(base_e.mean(0),new_e.mean(0))
            pooled["by_seed"]=[float(1-n.mean()/b.mean()) for b,n in zip(base_e,new_e,strict=True)]
            paired[f"{left}_vs_{right}"]=pooled
        result[metric]["contrasts"]=paired
        if metric=="nll":
            rows=[r for r in saved if r["metric"]==metric and r["split"]=="val" and r["arm"]=="P2"]
            arrays=[np.array([r["prediction"] for r in rows if r["seed"]==s]) for s in SEEDS]
            diagnostics["seed_pairs"]=[]
            for i,j in ((0,1),(0,2),(1,2)):
                diagnostics["seed_pairs"].append(dict(seeds=[SEEDS[i],SEEDS[j]],
                    predicted_spearman=float(spearmanr(arrays[i],arrays[j]).statistic),
                    observed_spearman=float(spearmanr(truth[metric,SEEDS[i]],truth[metric,SEEDS[j]]).statistic)))
    sample=np.mean([np.array([r["truth"] for r in saved if r["seed"]==s and r["metric"]=="nll" and
                                   r["arm"]=="P2" and r["split"]=="train_oof"]) for s in SEEDS],axis=0)
    diagnostics["train_feature_screen"]=[]
    for i,name in enumerate(names):
        z=matrices["P1"][fit,i]
        Spear=float(spearmanr(z,sample).statistic) if len(np.unique(z))>1 else None
        diagnostics["train_feature_screen"].append(dict(feature=name,median=float(np.median(z)),
                      minimum=float(z.min()),maximum=float(z.max()),spearman_nll=Spear))
    with (HERE/"data/teacher_models_predictions.csv").open("x",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(saved[0]));w.writeheader();w.writerows(saved)
    write("data/teacher_metrics.json",dict(result=result,diagnostics=diagnostics,n_train=int(fit.sum()),n_val=int(val.sum())))
    print("PASS: length-only versus joint graph models",flush=True)


def auc_difference_ci(y,base,add,g):
    # Resample original generation batches, preserving within-batch dependence.
    rng=np.random.default_rng(DESIGN["contrast_bootstrap_seed"])
    names=np.unique(g)
    units=[np.flatnonzero(g==k) for k in names]
    out=[]
    for _ in range(DESIGN["bootstrap_n"]):
        parts=np.concatenate([units[i] for i in rng.integers(len(units),size=len(units))])
        if len(np.unique(y[parts]))>1:
            out.append(roc_auc_score(y[parts],add[parts])-roc_auc_score(y[parts],base[parts]))
    return dict(point=auc(y,add)-auc(y,base),ci95=list(map(float,np.quantile(out,[.025,.975]))),
                 valid_repetitions=len(out),groups=len(names))


def history_design(rows,t,use_length,fit_rows=None):
    raw=np.array([r["final_length"] for r in rows])
    feat=sorted(rows[0]["observations"][str(t)])
    spec=[(r["stage"],r["task"],str(r["train_seed"]),r["labels"]["system"]) for r in rows]
    distinct=[sorted({row[i] for row in spec}) for i in range(len(spec[0]))]
    meta=[[int(row[i]==v) for i,types in enumerate(distinct) for v in types] for row in spec]
    graph=np.asarray([[r["observations"][str(t)][k] for k in feat] for r in rows],dtype=float)
    if use_length:
        baseline=np.column_stack([spline(raw,np.ones(len(raw),dtype=bool) if fit_rows is None else fit_rows),meta])
    else:
        baseline=np.asarray(meta,dtype=float)
    return dict(P0=baseline,P1=np.c_[meta,graph],P2=np.c_[baseline,graph])


def oof_classifier(x,y,groups):
    out=np.zeros(len(y))
    params=[]
    layer=GroupKFold(SPEC["folds"])
    for train,val in layer.split(x,y,groups):
        package=make_pipeline(StandardScaler(),LogisticRegression(max_iter=500))
        tune=GridSearchCV(package,{"logisticregression__C":SPEC["logistic_c"]},cv=GroupKFold(3),scoring="neg_log_loss")
        tune.fit(x[train],y[train],groups=groups[train])
        out[val]=tune.predict_proba(x[val])[:,1]
        params.append(tune.best_params_["logisticregression__C"])
    return out,params


def history():
    source=list(lines(HERE/"data/history_features.jsonl"))
    by_source=defaultdict(Counter)
    for r in source:
        by_source[f"{r['stage']}:{r['arm']}"][r["classification"]]+=1
    inputs=[r for r in source if r["arm"]=="C0"]
    by_cut={}
    for t in SPEC["historical_steps"]:
        rows=[r for r in inputs if str(t) in r["observations"]]
        by_cut[str(t)]=dict(n=len(rows),out_of=len(inputs),failure=int(sum(not r["reasonable"] for r in rows)),
                           per_stage=dict(Counter(r["stage"] for r in rows)))
    t=SPEC["primary_history_step"]
    rows=[r for r in inputs if str(t) in r["observations"]]
    groups=np.array([r["group"] for r in rows])
    matrix=history_design(rows,t,True)
    outcomes=dict(unreasonable=np.asarray([not r["reasonable"] for r in rows],dtype=int),
                  early_eos=np.asarray([r["classification"]=="EARLY_EOS_UNCOVERED" for r in rows],dtype=int))
    capture={}
    table=[]
    for endpoint,y in outcomes.items():
        core={}
        args={}
        for k,x in matrix.items():
            score,val=oof_classifier(x,y,groups)
            core[k]=score
            args[k]=val
        contrast=auc_difference_ci(y,core["P0"],core["P2"],groups)
        capture[endpoint]=dict(n=len(y),cases=int(y.sum()),auc={k:auc(y,p) for k,p in core.items()},
                              contrast=contrast,inner_C=args)
        for stage in ("P14","P15","P16"):
            is_stage=np.array([r["stage"]==stage for r in rows])
            capture[endpoint][stage]={k:auc(y[is_stage],p[is_stage]) for k,p in core.items()}
        if endpoint=="unreasonable":
            no_future=history_design(rows,t,False)
            p0,_=oof_classifier(no_future["P0"],y,groups)
            p2,_=oof_classifier(no_future["P2"],y,groups)
            capture[endpoint]["diagnostic_without_final_length"]={
                "P0":auc(y,p0),"P2":auc(y,p2),"delta":auc(y,p2)-auc(y,p0)}
        table.extend(dict(endpoint=endpoint,stage=r["stage"],request=r["request"],batch=r["group"],
                          index_in_batch=r["position"],classification=r["classification"],length=r["final_length"],
                          label=int(y[j]),**{k:float(p[j]) for k,p in core.items()}) for j,r in enumerate(rows))
    with (HERE/"data/history_oof.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(table[0]));w.writeheader();w.writerows(table)
    write("data/history_metrics.json",dict(n_all=len(source),n_c0=len(inputs),source_counts=dict(by_source),
          prefix_coverage=by_cut,primary_step=t,replay_overlap=load(HERE/"data/history_reconciliation.json"),
          fixed_properties_within_task=True,metrics=capture))
    print("PASS: historical generation batch-grouped comparisons",flush=True)


if __name__=="__main__":
    teacher()
    history()
