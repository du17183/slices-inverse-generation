"""EOS errors predicted from nested structure features and held-out groups."""
from collections import defaultdict
import csv
import gzip
import json
from statistics import mean

import numpy as np
from scipy.stats import kendalltau,rankdata,spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error,r2_score
from sklearn.model_selection import GridSearchCV,GroupKFold,cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer,StandardScaler

from common import DESIGN,HERE,ROOT,SYSTEMS,lines,load,records,write

S=DESIGN["eos"]
SEEDS=DESIGN["seeds"]
ARMS=("E0","E1","E2","E3")
BASE_GRAPH=("max_degree","mean_degree","degree_variance","degree_entropy","edge_duplicates",
            "endpoint_pairs","periodic_labels","periodic_edge_fraction","connected_components",
            "diameter_max_component","cycle_betti","pair_density","periodic_cycle_rank",
            "mean_legal_endpoint_count","q90_legal_endpoint_count","mean_uncovered_on_second")
AT_PREFIX=("coverage","uncovered","pending","components","possible_endpoints","translated_axes",
           "ready","native_eos")


def spline(x,fit):
    x=np.asarray(x,dtype=float)
    knots=np.unique(np.quantile(x[fit],[0,.25,.50,.75,1]))
    if len(knots)<2:
        return x[:,None]
    model=SplineTransformer(knots=knots[:,None],degree=3,extrapolation="linear")
    return model.fit(x[fit,None]).transform(x[:,None])


def features(rows,fit):
    nodes=np.array([r["n_atoms"] for r in rows])
    width=[r["length"] for r in rows]
    edges=[r["features"]["prefix100_edges"] for r in rows]
    groups=np.asarray([r["group"] for r in rows])
    e0=spline(nodes,fit)
    e1=np.column_stack([e0,spline(width,fit),spline(edges,fit)])
    extras=[[r["n_elements"],*(int(r["system"]==q) for q in SYSTEMS)] for r in rows]
    e2=np.c_[e1,np.asarray(extras,dtype=float)]
    names=[*BASE_GRAPH,*(f"prefix{t}_{name}" for t in (25,50,75,100) for name in AT_PREFIX)]
    mat=np.asarray([[r["features"][n] for n in names] for r in rows])
    return dict(E0=e0,E1=e1,E2=e2,E3=np.c_[e2,mat]),groups,nodes,names


def train_predict(x,y,train,val,groups):
    folds=GroupKFold(S["cv_folds"])
    model=GridSearchCV(make_pipeline(StandardScaler(),Ridge()),{"ridge__alpha":S["alphas"]},
                       cv=folds,scoring="neg_mean_absolute_error")
    model.fit(x[train],y[train],groups=groups[train])
    truth=y[val]
    fit=model.predict(x[val])
    oof=cross_val_predict(model.best_estimator_,x[train],y[train],groups=groups[train],cv=folds)
    return fit,oof,dict(alpha=model.best_params_["ridge__alpha"],r2=float(r2_score(truth,fit)),
                       mae=float(mean_absolute_error(truth,fit)),spearman=float(spearmanr(truth,fit).statistic),
                       pred_mean=float(fit.mean()),val_mean=float(truth.mean()),
                       train_oof_mae=float(mean_absolute_error(y[train],oof)))


def bootstrap_errors(base2,new2,base1,new1):
    n=len(base2)
    rng=np.random.default_rng(DESIGN["bootstrap_seed"])
    ix=rng.integers(n,size=(DESIGN["bootstrap_reps"],n))
    rel=1-new2[ix].mean(1)/base2[ix].mean(1)
    delta=(base1[ix]-new1[ix]).mean(1)
    return dict(n=n,partial_r2=float(1-new2.mean()/base2.mean()),partial_r2_ci=list(map(float,np.quantile(rel,[.025,.975]))),
                delta_mae=float(np.mean(base1-new1)),delta_mae_ci=list(map(float,np.quantile(delta,[.025,.975]))))


def centered_within_node_rank(y,dt,nodes):
    ranks_y=[]
    ranks_d=[]
    retained=[]
    for n in sorted(set(nodes)):
        use=np.flatnonzero(nodes==n)
        if len(use)<4:
            continue
        yv=rankdata(y[use])
        dv=rankdata(dt[use])
        if yv.std()==0 or dv.std()==0:
            continue
        ranks_y.extend((yv-yv.mean())/yv.std())
        ranks_d.extend((dv-dv.mean())/dv.std())
        retained.extend(use.tolist())
    e=np.asarray(ranks_y)*np.asarray(ranks_d)
    assert len(e)==len(retained)
    rng=np.random.default_rng(DESIGN["bootstrap_seed"])
    b=e[rng.integers(len(e),size=(DESIGN["bootstrap_reps"],len(e)))].mean(1)
    return dict(n=len(e),count_strata=sorted(set(int(nodes[i]) for i in retained)),rho=float(e.mean()),
        ci95=list(map(float,np.quantile(b,[.025,.975]))),
        basis="within exact node count standardized ranks of EOS residual and graph predicted increment")


def stability(groups,values):
    n=len(groups)
    size=int(np.ceil(.2*n))
    result=[]
    for i,j in ((42,43),(42,44),(43,44)):
        one,two=values[i],values[j]
        a=set(np.lexsort((groups,-one))[:size])
        b=set(np.lexsort((groups,-two))[:size])
        result.append(dict(seed_pair=[i,j],spearman=float(spearmanr(one,two).statistic),
             kendall=float(kendalltau(one,two).statistic),overlap_count=len(a&b),
             overlap_over_top20=float(len(a&b)/size),jaccard=float(len(a&b)/len(a|b)),
             top20_per_seed=size))
    return result


def summarize_labels(models):
    markers=("eos_nll","eos_wrong","eos_margin","eos_probability","eos_brier",
             "native_error","native_continue_error","c2_error","c2_continue_error","native_brier",
             "native_continue_brier","c2_brier","c2_continue_brier")
    s={}
    for seed,table in models.items():
        s[str(seed)]={}
        for split in ("train","val"):
            values=[r for r in table.values() if r["split"]==split]
            s[str(seed)][split]={}
            for label in markers:
                column=[r[label] for r in values if r[label] is not None]
                s[str(seed)][split][label]=dict(mean=mean(column),groups=len(column))
    return s


def offline(models):
    path=ROOT/"experiments/P21_condition_curriculum/data/graph_features.jsonl"
    entries=list(lines(path))
    train=np.array([r["split"]=="train" for r in entries])
    val=~train
    assert train.sum()==1903 and val.sum()==238
    mats,groups,nodes,names=features(entries,train)
    y={}
    ph={}
    metrics={}
    save=[]
    for s,table in models.items():
        y[s]=np.array([table[g]["eos_nll"] for g in groups])
        ph[s]={}
        metrics[str(s)]={}
        for name,x in mats.items():
            prediction,oof,stats=train_predict(x,y[s],train,val,groups)
            ph[s][name]=prediction
            metrics[str(s)][name]=stats
            for spl,tr,est in (("val",val,prediction),("train_oof",train,oof)):
                for rid,target,pred in zip(groups[tr],y[s][tr],est,strict=True):
                    save.append(dict(seed=s,arm=name,split=spl,group=rid,eos_nll=float(target),predicted=float(pred)))
    with (HERE/"data/eos_predictors.csv").open("x",newline="") as out:
        w=csv.DictWriter(out,fieldnames=list(save[0]))
        w.writeheader()
        w.writerows(save)
    old_err=np.stack([y[s][val]-ph[s]["E2"] for s in SEEDS])
    new_err=np.stack([y[s][val]-ph[s]["E3"] for s in SEEDS])
    added={s:ph[s]["E3"]-ph[s]["E2"] for s in SEEDS}
    obs={s:y[s][val] for s in SEEDS}
    predicted={s:ph[s]["E3"] for s in SEEDS}
    by_node={}
    simple=[]
    arrays=(np.mean(old_err**2,axis=0),np.mean(new_err**2,axis=0),np.mean(np.abs(old_err),axis=0),
            np.mean(np.abs(new_err),axis=0))
    for a,b in S["node_bins"]:
        pick=(a<=nodes[val])&(nodes[val]<=b)
        info=dict(nodes=[a,b],n=int(pick.sum()))
        if pick.sum()>=S["minimum_groups_in_stratum"]:
            info.update(bootstrap_errors(*(x[pick] for x in arrays)))
        by_node[f"{a}-{b}"]=info
    for n in sorted(set(nodes[val])):
        use=nodes[val]==n
        simple.append(dict(nodes=int(n),val_groups=int(use.sum()),
                           means=[dict(seed=s,eos_nll=float(y[s][val][use].mean())) for s in SEEDS]))
    pooled=bootstrap_errors(*arrays)
    pooled["by_seed"]={str(s):float(1-np.sum(new_err[i]**2)/np.sum(old_err[i]**2)) for i,s in enumerate(SEEDS)}
    rho=centered_within_node_rank(old_err.mean(0),np.stack(list(added.values())).mean(0),nodes[val])
    cross=dict(observed=stability(groups[val],obs),E3=stability(groups[val],predicted),
               closure_increment=stability(groups[val],added))
    decision=dict(practical_interval_pass=pooled["partial_r2"]>=S["partial_r2_floor"] and pooled["partial_r2_ci"][0]>0,
            direction_by_seed=all(x>0 for x in pooled["by_seed"].values()),
            within_node_rho_sign=rho["ci95"][0]>0,
            estimated_order_pass=all(r["spearman"]>=S["cross_seed_spearman"] and
                                 r["overlap_over_top20"]>=S["top20_overlap_floor"]
                                 for r in cross["observed"]+cross["closure_increment"]))
    status="GO" if all(decision.values()) else "STOP"
    write("data/eos_difficulty.json",dict(n_train=int(train.sum()),n_val=int(val.sum()),status=status,checks=decision,
        novel_columns=names,point_metrics=metrics,increment=pooled,by_node=by_node,exact_nodes=simple,
        stratified_rank=rho,stability=cross,teacher_summary=summarize_labels(models)))
    print("PASS: EOS node control, independent validation and seed order audit",flush=True)


def native_prefix_online():
    from constraints import Grammar
    from prefix_graph import PrefixGraph
    from common import vocab
    data=records()
    gram=Grammar(vocab())
    gold={}
    # At the first native-allowed prefix, both its identity and features are observable.
    for s in SEEDS:
        earliest={}
        with gzip.open(HERE/f"data/eos_positions_seed{s}.jsonl.gz","rt") as fd:
            for line in fd:
                r=json.loads(line)
                if r["native_allows"] and r["group"] not in earliest:
                    earliest[r["group"]]=r
        assert len(earliest)==2141
        gold[s]=earliest
    rows=[]
    for g,obs in gold[42].items():
        t=obs["t"]
        n_words=data[g]["words"][:t]
        p=PrefixGraph(gram,distances=False)
        p.feed(">")
        for token in n_words:
            p.feed(token)
        assert p.c2_eos
        n=len(p.symbols)
        extra=[len(p.current_cov)/n,p.components,p.lex.duplicates,int(np.count_nonzero(p.axis_counts)),
            float(p.degree[:n].var()),float(p.degree[:n].max()),len({a[2] for a in p.lex.keys}),
            sum(r!="ooo" for _,_,r in p.lex.keys)/len(p.lex.keys)]
        base=[n,t,len(p.lex.keys),len(set(p.symbols)),*(int(data[g]["system"]==q) for q in SYSTEMS)]
        rows.append(dict(group=g,split=data[g]["split"],base=base,extra=extra,t=t))
    groups=np.asarray([r["group"] for r in rows])
    train=np.asarray([r["split"]=="train" for r in rows])
    val=~train
    base=np.asarray([r["base"] for r in rows])
    x=np.c_[base,np.asarray([r["extra"] for r in rows])]
    errs=[[],[]]
    score={}
    for s,table in gold.items():
        assert all(r["t"]==table[r["group"]]["t"] for r in rows)
        y=np.asarray([table[r["group"]]["binary_target_nll"] for r in rows])
        score[str(s)]={}
        for i,h in enumerate((base,x)):
            pred,_,stats=train_predict(h,y,train,val,groups)
            errs[i].append(y[val]-pred)
            stats["gold_eos_count_among_val_first_legal"]=sum(int(table[g]["is_true_eos"]) for g in groups[val])
            score[str(s)][str(i)]=stats
    e0=np.stack(errs[0])
    e1=np.stack(errs[1])
    ci=bootstrap_errors(np.mean(e0**2,axis=0),np.mean(e1**2,axis=0),
                        np.abs(e0).mean(0),np.abs(e1).mean(0))
    write("data/first_native_prefix_online.json",dict(n_val=int(val.sum()),score=score,increment=ci,
        scope="observed first legal prefix, binary genuine-stop-or-continue NLL, no full suffix features",
        needs_real_generated_prefix_validation=True))
    print("PASS: causal first-native-prefix secondary diagnostic",flush=True)


if __name__=="__main__":
    models={s:{r["group"]:r for r in load(HERE/f"data/eos_groups_seed{s}.json")["groups"]} for s in SEEDS}
    offline(models)
    native_prefix_online()
