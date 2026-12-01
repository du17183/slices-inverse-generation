"""Fixed lightweight CPU models and structure-clustered validation."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.linear_model import Ridge, SGDClassifier
from sklearn.metrics import (average_precision_score,brier_score_loss,f1_score,
                             roc_auc_score)

from common import HERE,dump

ARMS=("P0","P1","P2")
CONFIG=json.loads((HERE/"configs/probe_solver.json").read_text())
SUMMARY=[]
MASK=np.uint32(1)<<np.arange(20,dtype=np.uint32)


def load():
    graph=[]
    text=[]
    meta=[]
    for shard in sorted((HERE/"data/shards").iterdir()):
        T=sparse.load_npz(shard/"P0_text.npz")
        G=sparse.load_npz(shard/"P1_graph.npz")
        with gzip.open(shard/"prefix_labels.jsonl.gz","rt") as f:
            labels=[json.loads(line) for line in f]
        assert T.shape[0]==G.shape[0]==len(labels)
        meta.extend(labels)
        graph.append(G)
        text.append(T)
    assert len({r["group"] for r in meta})==2141
    return sparse.vstack(text,format="csr"),sparse.vstack(graph,format="csr"),meta


def model_artifact(name,arm,model,**arrays):
    parameters=dict(coef=model.coef_, intercept=model.intercept_)
    if hasattr(model,"classes_"):
        parameters["classes"]=model.classes_
    np.savez_compressed(HERE/"data/models"/f"{name}_{arm}.npz",**parameters,**arrays)


def arm_input(T,G,arm,select):
    if arm=="P0":
        return T[select]
    if arm=="P1":
        return G[select]
    return sparse.hstack((T[select],G[select]),format="csr")


def reduction(g,estimates):
    ids,info=np.unique(g,return_inverse=True)
    return ids,np.bincount(info,weights=estimates)/np.bincount(info)


def ci(a,reps=None):
    if reps is None:
        reps=CONFIG["bootstrap_repetitions"]
    g=np.random.default_rng(CONFIG["bootstrap_seed"])
    sims=a[g.integers(0,len(a),size=(reps,len(a)))].mean(1)
    lo,hi=np.quantile(sims,[.025,.975])
    return dict(estimate=float(a.mean()),lo=float(lo),hi=float(hi),groups=len(a))


def endpoint_score(y,prob):
    est=prob.argmax(axis=1)
    correct=(est==y).astype(float)
    xent=-np.log(np.maximum(prob[np.arange(len(y)),y],1e-12))
    top3=np.any(np.argsort(prob,axis=1)[:,-3:]==y[:,None],axis=1)
    return (dict(accuracy=float(correct.mean()),macro_f1=float(f1_score(y,est,labels=np.arange(20),average="macro",zero_division=0)),
                 top3=float(top3.mean()),ce=float(xent.mean())),correct,xent)


def endpoints(T,G,R,base):
    contrasts={}
    arrays={k:np.asarray([r[k] for r in R]) for k in ("role","endpoint","mask_bits","group")}
    for code,name in ((1,"endpoint_U"),(2,"endpoint_V")):
        fit=(arrays["role"]==code)&base["train"]
        test=(arrays["role"]==code)&base["val"]
        Y=arrays["endpoint"]
        y=Y[test]
        group=arrays["group"][test]
        bits=arrays["mask_bits"][test].astype(np.uint32)
        legal=(bits[:,None]&MASK[None])!=0
        assert np.all(legal[np.arange(len(y)),y]) and (legal.sum(1)>0).all()
        observed={}
        for arm in ARMS:
            mdl=SGDClassifier(**CONFIG["classification"],n_jobs=6)
            mdl.fit(arm_input(T,G,arm,fit),Y[fit])
            p0=mdl.predict_proba(arm_input(T,G,arm,test))
            raw=np.full((len(y),20),1e-12,dtype=np.float64)
            raw[:,mdl.classes_]=p0
            raw/=raw.sum(1,keepdims=True)
            masked=raw*legal
            masked/=masked.sum(1,keepdims=True)
            for mode,p in (("all_indices",raw),("shared_C2_candidates",masked)):
                metrics,acc,loss=endpoint_score(y,p)
                SUMMARY.append(dict(task=name,model=arm,subgroup=mode,validation_n=len(y),**metrics))
                observed[arm,mode]=(acc,loss)
            model_artifact(name,arm,mdl,prob_raw=raw,prob_C2=masked,group=group,y=y,mask_bits=bits)
            print(name,arm,len(y),metrics,flush=True)
        structure={}
        for mode in ("all_indices","shared_C2_candidates"):
            a,l=observed["P0",mode]
            b,m=observed["P2",mode]
            group_id,delta_acc=reduction(group,b-a)
            _,delta_ce=reduction(group,l-m)
            structure[mode]=dict(accuracy_pp=ci(100*delta_acc),ce_nats=ci(delta_ce))
            if mode=="shared_C2_candidates":
                contrasts[name]=(group_id,delta_acc,delta_ce)
        dump(f"data/{name}_contrasts.json",structure)
    keys=list(contrasts)
    common=set(contrasts[keys[0]][0])&set(contrasts[keys[1]][0])
    pooled_acc=[]
    pooled_ce=[]
    for group in sorted(common):
        values=[]
        for name in keys:
            ids,a,b=contrasts[name]
            j=np.searchsorted(ids,group)
            values.append((a[j],b[j]))
        t=np.asarray(values)
        pooled_acc.append(t[:,0].mean())
        pooled_ce.append(t[:,1].mean())
    assert len(common)==238
    all_effects=dict(ce_nats=ci(np.asarray(pooled_ce)),
                    accuracy_pp=ci(100*np.asarray(pooled_acc)),n_role_pairs=len(common))
    dump("data/primary_effect.json",all_effects)


def binary_score(y,s):
    bins=np.minimum((s*10).astype(np.int64),9)
    gap=0.
    for k in range(10):
        selected=bins==k
        if selected.any():
            gap+=selected.mean()*abs(s[selected].mean()-y[selected].mean())
    return dict(auroc=float(roc_auc_score(y,s)) if len(np.unique(y))>1 else None,
                auprc=float(average_precision_score(y,s)) if y.any() else None,
                f1=float(f1_score(y,s>=.5,zero_division=0)),
                brier=float(brier_score_loss(y,s)),ece_10=float(gap),
                positive_n=int(y.sum()))


def binaries(T,G,R,base):
    group=np.asarray([r["group"] for r in R])
    for name in ("native_eos","edge_adds_coverage"):
        target=np.asarray([r[name] for r in R])
        fit=base["train"]&(target>=0)
        test=base["val"]&(target>=0)
        labels=target[test]
        parts={"all_observable_prefixes":np.ones(len(labels),dtype=bool)}
        if name=="native_eos":
            parts["edge_boundary"]=np.asarray([r["phase"]=="edge" for r in R])[test]
            parts["C2_EOS_available"]=np.asarray([r["c2_eos"] for r in R],dtype=bool)[test]
        preds={}
        for arm in ARMS:
            mdl=SGDClassifier(**CONFIG["classification"])
            mdl.fit(arm_input(T,G,arm,fit),target[fit])
            probs=mdl.predict_proba(arm_input(T,G,arm,test))[:,1]
            preds[arm]=probs
            for k,v in parts.items():
                scores=binary_score(labels[v],probs[v])
                SUMMARY.append(dict(task=name,model=arm,subgroup=k,validation_n=int(v.sum()),**scores))
            model_artifact(name,arm,mdl,prob=probs,y=labels,group=group[test])
            print(name,arm,len(labels),flush=True)
        compare={}
        for k,v in parts.items():
            diff=(preds["P0"][v]-labels[v])**2-(preds["P2"][v]-labels[v])**2
            ids,loss=reduction(group[test][v],diff)
            compare[k]=ci(loss)
        dump(f"data/{name}_contrasts.json",compare)


def closure(T,G,R,base):
    fit=base["train"]
    test=base["val"]
    stats={}
    group=np.asarray([r["group"] for r in R])[test]
    for name in ("tokens_to_first_legal","edges_to_first_legal"):
        actual=np.array([r[name] for r in R],dtype=np.float32)
        labels=actual[test]
        err={}
        for arm in ARMS:
            mdl=Ridge(**CONFIG["ridge"])
            mdl.fit(arm_input(T,G,arm,fit),actual[fit])
            y=np.clip(mdl.predict(arm_input(T,G,arm,test)),0,415)
            err[arm]=np.abs(y-labels)
            SUMMARY.append(dict(task=name,model=arm,subgroup="observed_suffix",validation_n=len(labels),
                                mae=float(err[arm].mean()),rmse=float(np.sqrt(np.mean((y-labels)**2)))))
            model_artifact(name,arm,mdl,estimate=y,truth=labels,group=group)
        _,v=reduction(group,err["P0"]-err["P2"])
        stats[name]=ci(v)
        print(name,len(labels),stats[name],flush=True)
    dump("data/closure_contrasts.json",stats)


def counts(R):
    out={}
    for split in ("train","val"):
        rows=[r for r in R if r["split"]==split]
        predicted=[r for r in rows if r["can_predict"]]
        initial=[r for r in rows if r["consumed"]==0]
        controls=[r for r in predicted if r["c2_eos"]]
        q=dict(groups=len(initial),prefix_rows=len(rows),prediction_positions=len(predicted),
               endpoint_U=sum(r["role"]==1 for r in predicted),endpoint_V=sum(r["role"]==2 for r in predicted),
               declared_reference_failures=sum(r["references_declared"]==0 for r in predicted),
               c2_eos_n=len(controls),native_eos_under_C2=sum(r["native_eos"] for r in controls),
               native_positive_total=sum(r["native_eos"] for r in predicted),
               irrecoverable_positions=sum(r["impossible"] for r in predicted),
               groups_extend_after_first_legal=sum(r["logged_edges_after_first_legal"]>0 for r in initial),
               median_edges_logged_beyond_first=float(np.median([r["logged_edges_after_first_legal"] for r in initial])),
               max_edges_logged_beyond_first=max(r["logged_edges_after_first_legal"] for r in initial))
        out[split]=q
    dump("data/dataset_summary.json",out)


def main():
    T,G,R=load()
    counts(R)
    use=np.array([bool(r["can_predict"]) for r in R])
    base={name:np.asarray([r["split"]==name for r in R])&use for name in ("train","val")}
    (HERE/"data/models").mkdir()
    endpoints(T,G,R,base)
    binaries(T,G,R,base)
    closure(T,G,R,base)
    with (HERE/"reports/P18_experiment_summary.csv").open("x",newline="") as f:
        fields=list(dict.fromkeys(x for row in SUMMARY for x in row))
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(SUMMARY)
    print("PASS: frozen val outputs, clustered intervals and model receipts",flush=True)


if __name__=="__main__":
    main()
