"""Fixed lightweight probes with grouped validation and separated offline controls."""
import argparse
from collections import Counter,defaultdict
from itertools import product
import json
import time

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, f1_score, r2_score
from scipy.stats import spearmanr

from common53 import DATA, dump, readlines, writer
from features53 import candidate_features, graph_summary
from graph53 import basis_rank, forest_cycles, normalize
from prefix53 import grammar,commit_events

IMAGES=list(product((-1,0,1),repeat=3))
IDX={x:i for i,x in enumerate(IMAGES)}
LOOP_OK=np.array([x<=tuple(-i for i in x) for x in IMAGES])
RNG=530042
ARMS=("Composition","Count","Graph","B3","Offline-B0","Offline-B0+Graph")

def features(p,c,t):
    for u,v,fx in candidate_features(p,c):
        if t is not None:
            f=dict(final_edges=t["final_edges"],full_tokens=t["full_tokens"])
            fx.update({"Offline-B0":dict(fx["Count"],**f),"Offline-B0+Graph":dict(fx["Graph"],**f)})
        yield (u,v),fx

def corpus():
    originals={}
    variants=[]
    for r in readlines(DATA/"graphs_and_witnesses.jsonl.gz"):
        if r["status"]=="CANONICAL_PROBE":
            originals[r["group"]]=r
        elif r["status"]=="UNIQUE" and r["split"]=="val":
            variants.append(r)
    targets={r["key"]:r for r in readlines(DATA/"future_relation_targets.jsonl.gz")}
    XX={a:[] for a in ARMS}; yy=[]; tr=[]; ev=[]; gs=[]; img=[]; multi=[]; ids=[]; cases=[]
    family={}
    for p in readlines(DATA/"prefix_state_manifest.jsonl.gz"):
        c=originals[p["group"]]
        if p["view"]!=c["view"]:
            continue
        r=targets[p["key"]]
        # Inputs were materialized without these label keys. Final counts are reserved for offline arms.
        assert not any(k in p for k in ("remaining","final_edges","full_tokens","final_nodes","final_components"))
        counts=defaultdict(dict)
        for (u,v,*n),m in r["remaining"]:
            counts[u,v][tuple(n)]=m
        pidx=len(yy)
        for pair,x in features(p,c,r):
            for a in ARMS:
                XX[a].append(x[a])
            k=counts[pair]
            yy.append(bool(k));img.append([k.get(t,0) for t in IMAGES]);multi.append(sum(k.values())>1)
            tr.append(p["split"]=="train");ev.append(p["event"]);gs.append(p["group"]);ids.append(pair)
        tail=p["committed"]+[list(key) for key,m in r["remaining"] for _ in range(m)]
        n=len(p["symbols"]);p_rank=basis_rank(forest_cycles(n,p["committed"]));full_rank=basis_rank(forest_cycles(n,tail))
        graph=graph_summary(p)[-1]
        base={f"el:{el}":m/n for el,m in Counter(p["symbols"]).items()}
        base.update(n=n,k=p["event"],system=c["material_system"],v=c["eform"],length=p["index"],coverage=len(p["coverage"]))
        cases.append(dict(group=p["group"],key=p["key"],event=p["event"],train=p["split"]=="train",
            first=pidx,stop=len(yy),merges=p["components"]-r["final_components"],rank_growth=full_rank-p_rank,
            features={"Count":base,"B3":dict(base,**graph),"Offline-B0":dict(base,edges=r["final_edges"],length_final=r["full_tokens"]),
            "Offline-B0+Graph":dict(base,**graph,edges=r["final_edges"],length_final=r["full_tokens"])}))
        if p["split"]=="val" and p["event"]==8:
            family[p["group"]]=p,c,(pidx,len(yy))
    return (XX,np.array(yy),np.array(img,dtype=np.uint8),np.array(multi),np.asarray(tr),np.asarray(ev),
            np.asarray(gs),np.asarray(ids),cases,family,variants)

def encoder(rows,tr):
    vec=DictVectorizer()
    vec.fit([rows[i] for i in np.flatnonzero(tr)])
    a=vec.transform(rows)
    scaler=StandardScaler(with_mean=False).fit(a[tr])
    return vec,scaler,scaler.transform(a)

def logit(x,y):
    if len(np.unique(y))==1:
        return float(y.mean())
    return LogisticRegression(C=1.,solver="liblinear",max_iter=200,random_state=RNG).fit(x,y)

def infer(m,x):
    if isinstance(m,float):
        return np.full(x.shape[0],m)
    return m.predict_proba(x)[:,1]

def slices_for(caseelems):
    return [slice(z["first"],z["stop"]) for z in caseelems]

def score(y,p,vs):
    def pair(z):
        a,b=y[z],p[z]
        return (float(average_precision_score(a,b)) if a.any() else None,
                float(f1_score(a,b>=.5,zero_division=0)),float(np.array_equal(a,b>=.5)),
                float((-np.log(np.where(a,b,1-b).clip(1e-8,1))).mean()))
    relevant=[pair(z) for z in vs]
    aps=[x[0] for x in relevant if x[0] is not None]
    truth=np.concatenate([y[z] for z in vs])
    prob=np.concatenate([p[z] for z in vs])
    hit=prob>=.5
    if prob.size==0: return {}
    error=0
    for a,b in zip(np.arange(10)/10,np.arange(1,11)/10,strict=True):
        v=(prob>=a)&(prob<(b if b<1 else 1.000000001))
        if v.any():
            error+=v.mean()*abs(prob[v].mean()-truth[v].mean())
    cols=list(zip(*relevant))
    return dict(macro_ap=float(np.mean(aps)) if aps else None,ap_groups=len(aps),
      micro_ap=float(average_precision_score(truth,prob)) if truth.any() else None,
      macro_f1=float(np.mean(cols[1])),micro_f1=float(f1_score(truth,hit,zero_division=0)),
      exact=float(np.mean(cols[2])),group_nll=float(np.mean(cols[3])),brier=float(np.mean((prob-truth)**2)),
      ECE=float(error),positives=int(truth.sum()),candidates=len(truth),groups=len(vs))

def inference_ap(y,a,b,cases):
    differences=[]; losses=[]
    for z in slices_for(cases):
        t=y[z];v,w=a[z],b[z]
        if t.any():
            differences.append(average_precision_score(t,v)-average_precision_score(t,w))
        losses.append(np.mean(-np.log(np.where(t,v,1-v).clip(1e-8,1))+np.log(np.where(t,w,1-w).clip(1e-8,1))))
    da=np.asarray(differences)
    de=np.asarray(losses)
    rng=np.random.default_rng(RNG)
    d=rng.choice(da,size=(2000,len(da))).mean(1)
    perm=(de*rng.choice((-1,1),size=(5000,len(de)))).mean(1)
    return dict(delta_macro_AP=float(da.mean()),ci=np.quantile(d,[.025,.975]).tolist(),
                group_NLL_delta=float(de.mean()),signflip_p=float((1+(abs(perm)>=abs(de.mean())).sum())/5001),
                positive_truth_groups=len(da),groups=len(de))

def img_score(y,p,ids,cases):
    by_case=[];all_y=[];all_p=[]
    for c in cases:
        z=slice(c["first"],c["stop"])
        mask=np.where((ids[z,0]==ids[z,1])[:,None],LOOP_OK[None,:],True)
        a,b=y[z][mask],p[z][mask]
        yes=a>0
        all_y.append(yes);all_p.append(b)
        by_case.append((average_precision_score(yes,b) if yes.any() else None,
                       f1_score(yes,b>=.5,zero_division=0),int(np.array_equal(a,b>=.5))))
    q=np.concatenate(all_y); p=np.concatenate(all_p)
    values=[a for a,b,c in by_case if a is not None]
    return dict(macro_ap=float(np.mean(values)),micro_ap=float(average_precision_score(q,p)),
                macro_f1=float(np.mean([b for a,b,c in by_case])),micro_f1=float(f1_score(q,p>=.5,zero_division=0)),
                exact_multiset=float(np.mean([c for a,b,c in by_case])),candidates=len(q),positives=int(q.sum()),
                total_relation_instances=int(sum(y[c["first"]:c["stop"]].sum() for c in cases)))

def aligned_predictions(pack,base_prob):
    vec,scaler,model=pack
    p0,family,variants=base_prob
    g=grammar()
    differences=[]; sets=[]; n=0
    for r in variants:
        marks={s["k"]:s for s in r["events"]}
        if not marks.get(8,{}).get("same_committed") or r["group"] not in family:
            continue
        base,c,(lo,hi)=family[r["group"]]
        q=commit_events(g,r["body"],r["edges"])[0][8]
        pair,x=zip(*features(q,c,None))
        probs=infer(model,scaler.transform(vec.transform([z["B3"] for z in x])))
        mapped=r["alt_to_canonical"]
        p_mapped={tuple(sorted([mapped[u],mapped[v]])):p for (u,v),p in zip(pair,probs,strict=True)}
        new=np.array([p_mapped[k] for k,_ in features(base,c,None)])
        prior=p0[lo:hi]
        max_abs=float(np.max(np.abs(new-prior)))
        assert max_abs<1e-10
        a,b=prior>=.5,new>=.5
        den=(a|b).sum()
        sets.append((float((a&b).sum()/den) if den else 1.,np.array_equal(a,b),den>0))
        differences.append(max_abs);n+=1
    return dict(matched_heldout=n,max_score_error=max(differences,default=None),
         mean_jaccard=float(np.mean([a for a,b,c in sets])) if n else None,
         exact=int(sum(b for a,b,c in sets)),nonempty_prediction_pairs=int(sum(c for a,b,c in sets)),
         score_note="Only R2 using the same mapped committed subgraph; no Transformer prediction.")

def group_probe(cases):
    train=np.array([r["train"] for r in cases])
    val=np.array([not r["train"] and r["event"]==8 for r in cases])
    y=np.array([r["merges"] for r in cases])
    rank=np.array([r["rank_growth"]>0 for r in cases])
    out={}
    for kind in cases[0]["features"]:
        _,_,m=encoder([r["features"][kind] for r in cases],train)
        v=Ridge(alpha=10.,solver="lsqr").fit(m[train],y[train]).predict(m[val])
        pr=infer(logit(m[train],rank[train]),m[val])
        out[kind]=dict(R2_merges=float(r2_score(y[val],v)),rmse_merges=float(np.mean((y[val]-v)**2)**.5),
                       rank_growth_AP=float(average_precision_score(rank[val],pr)),
                       rank_growth_brier=float(np.mean((rank[val]-pr)**2)),n=int(val.sum()),rank_growth_positives=int(rank[val].sum()))
    for a,b in (("B3","Count"),("Offline-B0+Graph","Offline-B0")):
        out[a]["delta_R2"]=out[a]["R2_merges"]-out[b]["R2_merges"]
        out[a]["partial_R2"]=out[a]["delta_R2"]/(1-out[b]["R2_merges"])
    return out

def main():
    t=time.monotonic()
    X,y,images,many,train,events,groups,ids,cases,family,variants=corpus()
    train_ids=np.flatnonzero(train)
    held=[c for c in cases if not c["train"]]
    facets={str(k):[c for c in held if c["event"]==k] for k in (2,8,16)}
    val8=facets["8"]
    used=slices_for(val8)
    rand=np.random.default_rng(RNG)
    prior=float(y[train].mean())
    rr={}
    for a,p in (("Random",rand.random(len(y))),("Majority",np.full(len(y),prior)),("Oracle",y.astype(float))):
        rr[a]=dict(R2={k:score(y,p,slices_for(v)) for k,v in facets.items()})
    preds={}; cv={}; aligned={}
    with writer(DATA/"probe_validation_predictions.jsonl.gz") as f:
        for arm in ARMS:
            v,s,mat=encoder(X.pop(arm),train)
            m=logit(mat[train],y[train]); pp=infer(m,mat); preds[arm]=pp
            pm=infer(logit(mat[train],many[train]),mat)
            # Conditional image regression with true positive pairs only for training.
            # Test always predicts jointly on ALL candidates using the predicted R2 factor.
            cand=train&y
            prob=Ridge(alpha=10.,solver="lsqr").fit(mat[cand],(images[cand]>0).astype(float)).predict(mat).clip(0,1)*pp[:,None]
            rr[arm]=dict(R2={k:score(y,pp,slices_for(val)) for k,val in facets.items()},
                         R1=img_score(images,prob,ids,val8),multiedge=score(many,pm,used))
            if arm in ("Count","B3","Offline-B0","Offline-B0+Graph"):
                folded=np.zeros_like(pp)
                scores_cv=[]
                kfold=GroupKFold(n_splits=4)
                for fit,test in kfold.split(train_ids,groups=groups[train_ids]):
                    fit,test=train_ids[fit],train_ids[test]
                    assert not set(groups[fit])&set(groups[test])
                    # Refit scaling on each fold. Shared training vocabulary contains no target.
                    scale=StandardScaler(with_mean=False).fit(mat[fit])
                    folded[test]=infer(logit(scale.transform(mat[fit]),y[fit]),scale.transform(mat[test]))
                    active=set(groups[test])
                    scores_cv.append(score(y,folded,slices_for([z for z in cases if z["train"] and z["event"]==8 and z["group"] in active]))["macro_ap"])
                cv[arm]=scores_cv
            if arm=="B3":
                aligned=aligned_predictions((v,s,m),(pp,family,variants))
            ff=np.flatnonzero(~train)
            for i in ff:
                f.write(json.dumps(dict(arm=arm,group=groups[i],event=int(events[i]),u=int(ids[i,0]),v=int(ids[i,1]),
                          R2=float(pp[i]),R1=prob[i].round(8).tolist(),multi=float(pm[i]),
                          actual=bool(y[i]),actual_multi=bool(many[i])))+"\n")
            print(arm,rr[arm]["R2"]["8"]["macro_ap"],flush=True)
    assert not set(groups[train])&set(groups[~train])
    relevant=[("Graph","Count"),("B3","Count"),("Offline-B0+Graph","Offline-B0"),("Graph","Composition")]
    res={f"{a}-{b}":inference_ap(y,preds[a],preds[b],val8) for a,b in relevant}
    dump(DATA/"probe_results.json",dict(arms=rr,grouped_cv_ap=cv,paired=res,aligned=aligned,
       R3=group_probe(cases),corpus=dict(train_groups=len(set(groups[train])),val_groups=len(set(groups[~train])),
       target_events=len(cases),candidate_pairs=len(y),train_candidates=int(train.sum()),val_candidates=int((~train).sum())),
       wall_s=time.monotonic()-t))
    print(res,flush=True)

if __name__=="__main__":
    main()
