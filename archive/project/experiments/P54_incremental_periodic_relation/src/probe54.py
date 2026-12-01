"""Frozen grouped evaluation for four complete-edge stages."""
import argparse
from collections import Counter
import json

import numpy as np
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, auc, f1_score, precision_recall_curve
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from common53 import dump, readlines
from features54 import features,image_context,IMAGE_INDEX,VALID_LOOP
from prefix54 import OUT,STAGES

SEED=540042

def stage_rows(k):
    for p,t in zip(readlines(OUT/"prefix_states.jsonl.gz"),readlines(OUT/"future_targets.jsonl.gz"),strict=True):
        assert p["key"]==t["key"] and set(p).isdisjoint(set(t)-{"key"})
        if p["kind"]=="CANONICAL_PROBE" and p["event"]==k:
            yield p,t

def data(k):
    case=[]; descriptors=[]; categories=[]; pairs=[]; img=[]; targets=[]
    for p,t in stage_rows(k):
        remain=Counter({tuple(edge):m for edge,m in t["remaining"]})
        low=len(pairs)
        for pair,x,category,seen,path in features(p):
            u,v=pair
            pairs.append(pair)
            descriptors.append(x)
            categories.append(category)
            img.append(image_context(u==v,seen,path))
            count=np.zeros(27,dtype=np.uint8)
            for edge,m in remain.items():
                if edge[:2]==pair:
                    assert m<256
                    count[IMAGE_INDEX[edge[2:]]]=m
            targets.append(count)
        case.append(dict(group=p["group"],split=p["split"],key=p["key"],n=len(p["symbols"]),
            lo=low,hi=len(pairs),remaining=t["multiplicity_total"],pending_existing_key=t["pending_existing_key"],
            repeated_beyond_binary=t["repeated_beyond_binary"],undeclared=sum(m for _,m in t["undeclared"]),
            final_edges=t["final_edges"],full_tokens=t["full_tokens"]))
    return case,descriptors,categories,np.asarray(pairs),np.asarray(img),np.asarray(targets)

def gather(cases):
    return np.concatenate([np.arange(c["lo"],c["hi"]) for c in cases])

def restrict(desc,level):
    return {k:v for k,v in desc.items() if int(k[1])<=level}

def fit(x,y):
    if not np.any(y) or np.all(y):
        return float(y.mean())
    return LogisticRegression(C=1.,solver="liblinear",random_state=SEED,max_iter=200).fit(x,y)

def pred(model,x):
    return np.full(x.shape[0],model) if isinstance(model,float) else model.predict_proba(x)[:,1]

def pair_prob(desc,y,tr,te,levels,return_matrices=False):
    vec=DictVectorizer().fit([desc[i] for i in tr])
    xx=vec.transform(desc)
    columns=np.array([int(name[1]) for name in vec.get_feature_names_out()])
    result={}; mats={}
    for lv in levels:
        select=xx[:,columns<=lv]
        scale=StandardScaler(with_mean=False).fit(select[tr])
        train=scale.transform(select[tr]); test=scale.transform(select[te])
        model=fit(train,y[tr])
        result[f"B{lv}"]=pred(model,test)
        if return_matrices:
            mats[f"B{lv}"]=(train,test,(vec,columns<=lv,scale,model))
    return result,mats

def val_slices(cases):
    n=0
    for c in cases:
        width=c["hi"]-c["lo"]
        yield c,slice(n,n+width)
        n+=width

def one_ap(y,p):
    return float(average_precision_score(y,p)) if y.any() else None

def metrics(y,p,cases,counts=None):
    hit=p>=.5
    f1=[]; aps={}; p5=[]; r5=[]; exact=0; losses=[]; sizes=[]; predictions=[]
    for c,s in val_slices(cases):
        t,v,b=y[s],p[s],hit[s]
        ap=one_ap(t,v)
        if ap is not None:
            aps[c["group"]]=ap
        f1.append(f1_score(t,b,zero_division=0))
        # Uniform tie credit under random ordering within the top-K boundary.
        k=min(5,len(t))
        if k:
            cutoff=np.partition(v,-k)[-k]
            above=v>cutoff; tie=v==cutoff
            tp=t[above].sum()+(k-above.sum())*t[tie].mean()
            p5.append(tp/k)
            if t.any():
                r5.append(tp/t.sum())
        exact+=int(np.array_equal(counts[s] if counts is not None else t,b))
        losses.append(np.square(v-t).mean())
        sizes.append(int(t.sum())); predictions.append(float(v.sum()))
    bins=[]
    idx=np.minimum((p*10).astype(int),9)
    for j in range(10):
        take=idx==j
        if take.any():
            bins.append(dict(bin=j,n=int(take.sum()),p=float(p[take].mean()),fraction=float(y[take].mean())))
    pr,re,_=precision_recall_curve(y,p) if y.any() else (None,None,None)
    return dict(macro_ap=float(np.mean(list(aps.values()))) if aps else None,micro_ap=one_ap(y,p),
        pr_auc=float(auc(re,pr)) if pr is not None else None,macro_f1=float(np.mean(f1)),
        micro_f1=float(f1_score(y,hit,zero_division=0)),exact=exact,groups=len(cases),ap_groups=len(aps),
        precision_at_5=float(np.mean(p5)) if p5 else None,recall_at_5=float(np.mean(r5)) if r5 else None,
        brier=float(np.mean(np.square(p-y))),ece=sum(v["n"]*abs(v["p"]-v["fraction"]) for v in bins)/len(y),
        calibration=bins,positives=int(y.sum()),candidates=len(y),macro_abs_count_error=float(np.mean(abs(np.array(sizes)-predictions))),
        count_sse=float(np.square(np.array(sizes)-predictions).sum())),aps

def paired(x,y,seed=SEED):
    assert x.keys()==y.keys()
    ds={g:x[g]-y[g] for g in sorted(x)}
    z=np.asarray(list(ds.values()))
    if not len(z): return None,ds
    r=np.random.default_rng(seed)
    draws=r.choice(z,size=(2000,len(z)),replace=True).mean(1)
    null=(z*r.choice((-1,1),size=(5000,len(z)))).mean(1)
    return dict(delta=float(z.mean()),ci=np.quantile(draws,[.025,.975]).tolist(),
        signflip_p=float((1+(abs(null)>=abs(z.mean())).sum())/5001),n=len(z),pos=int(sum(z>0)),neg=int(sum(z<0))),ds

def freq(categories,y,tr,te):
    pos=Counter(); full=Counter()
    prior=y[tr].mean()
    for i in tr:
        pos[categories[i]]+=int(y[i]);full[categories[i]]+=1
    return np.array([(pos[categories[i]]+10*prior)/(full[categories[i]]+10) for i in te])

def typed_fit(train,test,imgs_tr,imgs_te,raw_tr,y_pair,pp,periodic):
    """Binary extra-image probabilities: P(pair) * P(image | pair)."""
    observed=np.flatnonzero(y_pair)
    sampled=np.repeat(observed,27)
    images=np.tile(np.arange(27),len(observed))
    im_train=imgs_tr[sampled,images,:6 if periodic else 1]
    valid=(~raw_tr[sampled,27].astype(bool) | VALID_LOOP[images])
    sampled,images,im_train=sampled[valid],images[valid],im_train[valid]
    x=hstack((train[sampled],csr_matrix(im_train)),format="csr")
    label=raw_tr[sampled,images]>0
    model=fit(x,label)
    def predict(matrix, context, pair_probability):
        result=np.empty((len(pair_probability),27),dtype=np.float32)
        for lo in range(0,len(result),2048):
            hi=min(lo+2048,len(result))
            rows=np.repeat(np.arange(lo,hi),27)
            des=context[lo:hi,:,:6 if periodic else 1]
            z=hstack((matrix[rows],csr_matrix(des.reshape(len(rows),-1))),format="csr")
            result[lo:hi]=pred(model,z).reshape(-1,27)*pair_probability[lo:hi,None]
        return result
    return predict(test,imgs_te,pp),predict

def typed_metrics(raw,prob,ps,cases):
    mask=(ps[:,0]!=ps[:,1])[:,None] | VALID_LOOP[None,:]
    assert not np.any(raw[~mask])
    take=[]
    n=0
    for c,s in val_slices(cases):
        w=int(mask[s].sum())
        take.append(dict(c,lo=n,hi=n+w));n+=w
    count=raw[mask];q=prob[mask]
    return metrics(count>0,q,take,counts=count)

def grouped_cv(desc,y,train):
    order=gather(train)
    labels=np.repeat([c["group"] for c in train],[c["hi"]-c["lo"] for c in train])
    results=[]
    for a,b in GroupKFold(n_splits=4).split(order,y[order],groups=labels):
        fitgroups=set(labels[a]);vgroup=set(labels[b])
        assert not fitgroups&vgroup
        subset=[c for c in train if c["group"] in vgroup]
        assert np.array_equal(order[b],gather(subset))
        p,_=pair_prob(desc,y,order[a],order[b],(3,4,5))
        scores={a:metrics(y[order[b]],z,subset)[0]["macro_ap"] for a,z in p.items()}
        results.append(dict(n_train=len(fitgroups),n_val=len(vgroup),macro_AP=scores,delta=scores["B4"]-scores["B3"],
                            fold_validation_groups=sorted(vgroup)))
    return results

def equivariant_check(fitted,cases,k,pairs_te,prob_te,out):
    wanted={}
    valid_groups={c["group"] for c in cases}
    for row in readlines(OUT/"alignment_rows.jsonl.gz"):
        if row["split"]=="val" and row["event"]==k and row["p53_relation_exact"] and row["group"] in valid_groups:
            wanted[row["group"],row["view"]]=True
    if not wanted: return []
    from graph53 import normalize
    from common53 import DATA
    maps={(r["group"],r["view"]):r["alt_to_canonical"]
          for r in readlines(DATA/"graphs_and_witnesses.jsonl.gz") if (r["group"],r["view"]) in wanted}
    psec={}
    for c,s in val_slices(cases):
        if c["group"] in {x[0] for x in wanted}:
            ordered=pairs_te[s]
            psec[c["group"]]=(ordered,{a:p[s] for a,p in prob_te.items()},out["typed"]["B5"][s])
    check=[]
    for p in readlines(OUT/"prefix_states.jsonl.gz"):
        key=p["group"],p["view"]
        if p["event"]!=k or key not in maps: continue
        m=maps[key]
        vlist=list(features(p))
        local_pairs,xx,_,seen,path=zip(*vlist)
        vectors={}
        main_order,z,img=psec[p["group"]]
        ordered={tuple(pair):i for i,pair in enumerate(main_order)}
        perm=np.asarray([ordered[tuple(sorted((m[u],m[v])))] for u,v in local_pairs])
        row=dict(group=p["group"],view=p["view"],event=k)
        for a in ("B4","B5"):
            vec,select,scale,model=fitted[a][2]
            vectors[a]=scale.transform(vec.transform(list(xx))[:,select])
            local=pred(model,vectors[a])
            row[f"{a}_maxerr"]=float(abs(local-z[a][perm]).max())
            assert row[f"{a}_maxerr"]<1e-10
        direction=np.stack([
            image_context(u==v,s,w) for (u,v),s,w in zip(local_pairs,seen,path)])
        typed_local=out["typed_models"]["B5"](vectors["B5"],direction,pred(fitted["B5"][2][-1],vectors["B5"]))
        expected=np.zeros_like(typed_local)
        from prefix54 import IMAGES
        for i,(u,v) in enumerate(local_pairs):
            for j,d in enumerate(IMAGES):
                if u==v and not VALID_LOOP[j]: continue
                phase=normalize((m[u],m[v],*d))[2:]
                expected[i,j]=img[perm[i],IMAGE_INDEX[phase]]
        valid=(np.asarray(local_pairs)[:,0]!=np.asarray(local_pairs)[:,1])[:,None]|VALID_LOOP[None,:]
        row["typed_maxerr"]=float(abs(typed_local[valid]-expected[valid]).max())
        row["typed_exact_at_half"]=bool(np.array_equal(typed_local[valid]>=.5,expected[valid]>=.5))
        check.append(row)
    return check

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("stage",type=int,choices=STAGES)
    k=cli.parse_args().stage
    cases,desc,category,pairs,imgs,raw=data(k)
    train=[c for c in cases if c["split"]=="train"];val=[c for c in cases if c["split"]=="val"]
    assert not {c["group"] for c in train}&{c["group"] for c in val}
    tr,te=gather(train),gather(val)
    y=raw.any(1); y_multi=(raw>0).sum(1)>=2
    print(k,len(train),len(val),len(y),flush=True)
    pair,mats=pair_prob(desc,y,tr,te,(2,3,4,5),return_matrices=True)
    rng=np.random.default_rng(SEED+k)
    pair.update(B0=rng.random(len(te)),B1=freq(category,y,tr,te),B6=y[te].astype(float))
    layer={a:metrics(y[te],p,val) for a,p in pair.items()}
    eff,delta=paired(layer["B4"][1],layer["B3"][1])
    periodic,_=paired(layer["B5"][1],layer["B4"][1])
    cv=grouped_cv(desc,y,train)
    offline=[dict(z) for z in desc]
    for c in cases:
        for j in range(c["lo"],c["hi"]):
            offline[j].update({"b3.oracle_edges":c["final_edges"],"b3.oracle_length":c["full_tokens"]})
    off,_=pair_prob(offline,y,tr,te,(3,4))
    offline_eff=paired(*(metrics(y[te],off[a],val)[1] for a in ("B4","B3")))[0]
    del offline
    images={}; typed={}; combo={}; typed_models={}
    for a in ("B4","B5"):
        X,V,_=mats[a]
        Xtr=np.c_[raw[tr],pairs[tr,0]==pairs[tr,1]]
        probability,typed_models[a]=typed_fit(X,V,imgs[tr],imgs[te],Xtr,y[tr],pair[a],periodic=a=="B5")
        images[a]=probability
        typed[a]=typed_metrics(raw[te],probability,pairs[te],val)
        combo[a]=pred(fit(X,y_multi[tr]),V)
    valid=(pairs[te,0]!=pairs[te,1])[:,None]|VALID_LOOP[None,:]
    marg=np.where(valid,images["B5"],0).astype(float).clip(0,1-1e-10)
    zero=np.prod(1-marg,axis=1)
    combo["IndependentB5"]=np.clip(1-zero*(1+(marg/(1-marg)).sum(1)),0,1)
    combo_metrics={a:metrics(y_multi[te],p,val) for a,p in combo.items()}
    combo_eff={b:paired(combo_metrics["B5"][1],combo_metrics[b][1])[0] for b in ("B4","IndependentB5")}
    img_eff=paired(typed["B5"][1],typed["B4"][1])[0]
    alignment=equivariant_check(mats,val,k,pairs[te],pair,dict(typed=images,typed_models=typed_models))
    dataout=dict(event=k,train_crystals=len(train),val_crystals=len(val),absent_train=1847-len(train),absent_val=238-len(val),
        validation_candidate_targets={key:sum(c[key] for c in val) for key in ("remaining","pending_existing_key","repeated_beyond_binary","undeclared")},
        train_candidate_targets={key:sum(c[key] for c in train) for key in ("remaining","pending_existing_key","repeated_beyond_binary","undeclared")},
        pair={a:m[0] for a,m in layer.items()},typed={a:m[0] for a,m in typed.items()},
        combo={a:m[0] for a,m in combo_metrics.items()},B4_B3=eff,B5_B4=periodic,typed_B5_B4=img_eff,combo_B5=combo_eff,offline_B4_B3=offline_eff,
        partial_R2=count_ratio(layer),cv=cv,crystal_delta=delta,
        sensitivity=robustness(delta,val),same_chart_heldout=alignment)
    dump(OUT/f"stage_{k}_results.json",dataout)
    dump(OUT/f"stage_{k}_val_groups.json",[dict(c,candidate_local=[s.start,s.stop]) for c,s in val_slices(val)])
    np.savez_compressed(OUT/f"stage_{k}_predictions.npz",endpoints=pairs[te],target_multiplicity=raw[te],
                        **pair,**{f"typed_{a}":p for a,p in images.items()},**{f"R3_{a}":p for a,p in combo.items()})
    print(k,"primary",eff,"periodic",periodic,"typed",img_eff,"combo",combo_eff,flush=True)

def count_ratio(layer):
    s0=layer["B3"][0]["count_sse"];s1=layer["B4"][0]["count_sse"]
    return dict(SSE_simple=s0,SSE_graph=s1,partial_R2=1-s1/s0 if s0 else None)

def robustness(delta,cases):
    values=np.array(sorted(delta.values(),reverse=True))
    sub={label:[delta[c["group"]] for c in cases if lo<=c["n"]<=hi and c["group"] in delta]
         for label,lo,hi in (("1-4",1,4),("5-8",5,8),("9+",9,20))}
    return dict(trim_largest_positive_5=float(values[5:].mean()) if len(values)>5 else None,
        median=float(np.median(values)) if len(values) else None,
        max_positive_share=float(np.maximum(values[:5],0).sum()/np.maximum(values,0).sum()) if (values>0).any() else None,
        by_nodes={a:dict(n=len(v),delta=float(np.mean(v)) if v else None) for a,v in sub.items()})

if __name__=="__main__":
    main()
