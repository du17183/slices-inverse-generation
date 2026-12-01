"""Equal-budget ranking over a frozen candidate pool. Test truth is scored after selection."""
import json
import time

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.special import ndtr

from predictors import OUT, SEED, PROPERTIES, csv_output

TARGETS = np.array([[-2.,1.],[-1.,1.],[-2.,0.],[-1.,2.]])
TOL = np.array([.35,.35])
BUDGETS = (8,16,32)
BETAS = (.05,.15,.35)
RANDOM_SEEDS = tuple(range(91130,91150))
METHODS = ["A1_point","A2_eform_proxy","A3_LCB","A3_UCB","A3_uncertainty_only",
           "A3_joint_PoI","A3_EI","A4_diversity","A5_Pareto","A5_risk","A5_diversity","A6_qEI"]


def front_layers(x):
    dominates = np.all(x[:,None,:] <= x[None,:,:],axis=2) & np.any(x[:,None,:] < x[None,:,:],axis=2)
    count = dominates.sum(axis=0)
    ranks=np.full(len(x),-1)
    layer=0
    while np.any(ranks<0):
        front=np.flatnonzero((count==0)&(ranks<0))
        if not len(front):
            raise ValueError("dominance relation contains a cycle")
        ranks[front]=layer
        count-=dominates[front].sum(axis=0)
        layer+=1
    return ranks


def hv2(x):
    x=x[np.all(x<3,axis=1)]
    last=3.
    value=0.
    for a,b in x[np.argsort(x[:,0])]:
        if b<last:
            value+=(3-a)*(last-b)
            last=b
    return value


def diversified(loss, distance, k, weight, layer=None):
    selections=[]
    available=np.ones(len(loss),dtype=bool)
    novelty=np.zeros(len(loss))
    loss=(loss-np.min(loss))/max(np.std(loss),1e-9)
    for _ in range(k):
        safe=available if layer is None else available & (layer==np.min(layer[available]))
        i=np.argmin(np.where(safe,loss-weight*novelty,np.inf))
        available[i]=False
        novelty=distance[i].copy() if not selections else np.minimum(novelty,distance[i])
        selections.append(i)
    return np.array(selections)


def forecast_draws(forecasts, fold, local, n=96):
    rng=np.random.default_rng(SEED+522)
    gp=[]
    for j,prop in enumerate(PROPERTIES):
        mu=forecasts[f"{prop}_gp_{fold}_mean"][local]
        cov=forecasts[f"{prop}_gp_{fold}_cov"][np.ix_(local,local)]
        sample=mu[:,None]+np.linalg.cholesky(cov+1e-8*np.eye(len(mu))) @ rng.normal(size=(len(mu),n))
        gp.append(np.maximum(0,sample) if j else sample)
    return np.stack(gp,axis=2)


def qei(draw_dist,k,incumbent):
    # Greedy marginal expected best-in-batch improvement under the shared draws.
    available=np.ones(len(draw_dist),dtype=bool)
    best=np.full(draw_dist.shape[1],incumbent)
    chosen=[]
    for _ in range(k):
        gain=np.maximum(best-draw_dist,0.).mean(axis=1)
        i=np.argmax(np.where(available,gain,-np.inf))
        if gain[i]<1e-12:
            i=np.argmin(np.where(available,draw_dist.mean(axis=1),np.inf))
        best=np.minimum(best,draw_dist[i])
        available[i]=False
        chosen.append(i)
    return np.array(chosen)


def frozen_inputs(raw,forecasts,idx,fold,local):
    point=np.column_stack([forecasts[f"{p}_point"][idx] for p in PROPERTIES])
    sigma=np.column_stack([forecasts[f"{p}_hit_sigma"][idx] for p in PROPERTIES])
    risk=np.mean(sigma/TOL,axis=1)
    comp=raw["fractions"][idx]
    distances=cdist(comp,comp,metric="cityblock")/2
    geom=raw["geometry"]
    train=geom[forecasts["train"]]
    scale=np.maximum(np.std(train,axis=0),1e-9)
    fingerprint_dist=cdist(np.clip((geom[idx]-train.mean(0))/scale,-6,6),
                           np.clip((geom[idx]-train.mean(0))/scale,-6,6))/np.sqrt(geom.shape[1])
    combined=.65*distances+.35*np.minimum(1.,fingerprint_dist)
    return point,sigma,risk,distances,combined,forecast_draws(forecasts,fold,local)


def select(inputs, target, weights, beta, best_train_distance, methods, k):
    point,sigma,risk,distance,graph_distance,joint_gp = inputs
    normalized=np.abs(point-target)/TOL
    d=normalized@weights
    bounds=(target-TOL,target+TOL)
    poi=np.prod(ndtr((bounds[1]-point)/sigma)-ndtr((bounds[0]-point)/sigma),axis=1)
    pareto=front_layers(normalized)
    # EI under independent normal marginal surrogates, fixed Sobol-free common draws.
    rng=np.random.default_rng(SEED+990)
    draws=point[:,None,:]+sigma[:,None,:]*rng.standard_normal((1,96,2))
    draws[:,:,1]=np.maximum(draws[:,:,1],0)
    synthetic=np.abs(draws-target)/TOL @ weights
    gp_d=np.abs(joint_gp-target)/TOL @ weights
    order=lambda v: np.argsort(v,kind="stable")[:k]
    chosen={}
    for name in methods:
        if name=="A1_point":
            ix=order(d)
        elif name=="A2_eform_proxy":
            ix=order(d+.15*point[:,0])
        elif name=="A3_LCB":
            ix=order(d+beta*risk)
        elif name=="A3_UCB":
            ix=order(d-beta*risk)
        elif name=="A3_uncertainty_only":
            ix=order(-risk)
        elif name=="A3_joint_PoI":
            ix=order(-poi)
        elif name=="A3_EI":
            ix=order(-np.maximum(0,best_train_distance-synthetic).mean(axis=1))
        elif name=="A4_diversity":
            ix=diversified(d,distance,k,beta)
        elif name=="A5_Pareto":
            ix=np.lexsort((d,pareto))[:k]
        elif name=="A5_risk":
            rank=front_layers(normalized+beta*sigma/TOL)
            ix=np.lexsort((d+beta*risk,rank))[:k]
        elif name=="A5_diversity":
            ix=diversified(d,graph_distance,k,beta,pareto)
        elif name=="A6_qEI":
            ix=qei(gp_d,k,best_train_distance)
        else:
            raise ValueError(name)
        chosen[name]=ix
    return chosen


def batch_metrics(indices, point, y, target, weights, meta, distant, ranks, train_protos, train_formulas, matched):
    obs=np.abs(y[indices]-target)/TOL
    expected=np.abs(point[indices]-target)/TOL
    all_dist=np.abs(y-target)/TOL @ weights
    true_hits=(obs<=1.).all(axis=1)
    pred_hits=(expected<=1.).all(axis=1)
    pool_hit=((np.abs(y-target)/TOL)<=1.).all(axis=1)
    ids=[meta[i]["id"] for i in indices]
    types=[meta[i]["prototype_proxy"] for i in indices]
    fs=[meta[i]["reduced_formula"] for i in indices]
    size=len(indices)
    return {"n":size,"joint_hits":int(true_hits.sum()),"joint_hit_rate":true_hits.mean(),
            "joint_predicted_hits":int(pred_hits.sum()),"truth_rate_of_predicted_hits":true_hits[pred_hits].mean() if pred_hits.any() else None,
            "false_predicted_hits":int((pred_hits&~true_hits).sum()),"best_true_pool_distance":min(all_dist),
            "predicted_best_rank_actual_distance":float((obs@weights)[0]),"true_best_distance_in_batch":min(obs@weights),
            "pool_joint_hits":int(pool_hit.sum()),"oracle_joint_hits_at_k":min(int(pool_hit.sum()),size),
            "eform_hits":int((obs[:,0]<=1).sum()),"gap_hits":int((obs[:,1]<=1).sum()),
            "mean_actual_distance":np.mean(obs@weights),"mean_predicted_distance":np.mean(expected@weights),
            "optimism_gap":np.mean((obs-expected)@weights),"mean_best_k_oracle":np.mean(np.sort(all_dist)[:size]),
            "eform_prediction_mae":np.abs(y[indices,0]-point[indices,0]).mean(),
            "gap_prediction_mae":np.abs(y[indices,1]-point[indices,1]).mean(),
            "actual_hv":hv2(obs),"n_nondominated_in_batch":sum(front_layers(obs)==0),
            "n_on_true_pool_front":sum(ranks[indices]==0),
            "distinct_formula":len(set(fs)),"distinct_prototype_proxy":len(set(types)),
            "elements_covered":len({e for i in indices for e in meta[i]["elements"]}),
            "mean_comp_distance":float(np.mean(distant[np.ix_(indices,indices)][np.triu_indices(size,k=1)])),
            "train_unseen_formula":sum(f not in train_formulas for f in fs),
            "train_unseen_prototype_proxy":sum(p not in train_protos for p in types),
            "train_unmatched_geometry_under_loose_test":sum(i not in matched for i in ids),
            "hits_with_unseen_training_formula":sum(hit and f not in train_formulas for hit,f in zip(true_hits,fs))}


def main():
    t0=time.perf_counter()
    arr=np.load(OUT/"audit/features.npz")
    fc=np.load(OUT/"predictors/forecasts.npz")
    meta=json.loads((OUT/"audit/row_identity.json").read_text())
    train=fc["train"]
    vd,te=fc["val_dev"],fc["test"]
    y=arr["y"]
    weights=np.array([.5,.5])
    incumbent = {k:np.quantile(np.abs(y[train]-target)/TOL @ weights,.025) for k,target in enumerate(TARGETS)}
    iv=frozen_inputs(arr,fc,vd,"val_dev",np.arange(len(vd)))
    beta_results=[]
    for b in BETAS:
        vals=[]
        for t,target in enumerate(TARGETS):
            chosen=select(iv,target,weights,b,incumbent[t],
                          ("A3_LCB","A3_UCB","A4_diversity","A5_risk","A5_diversity"),16)
            for name,s in chosen.items():
                h=np.all(np.abs(y[vd][s]-target)<=TOL,axis=1).sum()
                vals.append({"target_id":t,"name":name,"beta":b,"joint_hits":h})
        beta_results.extend(vals)
    beta=max(BETAS,key=lambda b:sum(r["joint_hits"] for r in beta_results if r["beta"]==b))
    csv_output("candidate_search/validation_weight_selection.csv",beta_results)
    policy={"selected_beta":beta,"beta_candidates":BETAS,"targets_ef_eg":TARGETS.tolist(),
            "tolerances_ef_eg":TOL.tolist(),"weights":weights.tolist(),"budgets":BUDGETS,
            "random_seeds":RANDOM_SEEDS,"gp_mc_samples":96,"methods":METHODS,
            "A2_status":"BLOCKED missing independent stability. A2_eform_proxy is only a heuristic",
            "heldout_labels":"one frozen policy evaluation; no acquisition feedback"}
    (OUT/"candidate_search/selection_policy.json").write_text(json.dumps(policy,indent=2)+"\n")
    full_match=json.loads((OUT/"audit/leakage_measurements.json").read_text())["matches_loose"]
    match_ids={p[f"id_{a}"] for p in full_match for a in ("a","b")
               if p[f"split_{a}"]=="test" and {"train","test"}=={p["split_a"],p["split_b"]}}
    train_props={meta[i]["prototype_proxy"] for i in train}
    train_formulas={meta[i]["reduced_formula"] for i in train}
    results, records, pool_info, pareto_rows, sensitivity, benchmarks=[],[],[],[],[],[]
    for cohort in ("test_fixed", "test_sensitivity_no_loose_match"):
        valid_local=np.array([k for k,i in enumerate(te) if cohort=="test_fixed" or meta[i]["id"] not in match_ids])
        idx=te[valid_local]
        subset=[meta[i] for i in idx]
        t_pred=time.perf_counter()
        inputs=frozen_inputs(arr,fc,idx,"test",valid_local)
        feature_wall=time.perf_counter()-t_pred
        point=inputs[0]
        for target_id,target in enumerate(TARGETS):
            true_d=np.abs(y[idx]-target)/TOL
            pred_d=np.abs(point-target)/TOL
            rank = front_layers(true_d)
            pred_rank=front_layers(pred_d)
            if cohort=="test_fixed":
                pool_info.extend({"id":r["id"],"target_id":target_id,"target_eform":target[0],"target_gap":target[1],
                                  "truth_dist_eform":true_d[i,0],"truth_dist_gap":true_d[i,1],
                                  "pred_dist_eform":pred_d[i,0],"pred_dist_gap":pred_d[i,1],
                                  "truth_front_layer":rank[i],"pred_front_layer":pred_rank[i],
                                  "true_both_hit":bool(np.all(true_d[i]<=1.))} for i,r in enumerate(subset))
            for k in BUDGETS if cohort=="test_fixed" else (16,):
                for method in METHODS+["A0_random"]:
                    t_select=time.perf_counter()
                    selections = ([(seed,np.random.default_rng(seed+100*target_id).choice(len(idx),size=k,replace=False))
                                   for seed in RANDOM_SEEDS] if method=="A0_random" else
                                  [(SEED,select(inputs,target,weights,beta,incumbent[target_id],(method,),k)[method])])
                    select_wall=time.perf_counter()-t_select
                    vals=[]
                    for seed,s in selections:
                        result=batch_metrics(s,point,y[idx],target,weights,subset,inputs[3],rank,
                                             train_props,train_formulas,match_ids)
                        vals.append(result)
                        if cohort=="test_fixed":
                            records.extend({"target_id":target_id,"budget":k,"method":method,"seed":seed,
                                            "selected_rank":r+1,"id":subset[i]["id"],"ef_pred":point[i,0],
                                            "eg_pred":point[i,1],"ef_truth":y[idx[i],0],"eg_truth":y[idx[i],1]} for r,i in enumerate(s))
                    all_hits=np.array([m["joint_hits"] for m in vals])
                    summary={key:np.mean([r[key] for r in vals if r[key] is not None])
                             if any(r[key] is not None for r in vals) else None for key in vals[0]}
                    row={"cohort":cohort,"target_id":target_id,"target_ef":target[0],"target_eg":target[1],
                         "method":method,"budget":k,"n_repetitions":len(vals),"randomization_hits_p025":np.quantile(all_hits,.025) if len(vals)>1 else None,
                         "randomization_hits_p975":np.quantile(all_hits,.975) if len(vals)>1 else None,**summary}
                    results.append(row)
                    if cohort=="test_fixed":
                        benchmarks.append({"target_id":target_id,"method":method,"k":k,"pool_n":len(idx),
                                           "cached_prediction_preparation_wall_s":feature_wall,
                                           "selection_wall_s_per_replicate":select_wall/len(vals),
                                           "truth_queries_per_replicate":k, "heldout_feedback_used":False,
                                           "new_dft":0,"new_reconstruction":0,"end_to_end_qualified_per_compute":"UNAVAILABLE"})
                        if method.startswith("A5"):
                            pareto_rows.append(row)
            if cohort=="test_fixed":
                for w0 in (.25,.75):
                    w=np.array([w0,1-w0])
                    train_d=np.quantile(np.abs(y[train]-target)/TOL @ w,.025)
                    for name,s in select(inputs,target,w,beta,train_d,("A1_point","A3_LCB","A4_diversity","A5_Pareto","A6_qEI"),16).items():
                        sensitivity.append({"weight_eform":w0,"target_id":target_id,"method":name,"joint_hits":sum(np.all(true_d[s]<=1,axis=1)),
                                            "weighted_actual_loss":np.mean(true_d[s]@w)})
    csv_output("candidate_search/ranking_results.csv",results)
    csv_output("candidate_search/selection_records.csv",records)
    csv_output("candidate_search/pareto_pool.csv",pool_info)
    csv_output("candidate_search/pareto_results.csv",pareto_rows)
    div_fields=("cohort","target_id","method","budget","distinct_formula","distinct_prototype_proxy","elements_covered","mean_comp_distance",
                "train_unseen_formula","train_unseen_prototype_proxy","train_unmatched_geometry_under_loose_test","hits_with_unseen_training_formula","joint_hits")
    csv_output("candidate_search/diversity_results.csv",[{f:r[f] for f in div_fields} for r in results])
    csv_output("candidate_search/budget_comparison.csv",benchmarks)
    csv_output("candidate_search/weight_sensitivity.csv",sensitivity)
    print("Selected beta",beta,"Test rows",len(te),"sentinel removed",sorted(match_ids),
          "number of result rows",len(results),"seconds",time.perf_counter()-t0,flush=True)


if __name__=="__main__":
    main()
