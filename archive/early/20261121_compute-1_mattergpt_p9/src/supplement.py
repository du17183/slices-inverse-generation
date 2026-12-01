"""Describe ranking fragility, randomization baselines, and residual risk."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, hypergeom

from predictors import OUT, SEED, csv_output, regression_metrics
from search import TARGETS

rng=np.random.default_rng(SEED+643)


def correlation_summary(group, risk):
    x=group[risk].to_numpy()
    y=group.abs_error.to_numpy()
    counts=len(x)
    if counts<8 or len(set(x))<2 or len(set(y))<2:
        return {"rho":None,"ci025":None,"ci975":None}
    rho=spearmanr(x,y).statistic
    idx=rng.integers(counts,size=(2000,counts))
    from scipy.stats import rankdata
    xr=rankdata(x[idx],axis=1)
    yr=rankdata(y[idx],axis=1)
    xr-=xr.mean(axis=1,keepdims=True)
    yr-=yr.mean(axis=1,keepdims=True)
    denom=np.linalg.norm(xr,axis=1)*np.linalg.norm(yr,axis=1)
    estimates=np.sum(xr[denom>0]*yr[denom>0],axis=1)/denom[denom>0]
    return {"rho":rho,"ci025":np.quantile(estimates,.025),"ci975":np.quantile(estimates,.975)}


def main():
    pred=pd.read_csv(OUT/"predictors/heldout_predictions.csv").query("split=='test'")
    identity=pd.read_json(OUT/"audit/row_identity.json")
    seen={key:set(identity.loc[identity.split=="train",key]) for key in ("prototype_proxy","chem_system","reduced_formula")}
    sub=[]
    uncert=[]
    for prop,g in pred.groupby("property"):
        g=g.merge(identity.drop(columns=["split"]),on="id",validate="one_to_one")
        choices=[("all",g)]
        choices.extend((key+" unseen",g[~g[key].isin(value)]) for key,value in seen.items())
        if prop=="gap":
            choices.extend([("positive_gap",g[g.label>0]),("zero_gap",g[g.label==0])])
        for name,t in choices:
            sub.append({"property":prop,"subset":name,**regression_metrics(t.label.to_numpy(),t.prediction.to_numpy())})
            for risk in ("heterogeneous_sigma","boot_sd"):
                uncert.append({"property":prop,"subset":name,"risk":risk,"n":len(t),"bootstrap_repeats":2000,
                               **correlation_summary(t,risk)})
    csv_output("predictors/subset_ranking.csv",sub)
    csv_output("predictors/uncertainty_association_ci.csv",uncert)
    raw=pd.read_csv(OUT/"candidate_search/ranking_results.csv")
    summary=[]
    for (cohort,k,method), g in raw.groupby(["cohort","budget","method"]):
        a1=raw[(raw.cohort==cohort)&(raw.budget==k)&(raw.method=="A1_point")].set_index("target_id")
        delta=g.set_index("target_id").joint_hits-a1.joint_hits
        summaries={x:g[x].mean() for x in ("joint_hits","joint_hit_rate","mean_actual_distance","mean_predicted_distance",
                    "optimism_gap","actual_hv","distinct_prototype_proxy","mean_comp_distance","n_on_true_pool_front")}
        summary.append({"cohort":cohort,"k":k,"method":method,**summaries,"added_hits_vs_a1":delta.mean(),
                        "targets_ge_a1":(delta>=0).sum(),"minimum_hits_difference":delta.min(),
                        "prespecified_effect_gate":bool(delta.mean()>=1 and (delta>=0).sum()>=3 and delta.min()>=-1)})
    csv_output("candidate_search/aggregated_results.csv",summary)
    a1random=[]
    part=raw[(raw.cohort=="test_fixed")&(raw.method=="A1_point")]
    for row in part.itertuples():
        n=238
        x=hypergeom(n,int(row.pool_joint_hits),row.budget)
        a1random.append({"target_id":row.target_id,"k":row.budget,"pool_joint_hits":int(row.pool_joint_hits),
                         "a1_hits":row.joint_hits,"random_expected_hits":x.mean(),
                         "random_p_value_one_sided":x.sf(row.joint_hits-1)})
    csv_output("candidate_search/randomization_exact_marginal.csv",a1random)
    detailed=[]
    for ti,target in enumerate(TARGETS):
        pool=pd.read_csv(OUT/"candidate_search/pareto_pool.csv").query("target_id==@ti")
        true=pool[["truth_dist_eform","truth_dist_gap"]].mean(axis=1).to_numpy()
        expected=pool[["pred_dist_eform","pred_dist_gap"]].mean(axis=1).to_numpy()
        preds=pool[["pred_dist_eform","pred_dist_gap"]].to_numpy()
        scores={"target_id":ti,"pool_spearman_d":spearmanr(true,expected).statistic,
                "false_predicted_hit_pool":int((np.all(preds<=1,axis=1)&~pool.true_both_hit).sum()),
                "n_true_pareto":int((pool.truth_front_layer==0).sum()),
                "n_pred_pareto":int((pool.pred_front_layer==0).sum()),
                "pareto_front_overlap":int(((pool.pred_front_layer==0)&(pool.truth_front_layer==0)).sum())}
        for k in (8,16,32):
            ix=np.argsort(expected,kind="stable")[:k]
            detailed.append({**scores,"k":k,"selected_mean_pred_dist":expected[ix].mean(),"selected_mean_true_dist":true[ix].mean(),
                             "actual_best_dist":float(true.min()),"selected_top1_true_dist":true[ix[0]],
                             "selected_true_best_dist":true[ix].min(),"actual_best_k_mean_dist":np.sort(true)[:k].mean()})
    csv_output("candidate_search/proxy_optimism.csv",detailed)


if __name__=="__main__":
    main()
