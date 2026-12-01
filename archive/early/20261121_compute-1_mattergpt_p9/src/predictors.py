"""Train on frozen Train only. Select on Val-dev and calibrate on disjoint Val-cal."""
import csv
import json
import time
from pathlib import Path

import joblib
import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF, WhiteKernel
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path(__file__).resolve().parents[1]
SEED = 91120
PROPERTIES = ("eform", "gap")


def csv_output(path, rows):
    with (OUT / path).open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def corr(func, x, y):
    if len(x) < 3 or len(np.unique(x)) < 2 or len(np.unique(y)) < 2:
        return None
    return float(func(x, y).statistic)


def regression_metrics(y, prediction):
    err = prediction - y
    denominator = np.sum((y-y.mean())**2)
    return {"n":len(y),"mae":np.mean(abs(err)), "rmse":np.sqrt(np.mean(err**2)),
            "r2":1-np.sum(err**2)/denominator if denominator else None,
            "pearson":corr(pearsonr,y,prediction),"spearman":corr(spearmanr,y,prediction)}


def score_quantile(s, level=.9):
    return np.sort(s)[min(len(s),int(np.ceil((len(s)+1)*level)))-1]


def model_grid():
    return {"Ridge":make_pipeline(StandardScaler(),Ridge(alpha=16)),
            "RF":RandomForestRegressor(n_estimators=200,min_samples_leaf=3,random_state=SEED,n_jobs=4),
            "ET":ExtraTreesRegressor(n_estimators=200,min_samples_leaf=2,random_state=SEED,n_jobs=4)}


def postprocess(a,j):
    return np.maximum(a,0.) if j == 1 else a


def quantify(y, p, sigma, lower, upper):
    err = np.abs(y-p)
    covered = (y>=lower)&(y<=upper)
    ranks = np.argsort(sigma, kind="stable")
    high = sigma >= np.quantile(sigma,.9)
    return {"n":len(y),"coverage90":np.mean(covered),"calibration_error90":abs(np.mean(covered)-.9),
            "width90":np.mean(upper-lower),
            "gaussian_nll":np.mean(.5*np.log(2*np.pi*sigma**2)+.5*((y-p)/sigma)**2),
            "error_risk_spearman":corr(spearmanr,err,sigma),"mae":np.mean(err),
            "most_confident_half_mae":np.mean(err[ranks[:max(len(ranks)//2,1)]]),
            "top_uncertain_decile_mae":np.mean(err[high])}


def train_batched_gp(x,y,tr,j):
    rng = np.random.default_rng(SEED+338+j)
    subset = rng.choice(tr, min(512,len(tr)),replace=False)
    z = StandardScaler().fit(x[tr]).transform(x)
    # Static hyperparameters. Validation calibrates the predictive scale.
    scale = float(np.median(cdist(z[subset[:96]], z[subset[:96]])))
    gp = GaussianProcessRegressor(
        kernel=ConstantKernel(1.0,"fixed")*RBF(max(1.,scale*.8),"fixed")+WhiteKernel(.22,"fixed"),
        normalize_y=True,optimizer=None,random_state=SEED,
    ).fit(z[subset],y[subset])
    return gp,z,subset


def main():
    t0 = time.perf_counter()
    raw = np.load(OUT/"audit/features.npz")
    meta = json.loads((OUT/"audit/row_identity.json").read_text())
    y = raw["y"]
    folds = np.array([x["split"] for x in meta])
    tr = np.flatnonzero(folds=="train")
    val = np.random.default_rng(SEED).permutation(np.flatnonzero(folds=="val"))
    vd, vc = np.sort(val[:119]), np.sort(val[119:])
    te = np.flatnonzero(folds=="test")
    features = {"comp":raw["composition"],"structure":np.c_[raw["composition"],raw["geometry"]]}
    config = {"seed":SEED,"validation_dev_ids":[meta[i]["id"] for i in vd],"validation_cal_ids":[meta[i]["id"] for i in vc],
              "model_select":"dev MAE independently per property","environment":"audit/environment.txt","point_choices":{},
              "estimators":{name:str(model) for name,model in model_grid().items()},
              "bootstrap":"8 ET models, 80% sampling with replacement, 100 trees each",
              "quantile":"GradientBoostingRegressor at 0.05 and 0.95, 160 estimators, depth 2",
              "nominal_coverage":.90}
    pred = {}
    base_metrics, ens_metrics, u_metrics, groups, res_rows = [],[],[],[],[]
    models = {}
    for j, prop in enumerate(PROPERTIES):
        col = y[:,j]
        mean = np.full(len(y),np.mean(col[tr]))
        point, variants = None, {}
        dev_metrics = {}
        for mode,x in features.items():
            candidates = model_grid()
            for name, estimator in candidates.items():
                start = time.perf_counter()
                estimator.fit(x[tr],col[tr])
                key=f"{mode}_{name}"
                variants[key]=postprocess(estimator.predict(x),j)
                models[f"{prop}_{key}"]=estimator
                dev = regression_metrics(col[vd],variants[key][vd])
                dev_metrics[key]=dev["mae"]
                for fold, idx in (("val_dev",vd),("test",te)):
                    base_metrics.append({"property":prop,"features":mode,"model":name,"split":fold,
                                         "fit_plus_predict_seconds":time.perf_counter()-start,
                                         **regression_metrics(col[idx],variants[key][idx])})
        for fold,idx in (("val_dev",vd),("test",te)):
            base_metrics.append({"property":prop,"features":"none","model":"Mean","split":fold,
                                 "fit_plus_predict_seconds":0.,**regression_metrics(col[idx],mean[idx])})
        best = min(dev_metrics,key=dev_metrics.get)
        x = features[best.split("_")[0]]
        point = variants[best]
        config["point_choices"][prop]=best
        print(prop,"chosen model",best,"dev MAE",dev_metrics[best],flush=True)
        rng = np.random.default_rng(SEED+1000+j)
        bag = []
        for k in range(8):
            indices = rng.choice(tr, size=int(.8*len(tr)), replace=True)
            model = ExtraTreesRegressor(n_estimators=100,random_state=SEED+1+k,min_samples_leaf=3,n_jobs=4)
            model.fit(x[indices],col[indices])
            bag.append(postprocess(model.predict(x),j))
            models[f"{prop}_bootstrap_{k}"]=model
        hybrid = np.array(list(variants.values()))
        boot = np.array(bag)
        quant = []
        for q in (.05,.95):
            model=GradientBoostingRegressor(loss="quantile",alpha=q,n_estimators=160,max_depth=2,random_state=SEED)
            model.fit(x[tr],col[tr])
            quant.append(postprocess(model.predict(x),j))
            models[f"{prop}_quantile_{q}"]=model
        lo0,hi0=np.sort(np.array(quant),axis=0)
        sigma_min = np.std(col[tr])*.05
        q_const = score_quantile(abs(point[vc]-col[vc]))
        intervals = {"constant":(point-q_const,point+q_const,np.full(len(col),q_const/1.64485))}
        for name, values in (("heterogeneous",hybrid),("bootstrap",boot)):
            mu = values.mean(axis=0)
            for fold,idx in (("val_dev",vd),("test",te)):
                ens_metrics.append({"property":prop,"model":name,"split":fold,**regression_metrics(col[idx],mu[idx])})
            sd = np.maximum(values.std(axis=0,ddof=1),sigma_min)
            q_scale = score_quantile(abs(col[vc]-point[vc])/sd[vc])
            intervals[name]=(point-q_scale*sd,point+q_scale*sd,q_scale*sd/1.64485)
            pred[f"{prop}_{name}_sd"]=sd
        pad = score_quantile(np.maximum.reduce([lo0[vc]-col[vc],col[vc]-hi0[vc],np.zeros(len(vc))]))
        intervals["CQR"]=(lo0-pad,hi0+pad,np.maximum((hi0-lo0+2*pad)/3.2897,sigma_min))
        intervals["raw_quantile"]=(lo0,hi0,np.maximum((hi0-lo0)/3.2897,sigma_min))
        gp,z,sub = train_batched_gp(x,col,tr,j)
        models[f"{prop}_batch_gp"]=gp
        config[f"{prop}_gp_train_ids"]=[meta[i]["id"] for i in sub]
        for fold,idx in (("val_dev",vd),("test",te)):
            mu,cov=gp.predict(z[idx],return_cov=True)
            cal_mu,cal_sd=gp.predict(z[vc],return_std=True)
            factor=score_quantile(abs(col[vc]-postprocess(cal_mu,j))/np.maximum(cal_sd,sigma_min))/1.64485
            pred[f"{prop}_gp_{fold}_mean"]=mu
            pred[f"{prop}_gp_{fold}_cov"]=cov*factor**2
            ens_metrics.append({"property":prop,"model":"batch_GP","split":fold,
                                **regression_metrics(col[idx],postprocess(mu,j))})
        for name,(lo,hi,s) in intervals.items():
            for fold,idx in (("val_cal",vc),("test",te)):
                u_metrics.append({"property":prop,"method":name,"split":fold,**quantify(col[idx],point[idx],s[idx],lo[idx],hi[idx])})
        pred[f"{prop}_point"] = point
        pred[f"{prop}_hit_sigma"] = intervals["heterogeneous"][2]
        pred[f"{prop}_interval_lo"] = intervals["heterogeneous"][0]
        pred[f"{prop}_interval_hi"] = intervals["heterogeneous"][1]
        tr_seen = {k:{str(meta[i][k]) for i in tr} for k in ("chem_system","prototype_proxy","reduced_formula")}
        element_freq = {element:sum(element in meta[i]["elements"] for i in tr)
                        for element in {el for i in tr for el in meta[i]["elements"]}}
        high_n=int(np.quantile([meta[i]["n_atoms_CIF"] for i in tr],.9))
        def add_group(key, indices):
            if not len(indices):
                return
            lo,hi,s=intervals["heterogeneous"]
            groups.append({"property":prop,"subgroup":key,
                           **quantify(col[indices],point[indices],s[indices],lo[indices],hi[indices])})
        add_group("all",te)
        for field, seen in tr_seen.items():
            for status in (True,False):
                idx=np.array([i for i in te if (str(meta[i][field]) in seen)==status])
                add_group(f"{field}:{'seen' if status else 'unseen'}",idx)
        for key,condition in (
            ("high_atoms",lambda m:m["n_atoms_CIF"]>=high_n),
            ("rare_element",lambda m:any(element_freq.get(e,0)<10 for e in m["elements"])),
            ("heldout_element",lambda m:any(e not in element_freq for e in m["elements"])),
        ):
            add_group(key,np.array([i for i in te if condition(meta[i])]))
        for field in ("crystal_system","rank","n_components"):
            for val in sorted({meta[i][field] for i in te}):
                add_group(f"{field}:{val}",np.array([i for i in te if meta[i][field]==val]))
        for name,idx in (("val_dev",vd),("val_cal",vc),("test",te)):
            for i in idx:
                res_rows.append({"id":meta[i]["id"],"property":prop,"split":name,"label":col[i],"prediction":point[i],
                                 "abs_error":abs(point[i]-col[i]),"heterogeneous_sigma":pred[f"{prop}_hit_sigma"][i],
                                 "heterogeneous_lo":pred[f"{prop}_interval_lo"][i],"heterogeneous_hi":pred[f"{prop}_interval_hi"][i],
                                 "boot_sd":pred[f"{prop}_bootstrap_sd"][i]})
    csv_output("predictors/baseline_results.csv",base_metrics)
    csv_output("predictors/ensemble_results.csv",ens_metrics)
    csv_output("predictors/uncertainty_calibration.csv",u_metrics)
    csv_output("predictors/ood_analysis.csv",groups)
    csv_output("predictors/heldout_predictions.csv",res_rows)
    np.savez_compressed(OUT/"predictors/forecasts.npz", val_dev=vd,val_cal=vc,test=te,train=tr,**pred)
    joblib.dump(models,OUT/"predictors/models.joblib",compress=3)
    config["fit_eval_and_save_wall_seconds"]=time.perf_counter()-t0
    (OUT/"predictors/model_config.json").write_text(json.dumps(config,indent=2)+"\n")
    print("Completed models, saved evaluation package",config["fit_eval_and_save_wall_seconds"],flush=True)


if __name__ == "__main__":
    main()
