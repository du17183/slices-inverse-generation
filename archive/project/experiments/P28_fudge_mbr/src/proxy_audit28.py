"""Group-disjoint P0/P1/P2 comparison and calibrated proxy error intervals."""
import math
from collections import Counter
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor

from features28 import atom_header,vectorize
from io28 import HERE,PLAN,CENTER,HALF,rows,csv_out,dump,read,digest
from proxy_inference28 import split_groups


def learner(group,kind):
    model=ExtraTreesRegressor(n_estimators=192,min_samples_leaf=3,max_features=0.85,
               random_state=PLAN["seed"],n_jobs=6)
    model.fit(vectorize(group,kind),[float(r["Energy"]) for r in group])
    return model


def conformal(errors,coverage=.8):
    scores=np.sort(np.asarray(errors))
    n=len(scores)
    if n==0:
        raise ValueError("No calibration scores")
    idx=min(n,max(1,math.ceil((n+1)*coverage)))-1
    return float(scores[idx])


def confidence(base,other):
    d=np.asarray(base)-np.asarray(other)
    ix=np.random.default_rng(PLAN["seed"]).integers(len(d),size=(15000,len(d)))
    return [float(d.mean()),*np.quantile(d[ix].mean(axis=-1),[.025,.975]).tolist()]


def category(p):
    return "pred_low" if p<CENTER-HALF else ("pred_near" if p<=CENTER+HALF else "pred_high")


def metric(records):
    if not records:
        return None
    y=np.array([r["target"] for r in records])
    p=np.array([r["estimate"] for r in records])
    delta=p-y
    corr=spearmanr(y,p).statistic if len(y)>2 and np.ptp(y)>0 and np.ptp(p)>0 else None
    r2=1-(delta**2).sum()/((y-y.mean())**2).sum() if np.ptp(y)>0 else None
    flags=[r["lower_80"]<=r["target"]<=r["upper_80"] for r in records]
    absolute=np.abs(delta)
    boot=confidence(absolute,np.zeros(len(absolute)))
    return dict(n=len(y),mae=float(absolute.mean()),mae_ci=boot[1:],rmse=float(np.sqrt((delta**2).mean())),
          r2=float(r2) if r2 is not None else None,spearman=float(corr) if corr is not None and np.isfinite(corr) else None,
          bias=float(delta.mean()),coverage_80=float(np.mean(flags)),
          mean_width_80=float(np.mean([r["upper_80"]-r["lower_80"] for r in records])),
          actual_in_window=int((abs(y-CENTER)<=HALF).sum()),pred_in_window=int((abs(p-CENTER)<=HALF).sum()),
          both_in_window=int(((abs(y-CENTER)<=HALF)&(abs(p-CENTER)<=HALF)).sum()))


def main():
    begun=time.monotonic()
    groups=split_groups()
    pc={r["group"]:r for r in rows(HERE/"data/proxy_P0_CPU_predictions.csv")}
    trained={k:(kind,learner(groups["fit"],kind)) for k,kind in
             (("P1","composition"),("P2","full_slices"))}
    for name,(kind,m) in trained.items():
        joblib.dump(m,HERE/"data"/f"{name}.joblib",compress=3)
    vals={}
    calibrators={}
    raw_rows=[]
    errors=[]
    for name in ("P0","P1","P2"):
        series={}
        for cohort in ("calibration","validation"):
            rs=groups[cohort]
            if name=="P0":
                predicted=[float(pc[r["Group_ID"]]["value"]) if pc[r["Group_ID"]]["value"]!="" else None for r in rs]
            else:
                kind,m=trained[name]
                predicted=m.predict(vectorize(rs,kind)).tolist()
            series[cohort]=[(r,p) for r,p in zip(rs,predicted,strict=True) if p is not None]
            for r,p in zip(rs,predicted,strict=True):
                if p is None:
                    errors.append(dict(model=name,group=r["Group_ID"],cohort=cohort,error=pc[r["Group_ID"]]["error"]))
        cal=series["calibration"]
        global_q=conformal([abs(float(r["Energy"])-p) for r,p in cal])
        qs={"default":global_q}
        ns={}
        for cat in ("pred_low","pred_near","pred_high"):
            same=[abs(float(r["Energy"])-p) for r,p in cal if category(p)==cat]
            qs[cat]=conformal(same) if len(same)>=20 else global_q
            ns[cat]=len(same)
        calibrators[name]=dict(q80=qs,calibration_bin_n=ns)
        rr=[]
        for r,p in series["validation"]:
            q=qs[category(p)]
            a=atom_header(r["SLICES"].split())
            rr.append(dict(model=name,group=r["Group_ID"],target=float(r["Energy"]),estimate=p,
                 abs_error=abs(float(r["Energy"])-p),lower_80=p-q,upper_80=p+q,
                 uncertainty_radius_80=q,composition=r["Composition"],elements="|".join(sorted(set(a))),
                 composition_n_elements=len(set(a))))
        vals[name]=rr
        raw_rows.extend(rr)
    # All headline comparisons use exactly the same validation structures; missingness is separately recorded.
    intersection=set.intersection(*[{r["group"] for r in v} for v in vals.values()])
    c={k:[r for r in rr if r["group"] in intersection] for k,rr in vals.items()}
    cut={}
    for k,rr in c.items():
        frequent=Counter(e for r in rr for e in r["elements"].split("|"))
        slices={"all":rr,"true_near":[r for r in rr if abs(r["target"]-CENTER)<=HALF],
            "true_low":[r for r in rr if r["target"]<CENTER-HALF],
            "true_high":[r for r in rr if r["target"]>CENTER+HALF],
            "predicted_near":[r for r in rr if abs(r["estimate"]-CENTER)<=HALF]}
        slices.update({f"n_elements_{n}":[r for r in rr if r["composition_n_elements"]==n] for n in (1,2,3,4,5,6)})
        slices.update({f"contains_{e}":[r for r in rr if e in r["elements"].split("|")]
                            for e,n in frequent.most_common() if n>=12})
        cut[k]={s:metric(frame) for s,frame in slices.items() if frame}
    p0={r["group"]:r for r in c["P0"]}
    references={}
    for k in ("P1","P2"):
        other={r["group"]:r for r in c[k]}
        references[k]={}
        for focus in ("all","true_near"):
            ids=sorted(i for i in p0 if focus=="all" or abs(p0[i]["target"]-CENTER)<=HALF)
            references[k][focus]=confidence([p0[i]["abs_error"] for i in ids],[other[i]["abs_error"] for i in ids])
    near=cut["P0"]["true_near"]
    p=PLAN["proxy_gate"]
    admissible=dict(near_n=near["n"]>=p["min_near_pairs"],
           better_than_both=all(x["all"][2]<0 for x in references.values()),
           near_mae=near["mae"]<=p["require_near_mae_at_most"],
           near_coverage=near["coverage_80"]>=p["require_near_80pct_coverage_at_least"])
    csv_out(HERE/"data"/"predictor_validation_rows.csv",raw_rows)
    csv_out(HERE/"data"/"predictor_failures.csv",errors,["model","group","cohort","error"])
    dump(HERE/"data/proxy_audit.json",dict(n_expected=len(groups["validation"]),complete_pairs=len(intersection),
         fit_n=len(groups["fit"]),calibration_n=len(groups["calibration"]),summary=cut,paired_delta=references,
         calibrators=calibrators,gate=admissible,pass_gate=all(admissible.values()),
         test_used=False,seconds=time.monotonic()-begun))
    print("Proxy gate",admissible, "near",near,"paired",references,flush=True)


if __name__=="__main__":
    main()
