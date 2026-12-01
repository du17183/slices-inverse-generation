"""Frozen-split rank sensitivity, chemical confounding and CPU prediction."""
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

root=Path(os.environ["P4"])
rows=[json.loads(s) for s in (root/"periodic_rank/structures.jsonl").read_text().splitlines()]
assert len(rows)==2379
rng=np.random.default_rng(2601121)
folds=("train","val","test")
methods=("official","econnn","crystalnn","brunnernn","mininn")
labels=("formation_energy_per_atom","band_gap")
transition=set("Sc Ti V Cr Mn Fe Co Ni Cu Zn Y Zr Nb Mo Tc Ru Rh Pd Ag Cd Hf Ta W Re Os Ir Pt Au Hg".split())


def write(path,records):
    with (root/path).open("x",newline="") as f:
        writer=csv.DictWriter(f,dict.fromkeys(k for row in records for k in row))
        writer.writeheader()
        writer.writerows(records)


def details(row,method):
    return row["official"] if method=="official" else row["alternatives"][method]


def val(row,method,key="rank_max_component"):
    return details(row,method).get(key)


def wilson(k,n):
    if not n:
        return (None,None)
    p=k/n
    z=1.959963984540054
    d=1+z*z/n
    a=z*(p*(1-p)/n+z*z/(4*n*n))**.5
    return ((p+z*z/(2*n)-a)/d,(p+z*z/(2*n)+a)/d)


def q95(values):
    return tuple(map(float,np.quantile(values,[.025,.975])))


distribution=[]
components=[]
chemistry={}
for method in methods:
    for fold in (*folds,"all"):
        cohort=[r for r in rows if fold=="all" or r["split"]==fold]
        checked=[r for r in cohort if val(r,method) is not None]
        counts=Counter(val(r,method) for r in checked)
        ncomp=[val(r,method,"n_components") for r in checked]
        native=[val(r,method,"native_strict_on_fixed_subset") if method!="official" else r["historical_strict"] for r in checked]
        distribution.append(dict(method=method,split=fold,n=len(cohort),n_ok=len(checked),errors=len(cohort)-len(checked),
            **{f"rank{i}":counts[i] for i in range(4)},global_vs_max_diff=sum(
             val(r,method,"rank_global")!=val(r,method) for r in checked),
            one_component=ncomp.count(1),multiple=sum(x>1 for x in ncomp),mean_n_components=np.mean(ncomp),
            mean_atoms=np.mean([r["n_atoms_SLICES" if method=="official" else "n_atoms_CIF"] for r in checked]),
            mean_archived_tokens=np.mean([r["tokens"] for r in checked]),n_checked_native=sum(x is not None for x in native),
            native_true=native.count(True)))
    for row in rows:
        info=details(row,method)
        for i,c in enumerate(info.get("components",[])):
            components.append(dict(method=method,split=row["split"],id=row["id"],component=i,rank_global=info["rank_global"],**c))
    for rank in range(4):
        chosen=[r for r in rows if val(r,method)==rank]
        es=Counter(); bonds=Counter(); deg=Counter()
        for r in chosen:
            es.update(r["elements"]); bonds.update(details(r,method)["bond_element_pairs"])
            deg.update({int(k):v for k,v in details(r,method)["degree_hist"].items()})
        chemistry[method,str(rank)]=dict(n=len(chosen),mean_atoms=float(np.mean([r["n_atoms_CIF"] for r in chosen])) if chosen else None,
                  elements=dict(es),degree=dict(deg),bond_element_pair_counts=dict(bonds),crystal_system=dict(
                      Counter(r["crystal_system"] for r in chosen)),prototype_proxy=dict(Counter(r["prototype_proxy"] for r in chosen)),
                  space_group=dict(Counter(r["symmetry"].get("space_group","UNKNOWN") for r in chosen)),
                  chemical_system=dict(Counter(r["chem_system"] for r in chosen)))
write("periodic_rank/rank_distribution.csv",distribution)
write("periodic_rank/component_statistics.csv",components)
(root/"periodic_rank/chemistry_by_rank.json").write_text(json.dumps({"/".join(k):v for k,v in chemistry.items()},indent=2))
sensitivity=[]
for a,b in combinations(methods,2):
    cohort=[r for r in rows if val(r,a) is not None and val(r,b) is not None]
    changed=sum(val(r,a)!=val(r,b) for r in cohort)
    lo,hi=wilson(changed,len(cohort))
    sensitivity.append(dict(method_a=a,method_b=b,n=len(cohort),rank_changed=changed,
        ci_low=lo,ci_high=hi,components_changed=sum(val(r,a,"n_components")!=val(r,b,"n_components") for r in cohort),
        median_edge_change=np.median([val(r,b,"edge_count")-val(r,a,"edge_count") for r in cohort]),
        edge_change_count=sum(val(r,b,"edge_count")!=val(r,a,"edge_count") for r in cohort),
        rank_transitions=json.dumps({f"{x}->{y}":n for (x,y),n in Counter((val(r,a),val(r,b)) for r in cohort).items()})))
write("periodic_rank/algorithm_sensitivity.csv",sensitivity)

prevalence=[]
for method in methods:
    wt=[r for r in rows if r["split"]=="train" and val(r,method)!=None]
    k=sum(val(r,method)<3 for r in wt)
    for fold in ("val","test"):
        wt2=[r for r in rows if r["split"]==fold and val(r,method)!=None]
        l=sum(val(r,method)<3 for r in wt2)
        p,q=k/len(wt),l/len(wt2)
        test=fisher_exact([[k,len(wt)-k],[l,len(wt2)-l]]) if k+l else None
        pci,qci=wilson(k,len(wt)),wilson(l,len(wt2))
        prevalence.append(dict(method=method,comparison=fold,train_low=k,train_n=len(wt),other_low=l,other_n=len(wt2),
             risk_difference=q-p,risk_difference_ci_low=q-p-((q-qci[0])**2+(pci[1]-p)**2)**.5,
             risk_difference_ci_high=q-p+((qci[1]-q)**2+(p-pci[0])**2)**.5,fisher_p=test.pvalue if test else None,
             status="estimated_descriptive" if test else "constant_no_test"))
write("periodic_rank/split_prevalence.csv",prevalence)

stat=[]
for method in methods:
    for fold in (*folds,"all"):
        for rank in range(4):
            bucket=[r for r in rows if (fold=="all" or r["split"]==fold) and val(r,method)==rank]
            for label in labels:
                y=np.array([r[label] for r in bucket],dtype=float)
                okay=np.isfinite(y)
                a=dict(method=method,split=fold,rank=rank,label=label,n=len(y),missing=int(np.count_nonzero(~okay)))
                if okay.any():
                    y=y[okay];quart=np.quantile(y,[.25,.5,.75])
                    a.update(mean=np.mean(y),sd=np.std(y,ddof=1) if len(y)>1 else None,
                             q25=quart[0],median=quart[1],q75=quart[2])
                stat.append(a)
write("property_analysis/property_rank_statistics.csv",stat)


def composition_features(row):
    n=row["n_atoms_CIF"]
    return {f"fraction:{k}":x/n for k,x in row["elements"].items()}


def table_row(row,other,level):
    f={"other_property":row[other]} if other else {n:row[n] for n in labels}
    if level>=1:
        f.update(composition_features(row))
    if level>=2:
        f["size"]=row["n_atoms_CIF"]
    if level==3:
        f[f"rank:{val(row,'mininn')}"]=1.0
    return f


def sparse_features(train,valset,test):
    dv=DictVectorizer()
    tr=dv.fit_transform(train)
    standard=StandardScaler(with_mean=False)
    tr=standard.fit_transform(tr)
    return tr,standard.transform(dv.transform(valset)),standard.transform(dv.transform(test))


def grouped_boot(delta,groups):
    buckets=defaultdict(list)
    for x,k in zip(delta,groups,strict=True):
        buckets[k].append(x)
    if len(buckets)<2:
        return (None,None)
    vals=np.array([(sum(v),len(v)) for v in buckets.values()])
    idx=rng.integers(0,len(vals),size=(2000,len(vals)))
    combined=vals[idx].sum(axis=1)
    return q95(combined[:,0]/combined[:,1])


cohort=[r for r in rows if val(r,"mininn") is not None]
train,valid,test=([r for r in cohort if r["split"]==f] for f in folds)
def strata(rows,key):
    return [r[key] for r in rows]


def adj_feats(r,level):
    f=composition_features(r)
    if level>=2:
        f["n_atoms"]=r["n_atoms_CIF"]
        f["tm_fraction"]=sum(v for k,v in r["elements"].items() if k in transition)/r["n_atoms_CIF"]
    if level>=3:
        f[f"prototype:{r['prototype_proxy']}"]=1.0
        f[f"system:{r['crystal_system']}"]=1.0
    return f


def partial(label,level):
    groups=np.array(strata(train,"chem_system"))
    X=[adj_feats(r,level) for r in train]
    yy=np.array([r[label] for r in train])
    zz=np.array([val(r,"mininn")<3 for r in train],dtype=float)
    ry=np.zeros(len(train))
    rz=np.zeros(len(train))
    for tr,te in GroupKFold(n_splits=5).split(X,yy,groups=groups):
        train_x,test_x,_=sparse_features([X[i] for i in tr],[X[i] for i in te],[X[i] for i in te])
        ry[te]=yy[te]-Ridge(alpha=10,solver="lsqr").fit(train_x,yy[tr]).predict(test_x)
        rz[te]=zz[te]-Ridge(alpha=10,solver="lsqr").fit(train_x,zz[tr]).predict(test_x)
    xs=defaultdict(lambda:np.zeros(2))
    for x,y,g in zip(rz,ry,groups,strict=True):
        xs[g]+=np.array([x*y,x*x])
    values=np.array(list(xs.values()))
    sample=values[rng.integers(0,len(values),size=(2000,len(values)))].sum(axis=1)
    return (float(np.dot(rz,ry)/np.dot(rz,rz)), q95(sample[:,0]/sample[:,1]))


conf=[]
for label in labels:
    conf.append(dict(graph="official",label=label,adjustment="all",status="UNIDENTIFIABLE_CONSTANT_RANK"))
    for fold in folds:
        current=[r for r in cohort if r["split"]==fold]
        low=np.array([r[label] for r in current if val(r,"mininn")<3])
        high=np.array([r[label] for r in current if val(r,"mininn")==3])
        n=len(low);m=len(high)
        raw=mannwhitneyu(low,high,alternative="two-sided",method="asymptotic")
        samples=low[rng.integers(0,n,(2000,n))].mean(axis=1)-high[rng.integers(0,m,(2000,m))].mean(axis=1)
        pc=q95(samples)
        conf.append(dict(graph="mininn",split=fold,label=label,adjustment="raw low(0–2) vs 3",
                         n_low=n,n_high=m,effect=float(low.mean()-high.mean()),ci_low=pc[0],ci_high=pc[1],
                         cliffs_delta=2*raw.statistic/(n*m)-1,distribution_overlap_pairwise=1-abs(2*raw.statistic/(n*m)-1),p_exploratory=raw.pvalue,
                         status="estimated",interval="independent structure bootstrap"))
    for level,adjust in ((1,"element fractions"),(2,"elements + size + transition-metal fraction"),
                         (3,"elements + size + transition-metal fraction + prototype/system proxy")):
        effect,ci=partial(label,level)
        conf.append(dict(graph="mininn",split="train",label=label,adjustment=adjust,n_low=sum(
            val(r,"mininn")<3 for r in train),n_high=sum(val(r,"mininn")==3 for r in train),
            effect=effect,ci_low=ci[0],ci_high=ci[1],status="estimated exploratory",
            interval="five-fold chemical-system crossfit residual slopes, cluster bootstrap conditional on residuals"))
    for key in ("chem_system","reduced_formula","prototype_proxy"):
        blocks=defaultdict(lambda:[[],[]])
        for r in train:
            if key=="prototype_proxy" and not r["prototype_complete"]:
                continue
            blocks[r[key]][int(val(r,"mininn")!=3)].append(r[label])
        common={k:(a,b) for k,(a,b) in blocks.items() if a and b}
        diffs=[float(np.mean(b)-np.mean(a)) for a,b in common.values()]
        ci=grouped_boot(diffs,list(common)) if diffs else (None,None)
        conf.append(dict(graph="mininn",split="train",label=label,adjustment=f"within {key}",n_groups=len(common),
                         n_low=sum(len(b) for _,b in common.values()),n_high=sum(len(a) for a,_ in common.values()),
                         effect=float(np.mean(diffs)) if diffs else None,ci_low=ci[0],ci_high=ci[1],
                         interval="equal-stratum bootstrap",status="exploratory" if diffs else "NO_OVERLAP"))
write("property_analysis/confounder_analysis.csv",conf)

pred=[]
for label in labels:
    pred.extend(dict(graph="official",task="predict_property",target=label,model=f"M{level}",
                     status="rank constant; M3≡M2" if level==3 else "no incremental-rank estimand")
                for level in range(4))
    alternate=next(x for x in labels if x!=label)
    ytr=np.array([r[label] for r in train]);yva=np.array([r[label] for r in valid]);yte=np.array([r[label] for r in test])
    m2=None
    for level in range(4):
        a,b,c=sparse_features(*([table_row(r,alternate,level) for r in fold] for fold in (train,valid,test)))
        options=[]
        for alpha in (.1,1.,10.,100.):
            model=Ridge(alpha=alpha,solver="lsqr").fit(a,ytr)
            options.append((mean_absolute_error(yva,model.predict(b)),alpha,model))
        metric,alpha,model=min(options,key=lambda t:(t[0],t[1]))
        est=model.predict(c)
        ae=np.abs(est-yte)
        if level==2:
            m2=ae
        ci=grouped_boot(ae-m2,strata(test,"chem_system")) if level==3 else (None,None)
        pred.append(dict(graph="mininn",task="predict_property",target=label,model=f"M{level}",status="estimated",
                         val_MAE=metric,alpha=alpha,test_n=len(test),test_MAE=ae.mean(),
                         test_RMSE=mean_squared_error(yte,est)**.5,test_R2=r2_score(yte,est),
                         test_MAE_minus_M2=(ae-m2).mean() if level==3 else None,delta_lo=ci[0],delta_hi=ci[1]))

pred.append(dict(graph="official",task="predict_rank",model="all",status="UNIDENTIFIABLE_FOUR_CLASS",
                 test_n=238,observed_class="3 only"))
ytr=np.array([val(r,"mininn") for r in train])
yva=np.array([val(r,"mininn") for r in valid])
yte=np.array([val(r,"mininn") for r in test])


def rank_score(y,p):
    predicted=np.argmax(p,axis=1)
    mx=confusion_matrix(y,predicted,labels=[0,1,2,3])
    rec=[float(mx[k,k]/mx[k].sum()) if mx[k].sum() else None for k in range(4)]
    conf=np.max(p,axis=1)
    correct=predicted==y
    bin_ids=np.minimum((conf*10).astype(int),9)
    calib=sum(np.mean(bin_ids==i)*abs(np.mean(conf[bin_ids==i])-np.mean(correct[bin_ids==i]))
              for i in range(10) if np.any(bin_ids==i))
    return dict(balanced_accuracy=np.mean([x for x in rec if x is not None]),
                macro_F1_present=f1_score(y,predicted,labels=np.unique(y),average="macro",zero_division=0),
                multiclass_Brier=np.square(p-np.eye(4)[y]).sum(axis=1).mean(),ECE_top_label_10bins=calib,
                recalls=json.dumps(rec),confusion=json.dumps(mx.tolist()))


for level in range(-1,3):
    if level==-1:
        prob=np.repeat((np.bincount(ytr,minlength=4)/len(ytr))[None,:],len(test),axis=0)
        val_brier=None;best_c=None
    else:
        a,b,c=sparse_features(*([table_row(r,None,level) for r in fold] for fold in (train,valid,test)))
        grid=[]
        for C in (.01,.1,1.,10.):
            model=LogisticRegression(C=C,max_iter=3000).fit(a,ytr)
            p_val=model.predict_proba(b)
            grid.append(((np.square(p_val-np.eye(4)[yva])).sum(axis=1).mean(),C,model))
        val_brier,best_c,model=min(grid,key=lambda t:(t[0],t[1]))
        prob=model.predict_proba(c)
    pred.append(dict(graph="mininn",task="predict_rank",target="rank_max_component",
                     model=f"M{level}" if level>=0 else "train_distribution",
                     status="estimated; only held-out ranks with positive support enter macro",
                     C=best_c,val_Brier=val_brier,test_n=len(test),**rank_score(yte,prob)))
pred.append(dict(graph="mininn",task="predict_rank",model="M3",status="not run; rank would be the target feature"))
write("property_analysis/prediction_comparison.csv",pred)
(root/"property_analysis/run_contract.json").write_text(json.dumps({
 "training_folds":{k:len(x) for k,x in zip(folds,(train,valid,test),strict=True)},
 "seed":2601121,"n_bootstrap":2000,"secondary_method":"preselected mininn",
 "rank_class_support":{k:dict(Counter(val(r,"mininn") for r in group)) for k,group in zip(folds,(train,valid,test),strict=True)},
 "property_features":"the other property only in M0, plus element fractions in M1, size in M2, rank indicators in M3",
 "classification_features":"both requested property conditions in M0, plus element fractions then size; M3 forbidden as label leakage",
 "multiple_tests":"secondary descriptive exploratory, no multiplicity-adjusted confirmatory decisions"
},indent=2))
print("All P4 statistics saved.")
