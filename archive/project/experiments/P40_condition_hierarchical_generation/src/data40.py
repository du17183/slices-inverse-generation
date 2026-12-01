"""Traceable P26 properties, confounding controls, and coarse-plan predictability."""
from collections import Counter,defaultdict

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression

from core40 import *
from features28 import ATOMS,atom_header


def make_group(row,g,source):
    y=float(row["Energy"])
    w=row["SLICES"].split()
    roles,graph=token_events(w+["<"],g)
    atoms=atom_header(w)
    assert atoms==graph.symbols and len(atoms)>0
    counts=Counter(atoms)
    comp=np.array([counts[z]/len(atoms) for z in ATOMS],dtype=float)
    sym=np.eye(len(SYMS))[SYMS.index(row["Crystal_System"])]
    ed=len(graph.edges)
    uniq=len(graph.lex.keys)
    n=len(atoms)
    f=np.array([n,len(w),ed,ed/n,uniq/n,(uniq-n+graph.components)/n,len(graph.current_cov)/n,
       graph.components,graph.lex.duplicates/max(1,ed),float(np.std(graph.degree[:n])),*map(int,graph.axis_counts)],dtype=float)
    assert row["CIF_SHA256"]==source["CIF_SHA256"] and y==float(source["Formation_Energy_eV_per_atom"])
    density=ed/n
    compact_nodes=int(np.searchsorted([6,11,16],n))
    compact_density=int(np.searchsorted([3.,4.,5.],density))
    return dict(group=row["Group_ID"],energy=y,source=source["Property_Source"],
       method=source["Calculation_Method"],dataset=source["Dataset_Version"],composition=source["Composition"],
       system=row["Crystal_System"],chemical_system="-".join(sorted(counts)),node=n,
       length=len(w),edge=ed,components=graph.components,degree_variation=float(np.std(graph.degree[:n])),
       gap=float(source["Band_Gap_eV"]),events=dict(Counter(roles)),comp=comp.tolist(),sym=sym.tolist(),graph=f.tolist(),
       n_bin=compact_nodes,edge_bin=compact_density)


def score(y,p):
    return dict(n=len(y),mae=float(mean_absolute_error(y,p)),rmse=float(np.sqrt(mean_squared_error(y,p))),
         R2=float(r2_score(y,p)),spearman=float(spearmanr(y,p).statistic) if np.ptp(p)>1e-12 else None)


def learners(train,val):
    metadata=["comp","sym","graph"]
    data={name:{k:np.asarray([r[k] for r in group],dtype=float) for k in metadata+["energy"]}
          for name,group in (("train",train),("val",val))}
    preds={}
    algorithm=lambda seed:ExtraTreesRegressor(n_estimators=160,min_samples_leaf=4,max_features=.85,random_state=seed,n_jobs=2)
    models={}
    score_table={}
    for name,k in (("composition",["comp"]),("composition_symmetry",["comp","sym"]),
                   ("composition_symmetry_size",["comp","sym"]),
                   ("composition_symmetry_size_topology",["comp","sym","graph"])):
        inputs={}
        for key,D in data.items():
            x=[D[q] for q in k]
            if name=="composition_symmetry_size":
                x.append(D["graph"][:,:2])
            inputs[key]=np.column_stack(x)
        yy=data["train"]["energy"]
        estimator=algorithm(4053).fit(inputs["train"],yy)
        pred=estimator.predict(inputs["val"])
        models[name]=estimator
        preds[name]=pred
        report=score(data["val"]["energy"],pred)
        systems=np.asarray([r["chemical_system"] for r in train])
        cf=np.zeros(len(yy))
        for fit,hold in GroupKFold(n_splits=5).split(inputs["train"],yy,systems):
            cf[hold]=algorithm(4053).fit(inputs["train"][fit],yy[fit]).predict(inputs["train"][hold])
        report["train_chemical_system_oof"]=score(yy,cf)
        score_table[name]=report
    return score_table,preds


def plan_predict(train,val):
    inf=[]
    a=np.array([[r["energy"],*r["sym"]] for r in train])
    b=np.array([[r["energy"],*r["sym"]] for r in val])
    def acc_stats(q,y):
        items=q[np.arange(len(y)),y]
        raw=-np.log(np.maximum(items,1e-15))
        target=np.eye(q.shape[1])[y]
        return dict(n=len(y),nll=float(raw.mean()),brier=float(((q-target)**2).sum(axis=1).mean()),
             accuracy=float((q.argmax(1)==y).mean())),raw
    out={}
    for target in ("n_bin","edge_bin"):
        y=np.asarray([r[target] for r in train])
        yy=np.asarray([r[target] for r in val])
        p0=np.full((7,4),1.,dtype=float)
        for s,i in zip(a[:,1:].argmax(1),y,strict=True):
            p0[s,i]+=1
        p0=p0/p0.sum(-1,keepdims=True)
        m=LogisticRegression(max_iter=1500,C=1.,random_state=40).fit(a,y)
        p=m.predict_proba(b)
        c0,x0=acc_stats(p0[b[:,1:].argmax(1)],yy)
        c1,x1=acc_stats(p,yy)
        rng=np.random.default_rng(seed_for("plan",target))
        z=x1-x0
        bi=rng.integers(len(yy),size=(10000,len(yy)))
        out[target]=dict(baseline=c0,conditional=c1,nll_delta=float(z.mean()),
            paired_ci=np.quantile(z[bi].mean(1),[.025,.975]).tolist(),validation_class_counts=Counter(yy.tolist()),
            train_class_counts=Counter(y.tolist()))
        for i,r in enumerate(val):
            inf.append(dict(group=r["group"],target=target,true=int(yy[i]),nll_baseline=float(x0[i]),nll_condition=float(x1[i])))
    return out,inf


def main():
    sourcepath=P26/"reports/P26_dataset_A_manifest.csv"
    core=[r for r in vocab_read_csv(sourcepath) if r["Split"] in ("train","val")]
    src={r["Group_ID"]:r for r in core}
    g=prepare_vocab()
    train=[make_group(r,g,src[r["Group_ID"]]) for r in vocab_read_csv(INPUTS/"A_train.csv")]
    val=[make_group(r,g,src[r["Group_ID"]]) for r in vocab_read_csv(INPUTS/"A_val.csv")]
    good=[*train,*val]
    assert len(train)==1847 and len(val)==238
    assert len({r["group"] for r in good})==len(good)
    tt,pp=learners(train,val)
    plan,pl=plan_predict(train,val)
    y=np.array([r["energy"] for r in train])
    yy=np.array([r["energy"] for r in val])
    dims=(("node",False),("edge",False),("length",False),("components",True),("degree_variation",False))
    metrics={}
    for key,discrete in dims:
        x=np.array([r[key] for r in train])
        rho=float(spearmanr(y,x).statistic) if np.ptp(x)>1e-12 else None
        mi=float(mutual_info_regression(x[:,None],y,discrete_features=discrete,random_state=40,n_neighbors=5)[0])
        rng=np.random.default_rng(seed_for("MI",key))
        q=[float(mutual_info_regression(x[:,None],rng.permutation(y),discrete_features=discrete,random_state=40,
                                       n_neighbors=5)[0]) for _ in range(30)]
        metrics[key]=dict(rho=rho,mi_nats=mi,null_p95=float(np.quantile(q,.95)))
    repeats=defaultdict(list)
    for row in good:
        repeats[row["composition"],row["system"]].append(row)
    repeated=[r for r in repeats.values() if len(r)>=2]
    def within(group,key):
        x=np.array([r[key] for r in group])
        return x-x.mean()
    within_y=np.concatenate([within(r,"energy") for r in repeated])
    within_x=np.concatenate([within(r,"edge") for r in repeated])
    within_r=float(spearmanr(within_y,within_x).statistic) if np.std(within_x)>0 else None
    rng=np.random.default_rng(seed_for("residual_topology"))
    empirical=[]
    groups_count=len(repeated)
    for _ in range(2000):
        choices=[repeated[i] for i in rng.integers(groups_count,size=groups_count)]
        x=np.concatenate([within(r,"edge") for r in choices])
        z=np.concatenate([within(r,"energy") for r in choices])
        if np.std(x)>0 and np.std(z)>0:
            empirical.append(float(spearmanr(z,x).statistic))
    comp_resid={}
    for i,row in enumerate(val):
        sys=row["chemical_system"]
        comp_resid.setdefault(sys,[]).append(i)
    diff=abs(yy-pp["composition_symmetry_size_topology"])-abs(yy-pp["composition_symmetry_size"])
    gs=list(comp_resid.values())
    block_diff=[[float(diff[idx].sum()),len(idx)] for idx in gs]
    rng=np.random.default_rng(seed_for("validation_data_bootstrap"))
    draws=np.asarray(block_diff)[rng.integers(len(gs),size=(10000,len(gs)))].sum(1)
    topology=dict(delta_mae=float(diff.mean()),by_chemical_system_CI=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist(),
                  seen_exact_composition_system_repeated_groups=len(repeated),rows_in_repeat=len(within_x),
                  within_same_formula_and_crystal_system_rho=within_r,
                  repeated_group_rho_CI=np.quantile(empirical,[.025,.975]).tolist() if empirical else None,
                  val_chemical_systems=len(gs),validation_system_without_training=sum(r["chemical_system"] not in {q["chemical_system"] for q in train} for r in val))
    proxy=vocab_read_csv(P28/"data/predictor_validation_rows.csv")
    p0={r["group"]:r for r in proxy if r["model"]=="P0"}
    p1={r["group"]:r for r in proxy if r["model"]=="P1"}
    assert len(p0)==len(p1)==238 and set(p0)==set(p1)=={r["group"] for r in val}
    pd0=np.array([float(p0[r["group"]]["estimate"]) for r in val])
    pd1=np.array([float(p1[r["group"]]["estimate"]) for r in val])
    assert all(float(p0[r["group"]]["target"])==r["energy"] for r in val)
    pv={}
    for lab in ("whole",*VALUES):
        valid=np.ones(len(val),dtype=bool) if lab=="whole" else abs(yy-VALUES[lab])<=.35
        pv[lab]={k:score(yy[valid],v[valid]) for k,v in (("mean",np.full(len(val),float(y.mean()))),("P1",pd1),("P0",pd0))}
    src_method=Counter(r["method"] for r in good)
    g209=Counter(r["chemical_system"] for r in train)
    hx=(-4.5,-4,-3.5,-3,-2.5,-2,-1.5,-1,-.5,0,.10)
    hist=np.histogram(y,hx)[0]
    windows={label:{s:sum(r["system"]==s and abs(r["energy"]-target)<=.175 for r in train) for s in SYMS}
             for label,target in VALUES.items()}
    a4={}
    for group,rr in (("train",train),("validation",val)):
        a4[group]=dict(groups=len(rr),bandgap_zero=sum(r["gap"]==0 for r in rr),
                      within_eform=sum(abs(r["energy"]+1)<=.35 for r in rr),
                      within_joint=sum(abs(r["energy"]+1)<=.35 and abs(r["gap"]-2)<=.35 for r in rr))
    by_slices=defaultdict(list)
    for r in [row for row in vocab_read_csv(INPUTS/"A_train.csv")+vocab_read_csv(INPUTS/"A_val.csv")]:
        by_slices[r["SLICES"]].append(r["Energy"])
    conflict=sum(len({float(v) for v in x})>1 for x in by_slices.values())
    bounded=[]
    for lower,upper in zip(hx[:-1],hx[1:],strict=True):
        bins=[r for r in train if lower<=r["energy"]<upper]
        if bins:
            bounded.append(dict(lower=lower,upper=upper,n=len(bins),median_nodes=float(np.median([r["node"] for r in bins])),
                     median_length=float(np.median([r["length"] for r in bins])),systems=Counter(r["system"] for r in bins),
                     top_chemical_systems=Counter(r["chemical_system"] for r in bins).most_common(6)))
    bucket_y=np.digitize(y,[-2.5,-1.5,-.75,-.25])
    from sklearn.metrics import adjusted_mutual_info_score
    ami={k:float(adjusted_mutual_info_score(bucket_y, [r[k] for r in train])) for k in ("chemical_system","system","composition")}
    data=dict(train=len(train),val=len(val),regression=tt,topology_control=topology,plan=plan,proxy=pv,
         provenance=dict(method=src_method,traceable_source=Counter(r["source"] for r in good),
             exact_string_label_conflicts=conflict,audit_scope="Train+Validation only"),
         bin_edges=hx,histogram=hist.tolist(),target_windows_crystal_system=windows,bands=bounded,
         composition_context=dict(unique_chemical_systems=len(g209),singletons=sum(v==1 for v in g209.values()),
                                  adjusted_MI_with_energy_bin_nats_not_applicable=ami),
         structural_correlation=metrics,joint_support=a4)
    csv_out(DATA/"heldout_coarse_plan_predictions.csv",pl)
    csv_out(DATA/"data_features.csv", [{k:v for k,v in r.items() if k not in ("comp","sym","graph")} | {"split":sp}
                                     for sp,s in [("train",train),("validation",val)] for r in s])
    dump(DATA/"condition_data_analysis.json",data)
    print("Data audit complete",topology,plan,flush=True)


if __name__=="__main__":
    main()
