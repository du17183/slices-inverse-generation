"""Composition-aware out-of-fold baselines, nested residual probes and shortcuts."""
from collections import Counter, defaultdict
from itertools import combinations
from time import monotonic

from scipy.stats import spearmanr
from pymatgen.core import Element
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from common42 import *
from metrics42 import GroupResampling,interval,ranking

ATOMS=[str(Element.from_Z(n)) for n in range(1,119)]
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
MODELS={"C":"C","B1":"C n","B2":"C n system","B3":"C n system node L",
        "F1":"C system","F2":"C node","F3":"C topo","F4":"C geom","F5_K1":"C n system node L topo geom lattice sg"}
BASE=("B0","C","B1","B2","B3","C_ridge","C_RF")
PAIRS=("random","C","F1","F2","F3","F4","F5_K1","R_all")


def features(rows):
    element=np.array([[json.loads(r["element_fraction"]).get(a,0.) for a in ATOMS] for r in rows])
    mass=np.array([float(Element(a).atomic_mass) for a in ATOMS])
    x=np.array([float(Element(a).X) if a in {"O"} or np.any(element[:,i]) else float("nan")
                for i,a in enumerate(ATOMS)])
    valid=np.isfinite(x).astype(float)
    x=np.nan_to_num(x)
    frac=element @ valid
    avg=(element@x)/np.maximum(1e-12,frac)
    exdev=np.sqrt(np.maximum(0,(element@x**2)/np.maximum(1e-12,frac)-avg**2))
    atomic=np.arange(1,119)
    z_mean=element @ atomic
    z_sd=np.sqrt(np.maximum(0,element@atomic**2-z_mean**2))
    composition=np.column_stack([element,z_mean,z_sd,element@mass,avg,exdev,1-frac,(element>0).sum(1)])
    sg=np.zeros((len(rows),231))
    for i,r in enumerate(rows):
        j=int(r["space_group_001"]) if r["space_group_reliable"]=="True" else 0
        sg[i,j]=1.
    comps=dict(C=composition,system=np.eye(7)[[SYSTEMS.index(r["system"]) for r in rows]],sg=sg)
    comps.update({name:np.array([float(r[k]) for r in rows])[:,None] for name,k in (("n","n_atoms"),("node","n_node"),("L","length"))})
    comps.update({nm:np.array([json.loads(r[nm2]) for r in rows],dtype=float)
                  for nm,nm2 in (("topo","topology"),("geom","geometry"),("lattice","lattice"))})
    combined={k:np.column_stack([comps[n] for n in v.split()]) for k,v in MODELS.items()}
    assert all(np.isfinite(x).all() for x in combined.values())
    return comps,combined


def reg(kind="ET",seed=SEED):
    if kind=="ET":
        return ExtraTreesRegressor(n_estimators=128,min_samples_leaf=3,max_features=.85,random_state=seed,n_jobs=4)
    if kind=="RF":
        return RandomForestRegressor(n_estimators=128,min_samples_leaf=3,max_features=.85,random_state=seed,n_jobs=4)
    if kind=="Ridge":
        return make_pipeline(StandardScaler(),Ridge(alpha=10.))
    raise ValueError(kind)


def groups_split(rows, selector, method, seed, include_singletons=False):
    selector=np.asarray(selector,dtype=int)
    keys=np.array([rows[i]["comp_key"] for i in selector])
    if method=="A":
        it=GroupKFold(n_splits=5)
        return [(selector[t],selector[v]) for t,v in it.split(keys,groups=keys)]
    if method!="B": raise ValueError(method)
    g=defaultdict(list)
    for v,k in zip(selector,keys,strict=True): g[k].append(int(v))
    rng=np.random.default_rng(seed)
    fold=[[] for _ in range(5)]
    d=np.zeros(5,dtype=int)
    for idx in sorted(g.values(),key=lambda ii:(-len(ii),rows[ii[0]]["comp_key"])):
        if len(idx)<2 and not include_singletons: continue
        start=int(rng.choice(np.flatnonzero(d==d.min())))
        for j,v in enumerate(rng.permutation(idx)):
            pos=(start+j)%5
            fold[pos].append(v)
            d[pos]+=1
    out=[(np.setdiff1d(selector,v),np.array(sorted(v))) for v in fold]
    assert all(len(t) and len(v) for t,v in out)
    return out


def no_leak(rows,t,v,method,score):
    assert len(set(t)&set(v))==0
    tc={rows[i]["crystal_identity"] for i in t}
    vc={rows[i]["crystal_identity"] for i in v}
    assert tc.isdisjoint(vc)
    tf={rows[i]["comp_key"] for i in t}
    vf={rows[i]["comp_key"] for i in v}
    if method=="A":
        assert tf.isdisjoint(vf)
    if method=="B" and score:
        assert vf.issubset(tf)


def predict_reg(x,y,t,v,kind="ET",seed=SEED):
    return reg(kind,seed).fit(x[t],y[t]).predict(x[v])


def peers(rows,y,t,v):
    by=defaultdict(list)
    for i in t:by[rows[i]["comp_key"]].append(y[i])
    return np.array([np.mean(by[rows[i]["comp_key"]]) for i in v])


def inner_labels(rows,x,y,t,method):
    split=groups_split(rows,t,method,SEED+601,include_singletons=True)
    pred=np.full(len(rows),np.nan)
    for aa,bb in split:
        no_leak(rows,aa,bb,method,False)
        pred[bb]=predict_reg(x,y,aa,bb)
    assert np.isfinite(pred[t]).all()
    return y[t]-pred[t]


def fold_predictions(rows,x,components,y,t,v,method,residual,extras):
    out={"B0":np.full(len(v),y[t].mean())}
    for model in MODELS: out[model]=predict_reg(x[model],y,t,v)
    if extras:
        for nm,kind in (("C_ridge","Ridge"),("C_RF","RF")):
            out[nm]=predict_reg(x["C"],y,t,v,kind)
        out["C_seed2"]=predict_reg(x["C"],y,t,v,seed=SEED+1)
        out["C_seed3"]=predict_reg(x["C"],y,t,v,seed=SEED+2)
    if method=="B":out["B_peer"]=peers(rows,y,t,v)
    if residual:
        res=inner_labels(rows,x["C"],y,t,method)
        for key,cols,kind in (("R_controls",x["B3"],"ET"),("R_all",x["F5_K1"],"ET"),
                              ("R_all_ridge",x["F5_K1"],"Ridge"),
                              ("R_geometry_only",components["geom"],"ET")):
            rhat=reg(kind).fit(cols[t],res).predict(cols[v])
            out[key]=out["C"]+rhat
    return out


def run(rows,x,comp,y,splits,method,scope):
    full=defaultdict(lambda:np.full(len(rows),np.nan))
    fold=np.full(len(rows),-1)
    fold_info=[]
    for j,(t,v) in enumerate(splits,1):
        no_leak(rows,t,v,method,True)
        assert all(rows[i]["split"]=="train" for i in t)
        fold[v]=j
        preds=fold_predictions(rows,x,comp,y,t,v,method,True,True)
        for k,p in preds.items():full[k][v]=p
        print(scope,"fold",j,len(t),len(v),flush=True)
        fold_info.append(dict(fold=j,train_n=len(t),evaluation_n=len(v),
           train_groups=len({rows[i]["comp_key"] for i in t}),eval_groups=len({rows[i]["comp_key"] for i in v})))
    sel=np.flatnonzero(fold>=0)
    subset=[rows[i]["comp_key"] for i in sel]
    out=GroupResampling(subset)
    measures={k:out.metrics(y[sel],v[sel]) for k,v in full.items() if not k.startswith("C_seed")}
    comparisons={}
    comparisons_for=[("C","B0"),("B1","C"),("B2","B1"),("B3","B2"),("F5_K1","B3"),
         ("R_all","B3"),("R_all","R_controls"),("R_all","C"),("R_geometry_only","C"),
         ("F3","C"),("F4","C"),("F1","C"),("F2","C"),("R_all_ridge","B3")]
    if method=="B":comparisons_for.extend((("F5_K1","B_peer"),("R_all","B_peer")))
    for a,b in comparisons_for:
        dn=abs(y[sel]-full[a][sel])-abs(y[sel]-full[b][sel])
        comparisons[f"{a}_minus_{b}"]=out.weighted_mean(dn)
    r=y[sel]-full["C"][sel]
    shifts=np.maximum(abs(full["C_seed2"][sel]-full["C"][sel]),abs(full["C_seed3"][sel]-full["C"][sel]))
    energy=dict(mean=out.weighted_mean(r),abs_mean=out.weighted_mean(abs(r)),
      sd=float(r.std()),min=float(r.min()),max=float(r.max()),seed_abs_shift=out.weighted_mean(shifts),
      quantiles=np.quantile(r,[.025,.25,.5,.75,.975]).tolist())
    if scope in ("OOF_A","OOF_B"):
        comparison=full["C"][sel]
        f=full["R_all"][sel]-comparison
        energy["R_all_on_OOF_residual"]=out.metrics(r,f)
        energy["R_controls_on_OOF_residual"]=out.metrics(r,full["R_controls"][sel]-comparison)
    ids=[]
    for i in sel:
        v=rows[i]
        ids.append(dict(scope=scope,fold=int(fold[i]),group=v["group"],comp_key=v["comp_key"],formula=v["formula"],
            split=v["split"],source=v["source"],actual=float(y[i]),composition_OOF=float(full["C"][i]),
            residual_C=float(y[i]-full["C"][i]),predicted_residual_all=float(full["R_all"][i]-full["C"][i]),
            **{k:float(z[i]) for k,z in full.items()}))
    return dict(status="EXECUTED",n=len(sel),compositions=len(set(subset)),folds=fold_info,models=measures,
                paired_comp_bootstrap=comparisons,residual=energy),ids,full,fold


def pair_out(rows,x,y,train,need):
    by=defaultdict(list)
    for i in train:by[rows[i]["comp_key"]].append(i)
    out=[]
    for k,ii in sorted(by.items()):
        if len(ii)<3:continue
        for a,b in combinations(sorted(ii,key=lambda j:rows[j]["group"]),2):
            v=np.array([a,b]); t=np.setdiff1d(train,v)
            no_leak(rows,t,v,"B",True)
            p=fold_predictions(rows,x,need,y,t,v,"B",True,False)
            temp=dict(scope="PAIR_B",comp_key=k,left=rows[a]["group"],right=rows[b]["group"],truth_gap=y[b]-y[a],random=0.)
            temp.update({nm:p[nm][1]-p[nm][0] for nm in PAIRS if nm!="random"})
            out.append(temp)
    return out


def rank_a(rows,y,train,full,fold):
    by=defaultdict(list)
    for i in train:by[rows[i]["comp_key"]].append(i)
    out=[]
    for comp,ii in sorted(by.items()):
        if len(ii)<2:continue
        g=np.unique(fold[ii])
        assert len(g)==1 and g[0]>0
        for a,b in combinations(sorted(ii,key=lambda j:rows[j]["group"]),2):
            d=dict(scope="PAIR_A",comp_key=comp,left=rows[a]["group"],right=rows[b]["group"],
                   truth_gap=y[b]-y[a],random=0.)
            d.update({n:float(full[n][b]-full[n][a]) for n in PAIRS if n!="random"})
            out.append(d)
    return out


def shortcuts(rows,arrays,splits,y,train,pairs):
    oxygen=np.array(["O" in json.loads(r["element_fraction"]) for r in rows],dtype=int)
    p=np.full(len(rows),np.nan)
    for t,v in splits:
        est=make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=1000,random_state=SEED))
        p[v]=est.fit(arrays["geom"][t],oxygen[t]).predict_proba(arrays["geom"][v])[:,1]
    tt=oxygen[train]
    keys=[rows[i]["comp_key"] for i in train]
    assert len(set(tt))==2
    gb=GroupResampling(keys,count=2000)
    auc=[]
    for w in gb.draws:
        ww=w[gb.codes]
        if len(set(tt[ww>0]))>1:auc.append(roc_auc_score(tt,p[train],sample_weight=ww))
    report=dict(oxygen_groups=len(set(keys)),oxygen_n=len(train),oxygen_positive=int(tt.sum()),oxygen_auc=float(roc_auc_score(tt,p[train])),oxygen_auc_ci=interval(auc))
    matrices={}
    for key,a in (("nodes",arrays["node"][train,0]),("length",arrays["L"][train,0]),("cif_size",arrays["n"][train,0]),("geometry_volume",arrays["geom"][train,24])):
        metrics=GroupResampling(keys).metrics(y[train],a)
        matrices[key]=metrics["spearman"]
    report["energy_rank"]=matrices
    if pairs:
        ix={r["group"]:i for i,r in enumerate(rows)}
        gaps=np.array([abs(q["truth_gap"]) for q in pairs])
        keys=[r["comp_key"] for r in pairs]
        vr=[]
        for q in pairs:
            a,b=[arrays["geom"][ix[q[k]]] for k in ("left","right")]
            dist=1-.75*float(np.dot(a[:24],b[:24]))-.25*float(np.exp(-abs(a[24]-b[24])))
            vr.append(dist)
        out=GroupResampling(keys).metrics(gaps,np.array(vr))
        report["same_composition_distance_abs_gap"]={k:out[k] for k in ("rows","groups","pearson","spearman")}
    return report


def main():
    begin=monotonic()
    rows=csvrows(DATA/"eligible_features.csv")
    y=np.asarray([float(r["eform"]) for r in rows])
    arrays,x=features(rows)
    train=np.array([i for i,r in enumerate(rows) if r["split"]=="train"])
    valid=np.array([i for i,r in enumerate(rows) if r["split"]=="validation"])
    assert len(train)==1847 and len(valid)==238
    a=groups_split(rows,train,"A",SEED)
    b=groups_split(rows,train,"B",SEED)
    c_train={rows[i]["comp_key"] for i in train}
    distinct=np.array([i for i in valid if rows[i]["comp_key"] not in c_train],dtype=int)
    known=np.array([i for i in valid if rows[i]["comp_key"] in c_train],dtype=int)
    designs=[("OOF_A","A",a),("OOF_B","B",b),("LOCKED_VAL_A","A",[(train,distinct)]),
             ("LOCKED_VAL_B","B",[(train,known)])]
    summary={}
    entries=[]
    splits_meta={}
    rankers={}
    for label,mode,sets in designs:
        splits_meta[label]=[dict(fold=k,fitting=[rows[i]["group"] for i in t],evaluation=[rows[i]["group"] for i in v])
                             for k,(t,v) in enumerate(sets,1)]
        if not len(sets[0][1]):
            summary[label]={"status":"NO_SUPPORTED_ROWS"}
            continue
        s,p,models,fold=run(rows,x,arrays,y,sets,mode,label)
        summary[label]=s
        entries.extend(p)
        if label=="OOF_A":rankers["A"]=rank_a(rows,y,train,models,fold)
    table(DATA/"oof_predictions.csv",[r for r in entries if r["scope"].startswith("OOF")])
    table(DATA/"residual_dataset.csv",[{k:r[k] for k in ("scope","fold","group","comp_key","source","actual","composition_OOF","residual_C","predicted_residual_all")}
           for r in entries if r["scope"].startswith("OOF")])
    table(DATA/"locked_validation_predictions.csv",[r for r in entries if r["scope"].startswith("LOCKED")])
    dump(DATA/"cross_validation_splits.json",splits_meta)
    # Pair-held-out for >=3: both target structures are withheld together.
    rankers["B"]=pair_out(rows,x,y,train,arrays)
    rs={k:ranking(v,PAIRS) for k,v in rankers.items()}
    table(DATA/"within_composition_ranking_predictions.csv",rankers["A"]+rankers["B"])
    dump(DATA/"probe.json",dict(ranking=rs,shortcuts=shortcuts(rows,arrays,a,y,train,rankers["A"])))
    dump(DATA/"model_results.json",dict(results=summary,seconds=monotonic()-begin,seed=SEED,
       features=MODELS,bootstrap_draws=10000,fixed_residual_label_source="inner OOF",
       duplicate_structures_in_training_or_validation=False))
    print("All CPU metrics complete",monotonic()-begin,flush=True)


if __name__=="__main__":
    main()
