"""Predict existing P96 outputs on held-out compositions. Geometric truth is unavailable."""
from collections import Counter,defaultdict
import time

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common102 import *

SIMPLE=("n","m","k","axes","density","degree","selfloops","parallel","n_elements","composition_entropy","max_stoich")
DERIVED=("incidence_rank","individual_node_nullity","gauge_fixed_relative_dof","arc_rank","observation_rank","observation_dof")
GROUP=("global_cycle_voltage_rank","min_cycle_voltage_rank","max_cycle_voltage_rank","sum_cycle_voltage_rank",
       "finite_lift","log_lift_index","max_component_fraction")
INPUTS={"components":("k",),"nodes_edges":("n","m"),"axis_support":("axes",),"arc_rank":("arc_rank",),
        "relative_nullspace":("gauge_fixed_relative_dof",),"simple":SIMPLE,
        "simple_plus_derived":SIMPLE+DERIVED,"simple_plus_voltage":SIMPLE+GROUP,"joint":SIMPLE+DERIVED+GROUP}
MAKERS={
    "LR":lambda:make_pipeline(StandardScaler(),LogisticRegression(C=1.,max_iter=700,random_state=102)),
    "RF":lambda:RandomForestClassifier(n_estimators=80,max_depth=6,min_samples_leaf=12,max_features=1.0,random_state=102,n_jobs=1),
    "GB":lambda:GradientBoostingClassifier(n_estimators=80,max_depth=2,min_samples_leaf=12,learning_rate=.05,random_state=102),
}

def load(name):
    p=D/f"{name}.jsonl"
    with p.open() as stream:
        return [json.loads(s) for s in stream]

def feature_graph(q):
    return q["parse_status"]=="EDGES_RESTORED" and q["native"] is True

def target(q,which):
    if which=="E3_representative":
        return bool(q["archived_unique_cif"] and q["backend_e3_representative"])
    return q[which]

def matrix(data,feature):
    return np.asarray([[r[f] for f in INPUTS[feature]] for r in data],dtype=float)

def fit(parts,feature,algorithm,field):
    values=[np.asarray([target(r,field) for r in p],dtype=int) for p in parts]
    if any(len(np.unique(v))!=2 for v in values):
        return None,None
    model=MAKERS[algorithm]()
    model.fit(matrix(parts[0],feature),values[0])
    v=model.predict_proba(matrix(parts[1],feature))[:,1]
    threshold=max(np.linspace(.05,.95,91),key=lambda t:(f1_score(values[1],v>=t),-abs(t-.5)))
    y=values[2]
    p=model.predict_proba(matrix(parts[2],feature))[:,1]
    out=dict(auroc=float(roc_auc_score(y,p)),auprc=float(average_precision_score(y,p)),
        f1=float(f1_score(y,p>=threshold)),brier=float(brier_score_loss(y,p)),threshold=float(threshold),
        failure_auprc=float(average_precision_score(1-y,1-p)),test_positives=int(y.sum()),test_total=len(y),train_total=len(values[0]),
        validation_total=len(values[1]),train_composition_groups=len({r["composition_group"] for r in parts[0]}),
        test_composition_groups=len({r["composition_group"] for r in parts[2]}))
    return out,p

def bootstrap(tape,a,b):
    y=np.asarray([int(r["archived_unique_cif"]) for r in tape])
    _,gi=np.unique([r["composition_group"] for r in tape],return_inverse=True)
    count=int(gi.max())+1
    rng=np.random.default_rng(102)
    samples=[]
    for w in rng.multinomial(count,[1/count]*count,size=1000):
        mask=w[gi]
        if mask[y==0].sum() and mask[y==1].sum():
            samples.append([roc_auc_score(y,b,sample_weight=mask)-roc_auc_score(y,a,sample_weight=mask),
                    average_precision_score(y,b,sample_weight=mask)-average_precision_score(y,a,sample_weight=mask)])
    if not samples:return dict(reps=0)
    x=np.asarray(samples)
    return dict(reps=len(x),delta_auc_ci=np.quantile(x[:,0],[.025,.975]).tolist(),delta_ap_ci=np.quantile(x[:,1],[.025,.975]).tolist())

def records():
    summary=[]
    instances=[]
    for tag in ("P96_P92","P96_P93","P101"):
        data=load(tag)
        graph=[q for q in data if feature_graph(q)]
        seen=[{r["composition_group"] for r in graph if r["split"]==name} for name in ("train","validation","test")]
        assert not any(seen[i]&seen[j] for i,j in ((0,1),(0,2),(1,2)))
        known={ (q["seed"],q["case"],int(q["sample_id"].split(":")[-1]) if tag!="P101" else int(q["request"].split(":")[-1])):q for q in graph}
        e3_links=0
        for q in graph:
            assert tuple(q[f] for f in DERIVED)==(q["n"]-q["k"],q["k"],3*(q["k"]-1),q["m"],1,3*(q["n"]+2))
            for index in q["structure_association"]:
                if (q["seed"],q["case"],index) in known:
                    p=known[q["seed"],q["case"],index]
                    assert p["split"]==q["split"],(q["sample_id"],p["sample_id"])
                    e3_links+=1
        instances.append(dict(cohort=tag,n=len(data),valid_graph=len(graph),structures_linked_within_split=e3_links,
                       by_status=Counter(q["status"] for q in data),parse=Counter(q["parse_status"] for q in data),
                       train_overlap=Counter(q["training_exposure_D20000"] for q in data),
                       structure_split_group_counts=list(map(len,seen)),ci_conditioned_on_fitted_model=True))
        for st,select in (("archived_unique_cif",lambda r: True),("archived_geometry_pass",lambda r:r["cif_written"]),
                         ("E3_representative",lambda r: True)):
            for scope in ("native","connected"):
                if st!="archived_unique_cif" and scope=="connected":continue
                subset=[r for r in graph if (scope!="connected" or r["k"]==1) and select(r)]
                parts=[[r for r in subset if r["split"]==g] for g in ("train","validation","test")]
                for method in MAKERS:
                    if st!="archived_unique_cif" and method!="LR":continue
                    computed={}
                    keys=list(INPUTS) if method=="LR" and scope=="native" and st=="archived_unique_cif" else ("simple","simple_plus_voltage")
                    for feat in keys:
                        item,pred=fit(parts,feat,method,st)
                        meta=dict(cohort=tag,target=st,scope=scope,algorithm=method,features=feat,eligible=len(subset))
                        computed[feat]=(item,pred)
                        if item is None:
                            summary.append(meta|dict(status="NOT_ESTIMABLE_CLASS_SUPPORT",train_total=len(parts[0]),
                                validation_total=len(parts[1]),test_total=len(parts[2]),
                                test_positives=sum(target(r,st) for r in parts[2])))
                            continue
                        summary.append(meta|dict(status="ESTIMATED",**item))
                    simple,p=computed["simple"]
                    for line in summary[-len(keys):]:
                        z,proposal=computed[line["features"]]
                        if simple and z:
                            line.update(delta_auc=z["auroc"]-simple["auroc"],delta_ap=z["auprc"]-simple["auprc"])
                            if method=="LR" and line["features"]=="simple_plus_voltage" and st=="archived_unique_cif":
                                line.update(bootstrap(parts[2],p,proposal))
        print(tag,"features and models complete",flush=True)
    csvout(R/"P102_baseline_comparison.csv",summary)
    write(D/"P102_cohort_audit.json",instances)


def frequencies():
    a=[]
    for tag in ("P96_P92","P96_P93","P101"):
        for q in load(tag):
            a.append(dict(cohort=tag,arm=q["arm"],scope="all_requests",known=q["identifiability_geometry"],
               outcome=q["status"],eos_prefix_legal=q["eos_prefix_legal"],native=q["native"],
               k=q.get("k"),split=q["split"],sample_id=q["sample_id"]))
    out=[]
    for tag in sorted({q["cohort"] for q in a}):
        for arm in ("ALL",*sorted({q["arm"] for q in a if q["cohort"]==tag})):
            cell=[q for q in a if q["cohort"]==tag and (arm=="ALL" or arm==q["arm"])]
            for scope,subset in (
                ("all_requests",cell),("native",[q for q in cell if q["native"] is True]),
                ("native_connected",[q for q in cell if q["native"] is True and q["k"]==1]),
                ("native_relative_underidentified",[q for q in cell if q["native"] is True and q["k"] and q["k"]>1]),
                ("geometry_unknown",[q for q in cell if q["known"]=="UNKNOWN"])):
                count=Counter(q["outcome"] for q in subset)
                out.append(dict(cohort=tag,arm=arm,scope=scope,denominator=len(subset),unique_cif=count["UNIQUE_CIF"],
                    unique_cif_probability=count["UNIQUE_CIF"]/len(subset) if subset else None,statuses=count,
                    semantics="existing P96 backend endpoint, not ground truth identifiability"))
            out.append(dict(cohort=tag,arm=arm,scope="FULLY_IDENTIFIABLE under actual input observations",
                            denominator=0,semantics="no gold positive; conditional probability and AUROC not estimable"))
    csvout(R/"P102_predictive_validity.csv",out)

if __name__=="__main__":
    frequencies()
    records()
