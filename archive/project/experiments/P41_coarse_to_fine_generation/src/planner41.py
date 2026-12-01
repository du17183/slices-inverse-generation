"""Train and evaluate small conditional structural planners on frozen groups."""
from collections import defaultdict
from time import monotonic
import warnings

import joblib
from scipy.stats import spearmanr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

from common41 import *
from features28 import ATOMS

SEED=41032
INPUTS={"P0":(), "P1":("e",), "P2":("comp",), "P3":("s",), "P4":("comp","s"),
        "P5":("comp","s","e"), "P6":("comp","s","length"), "P7":("comp","s","length","e"), "P8":("s","e")}


def matrices(rows):
    comp=[json.loads(r["element_counts"]) for r in rows]
    z=np.array([[int(r["n_bin"]),int(r["d_bin"])] for r in rows])
    return dict(comp=np.array([[p.get(a,0)/sum(p.values()) for a in ATOMS] for p in comp]),
                s=np.eye(len(SYMS))[[SYMS.index(r["system"]) for r in rows]],
                length=np.array([float(r["length"]) for r in rows])[:,None],
                e=np.array([float(r["eform"]) for r in rows])[:,None],
                actual=np.array([[float(r["n"]),float(r["density"])] for r in rows]), z=z)


def classifier(family):
    if family=="logistic":
        return LogisticRegression(C=1., max_iter=1500, random_state=SEED)
    return MLPClassifier(hidden_layer_sizes=(24,),alpha=.01,max_iter=350,solver="adam",random_state=SEED)


def class_fit(model, x, z):
    a=model.fit(x,z)
    if not np.array_equal(a.classes_,np.arange(4)): raise ValueError("Missing frozen class")
    return a


def predict_tuple(b, x):
    m1,m2,sc=b
    x=sc.transform(x)
    first=m1.predict_proba(x)
    out=np.stack([m2.predict_proba(np.column_stack((x,np.tile(np.eye(4)[i],(len(x),1))))) for i in range(4)],axis=1)
    joint=first[:,:,None]*out
    assert np.allclose(joint.sum((1,2)),1.,rtol=0,atol=1e-12)
    return joint.reshape(-1,16)


def loss(prob,y):
    return -np.log(np.maximum(1e-15,prob[np.arange(len(y)),y]))


def f1_row(index,q,y,n):
    counts=np.bincount((n*y[index]+q[index]).ravel()+
                       np.repeat(n*n*np.arange(len(index)),index.shape[1]),minlength=len(index)*n*n)
    xy=counts.reshape(len(index),n,n)
    ii=np.diagonal(xy,axis1=-2,axis2=-1)
    den=xy.sum(-1)+xy.sum(-2)
    return np.divide(2*ii,den,out=np.zeros_like(den,dtype=float),where=den>0).mean(1)


def summary(v, take):
    v=np.asarray(v)
    return dict(value=float(v.mean()),ci=np.quantile(v[take].mean(1),[.025,.975]).tolist())


def classification(p,y,take):
    nclass=p.shape[1]
    n=len(y)
    yhat=p.argmax(1)
    maximum=p.max(1)
    acc=yhat==y
    top=np.argsort(-p,axis=1,kind="stable")
    ordered=np.take_along_axis(p,top,axis=1)
    sizes=(ordered.cumsum(1)<.9).sum(1)+1
    in_set=np.any((top==y[:,None])&(np.arange(nclass)[None,:]<sizes[:,None]),axis=1)
    ece=[]
    cm=confusion_matrix(y,yhat,labels=np.arange(nclass))
    macro=f1_row(np.arange(n)[None,:],yhat,y,nclass)[0]
    for i in range(10):
        mask=(maximum>=i/10)&((maximum<(i+1)/10) | ((i==9)&(maximum==1)))
        ece.append(dict(n=int(mask.sum()),confidence=float(maximum[mask].mean()) if mask.any() else None,
                        observed=float(acc[mask].mean()) if mask.any() else None))
    codes=np.minimum((maximum*10).astype(int),9)
    diff=maximum-acc
    one=np.eye(10)[codes]*diff[:,None]
    freq=np.abs(one.mean(0)).sum()
    # Work blockwise for predictable memory with 10,000 draws.
    eboot=np.concatenate([np.abs(one[ix].mean(1)).sum(1) for ix in np.array_split(take,10)])
    return dict(n=n,accuracy=summary(acc,take),macro_f1=dict(value=float(macro),ci=np.quantile(f1_row(take,yhat,y,nclass),[.025,.975]).tolist()),
              nll=summary(loss(p,y),take),brier=summary(((p-np.eye(nclass)[y])**2).sum(1),take),
              coverage90=summary(in_set,take),set_size90=summary(sizes,take),
              ece=dict(value=float(freq),ci=np.quantile(eboot,[.025,.975]).tolist()),
              reliability=ece,confusion=cm.tolist())


def fit_regression(family, a, b, actual, val_actual, subset, take):
    def factory():
        if family=="logistic": return Ridge(alpha=1.)
        return MLPRegressor(hidden_layer_sizes=(24,),alpha=.01,max_iter=350,solver="adam",random_state=SEED)
    def fit(train, testidx=None):
        u=StandardScaler().fit(a[train])
        v=StandardScaler().fit(actual[train])
        fitted=factory().fit(u.transform(a[train]),v.transform(actual[train]))
        def predict(x): return v.inverse_transform(fitted.predict(u.transform(x)))
        return predict(b),None if testidx is None else predict(a[testidx]),(u,v,fitted)
    allidx=np.arange(len(a))
    cal=subset[:len(a)//5]
    tune=subset[len(a)//5:]
    valfit,calfit,_=fit(tune,cal)
    residual=np.abs(actual[cal]-calfit)
    rank=int(np.ceil((len(cal)+1)*.90))-1
    width=np.sort(residual,axis=0)[rank]
    pred,_,checkpoint=fit(allidx)
    stats={}
    for j,k in enumerate(("N","D")):
        stats[k]=dict(mae=summary(np.abs(pred[:,j]-val_actual[:,j]),take),
                      conformal90=summary(np.abs(valfit[:,j]-val_actual[:,j])<=width[j],take),
                      conformal_width=float(2*width[j]))
    return stats,pred,checkpoint


def bootstrap_sets(val, tr):
    rng=np.random.default_rng(SEED)
    ix=rng.integers(len(val),size=(10000,len(val)))
    by={}
    e=np.array([float(r["eform"]) for r in val])
    cut=np.quantile([float(r["eform"]) for r in tr],[.25,.5,.75])
    boxes=np.searchsorted(cut,e)
    sy=np.array([r["system"] for r in val])
    for label,mask in {**{f"energy_Q{i+1}":boxes==i for i in range(4)},
                       **{f"system_{s}":sy==s for s in SYMS}}.items():
        sub=np.flatnonzero(mask)
        if len(sub): by[label]=dict(index=sub,draws=rng.integers(len(sub),size=(10000,len(sub))))
    return ix,by,cut


def save_plan_rows(val, p, centers, train):
    rng=np.random.default_rng(SEED)
    indices=sorted(rng.permutation(len(val))[:128].tolist())
    rows=[]
    for j,index in enumerate(indices):
        row=val[index]
        act=int(rng.choice(16,p=p[index]))
        on,od=int(row["n_bin"]),int(row["d_bin"])
        n,d=divmod(act,4)
        rows.append(dict(request=f"P41:{j:03}",group=row["group"],seed=int(rng.integers(2**60)),
                        system=row["system"],eform=row["eform"],reference_length=row["length"],
                        oracle_n_bin=on,oracle_d_bin=od,oracle_n=row["n"],oracle_density=row["density"],
                        oracle_binned_n=centers[0][on],oracle_binned_density=centers[1][od],
                        predicted_n_bin=n,predicted_d_bin=d,predicted_n=centers[0][n],predicted_density=centers[1][d],
                        predicted_joint_probability=float(p[index,act])))
    for sy in SYMS:
        ss=sorted([r for r in rows if r["system"]==sy],key=lambda r:float(r["eform"]))
        if len(ss)<2:
            for a in ss:
                a.update(permuted_group=None,permuted_gap=None,permuted_n_bin=None,permuted_d_bin=None,
                         permuted_n=None,permuted_density=None)
            continue
        groups=[ss[i:i+2] for i in range(0,len(ss),2)]
        if len(groups[-1])==1:
            groups[-2].extend(groups[-1])
            groups.pop()
        for cc in groups:
            for a,b in zip(cc,cc[1:]+cc[:1],strict=True):
                assert a["group"]!=b["group"]
                a.update(permuted_group=b["group"],permuted_gap=abs(float(a["eform"])-float(b["eform"])),
                         permuted_n_bin=b["predicted_n_bin"],permuted_d_bin=b["predicted_d_bin"],
                         permuted_n=b["predicted_n"],permuted_density=b["predicted_density"])
    write_csv(DATA/"oracle_predicted_permuted_plan.csv",rows)
    return dict(n=len(rows),permuted=sum(r["permuted_group"] is not None for r in rows),
                changed_plan=sum((r["predicted_n_bin"],r["predicted_d_bin"])!=(r["permuted_n_bin"],r["permuted_d_bin"])
                           for r in rows if r["permuted_group"] is not None),
                max_condition_permutation_gap=max(r["permuted_gap"] for r in rows if r["permuted_gap"] is not None))


def main():
    start=monotonic()
    rows=read_csv(DATA/"structural_plan_labels.csv")
    tr=[r for r in rows if r["split"]=="train"]
    val=[r for r in rows if r["split"]=="validation"]
    assert (len(tr),len(val))==(1847,238)
    a,b=map(matrices,(tr,val))
    x=a["z"]; y=b["z"]; trainj=x[:,0]*4+x[:,1]; valj=y[:,0]*4+y[:,1]
    take,slices,cut=bootstrap_sets(val,tr)
    subset=np.random.default_rng(SEED).permutation(len(tr))
    out={}
    joint={}
    all_preds=[]
    centers=[[float(np.median(a["actual"][x[:,d]==i,d])) for i in range(4)] for d in range(2)]
    path=HERE/"models"
    attempt=[]
    for name,cols in INPUTS.items():
        families=("frequency",) if not cols else ("logistic","MLP")
        for kind in families:
            key=f"{name}:{kind}"
            fp=path/f"{name}_{kind}.joblib"
            with warnings.catch_warnings(record=True) as warn:
                warnings.simplefilter("always",ConvergenceWarning)
                if not cols:
                    count=np.bincount(trainj,minlength=16)+1
                    pred=np.tile(count/count.sum(),(len(val),1))
                    mu=a["actual"].mean(0)
                    point=np.tile(mu,(len(val),1))
                    h=a["actual"][subset[len(tr)//5:]].mean(0)
                    ca=np.sort(np.abs(a["actual"][subset[:len(tr)//5]]-h),axis=0)
                    width=ca[int(np.ceil((len(ca)+1)*.90))-1]
                    regr={k:dict(mae=summary(np.abs(point[:,d]-b["actual"][:,d]),take),
                         conformal90=summary(np.abs(b["actual"][:,d]-h[d])<=width[d],take),
                         conformal_width=float(2*width[d])) for d,k in enumerate(("N","D"))}
                    joblib.dump(dict(kind=kind,cols=cols,frequency=count/(count.sum()),mean=mu),fp)
                else:
                    xx,yy=[np.column_stack([z[q] for q in cols]) for z in (a,b)]
                    sc=StandardScaler().fit(xx)
                    sx=sc.transform(xx)
                    sc1=class_fit(classifier(kind),sx,x[:,0])
                    sc2=class_fit(classifier(kind),np.column_stack((sx,np.eye(4)[x[:,0]])),x[:,1])
                    model=(sc1,sc2,sc)
                    pred=predict_tuple(model,yy)
                    regr,point,reg=fit_regression(kind,xx,yy,a["actual"],b["actual"],subset,take)
                    joblib.dump(dict(kind=kind,cols=cols,joint=model,regression=reg),fp)
            for z in warn:
                attempt.append(dict(model=key,warning=str(z.message)))
            cube=pred.reshape(-1,4,4)
            pp=(cube.sum(2),cube.sum(1))
            stat={k:classification(p,v,take) for k,p,v in zip(("N","D","joint"),(*pp,pred),(*y.T,valj),strict=True)}
            out[key]=dict(**stat,regression=regr,checkpoint=str(fp.relative_to(HERE)),sha256=sha(fp))
            joint[key]=pred
            for j,r in enumerate(val):
                all_preds.append(dict(model=key,group=r["group"],n_true=y[j,0],d_true=y[j,1],
                      argmax_n=int(pp[0][j].argmax()),argmax_d=int(pp[1][j].argmax()),
                      argmax_joint=int(pred[j].argmax()),point_n=float(point[j,0]),point_d=float(point[j,1]),
                      nll_joint=float(loss(pred,valj)[j]),joint_probability=json.dumps(pred[j].tolist())))
            print("fitted",key,round(stat["joint"]["nll"]["value"],5),flush=True)
    full={}; groupwise={}
    contrast=[("deployment_vs_sym","P8:logistic","P3:logistic"),
              ("increment_comp_sym","P5:logistic","P4:logistic"),
              ("increment_comp_sym_length","P7:logistic","P6:logistic"),
              ("predictability_vs_global","P8:logistic","P0:frequency")]
    for name,left,right in contrast:
        comparison={}
        variants={}
        for src in (left,right):
            raw=joint[src].reshape(-1,4,4)
            variants[src]=[raw.sum(2),raw.sum(1),joint[src]]
        for k,i,z in zip(("N","D","joint"),range(3),(*y.T,valj),strict=True):
            dl,dr=[loss(variants[s][i],z) for s in (left,right)]
            comparison[k]=summary(dl-dr,take)
        full[name]=comparison
        diff=loss(joint[left],valj)-loss(joint[right],valj)
        groupwise[name]={k:dict(n=len(v["index"]),**summary(diff[v["index"]],v["draws"]))
                         for k,v in slices.items()}
    dep=full["deployment_vs_sym"]["joint"]
    concl=dict(deployment=dep["value"]<=-.02 and dep["ci"][1]<0 and out["P8:logistic"]["joint"]["brier"]["value"]<=out["P3:logistic"]["joint"]["brier"]["value"])
    for name in ("increment_comp_sym","increment_comp_sym_length"):
        c=full[name]
        concl[name]=c["joint"]["value"]<=-.02 and c["joint"]["ci"][1]<0 and (
            (c["N"]["ci"][1]<0 and c["D"]["value"]<=.02) or (c["D"]["ci"][1]<0 and c["N"]["value"]<=.02))
    plans=save_plan_rows(val,joint["P8:logistic"],centers,tr)
    corr=float(spearmanr([float(r["n"]) for r in rows],[float(r["length"]) for r in rows]).statistic)
    write_csv(DATA/"planner_validation_predictions.csv",all_preds)
    config=dict(seed=SEED,columns=INPUTS,element_order=ATOMS,systems=SYMS,
                node_cutoffs=[6,11,16],density_cutoffs=[3,4,5],train_centers=centers,condition_energy_quartiles=cut.tolist(),
                train_n=len(tr),validation_n=len(val),test_use="none",L_formula="H+N+3*E_raw")
    dump(HERE/"config/planner_config.json",config)
    dump(DATA/"planner_results.json",dict(models=out,comparisons=full,groupwise=groupwise,gate=concl,
              train_joint_counts=np.bincount(trainj,minlength=16).tolist(),val_joint_counts=np.bincount(valj,minlength=16).tolist(),
              plans=plans,termination_warnings=attempt,seconds=monotonic()-start,n_length_spearman=corr))
    print(concl,full,flush=True)


if __name__=="__main__":
    main()
