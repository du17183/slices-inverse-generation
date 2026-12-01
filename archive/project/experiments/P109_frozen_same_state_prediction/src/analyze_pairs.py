"""Evaluate the prespecified prediction contrasts; emit a single confirmatory decision."""
import sys
from collections import Counter
import numpy as np
from scipy.special import logsumexp
from scipy.stats import rankdata
from p109io import *

METRICS=("JS","symmetric_KL","top1_agreement","top5_overlap","spearman")
BINS=((0,63),(64,127),(128,255),(256,414))
DELTA_JS=.010

def measures(z,w):
    logp,logq=z-logsumexp(z),w-logsumexp(w)
    p,q=np.exp(logp),np.exp(logq)
    m=np.logaddexp(logp,logq)-np.log(2)
    js=max(0.,float(.5*(np.dot(p,logp-m)+np.dot(q,logq-m))))
    skl=max(0.,float(.5*np.dot(p-q,logp-logq)))
    i,j=np.argsort(-z,kind="stable"),np.argsort(-w,kind="stable")
    k=min(5,len(z))
    x,y=rankdata(z),rankdata(w)
    rho=None if not x.std() or not y.std() else float(np.clip(np.corrcoef(x,y)[0,1],-1,1))
    return (js,skl,float(i[0]==j[0]),len(set(i[:k])&set(j[:k]))/k,rho)

def bootstrap(values,strata):
    vals=np.array([np.nan if x is None else x for x in values],dtype=float)
    vd=np.isfinite(vals)
    strata=np.array(strata)
    if not vd.any():return dict(mean=None,ci95=None,n=0)
    rng=np.random.default_rng(1092026)
    r=np.zeros(10000)
    n=int(vd.sum())
    for s in sorted(set(strata[vd])):
        vs=vals[(strata==s)&vd]
        if len(vs):r+=vs[rng.integers(len(vs),size=(10000,len(vs)))].sum(1)/n
    return dict(mean=float(vals[vd].mean()),ci95=np.quantile(r,[.025,.975]).tolist(),n=n)

def run(scope):
    protocol=check_protocol()
    plan=read(M/f"{scope}_pairs.json")
    assert len(plan)==len({r["structure_sha256"] for r in plan})
    rr=read(D/f"{scope}_run.json")
    path=D/f"{scope}_logits.npz"
    assert rr["protocol_sha256"]==protocol and rr["dtype"]=="float32" and rr["logits_sha256"]==sha(path)
    assert rr["manifest_sha256"]==sha(M/f"{scope}_pairs.json")
    with np.load(path,allow_pickle=False) as p:
        assert p["group_id"].tolist()==[r["group_id"] for r in plan]
        assert p["arm"].tolist()==["A1","A2","B","N"]
        zz=p["logits"].astype(np.float64)
    assert zz.shape==(len(plan),4,183) and np.isfinite(zz).all()
    stats=[]
    for r,x in zip(plan,zz,strict=True):
        support=r["legal"]
        assert len(support)>=2 and support==sorted(set(support))
        result={k:r[k] for k in ("group_id","structure_id","material_id","split","position","phase","nodes","edges",
                                  "teacher_event_match","N_same_system")}
        result["system"]=r["condition"][1]
        result["condition"]=r["condition"][0]
        result["legal_size"]=len(support)
        result["max_AA_logit_delta"]=float(np.abs(x[0]-x[1]).max())
        for cond,data in (("raw",x),("legal",x[:,support])):
            for cmp,j in (("AA",1),("AB",2),("AN",3)):
                if cmp=="AN" and cond=="legal":continue
                for k,v in zip(METRICS,measures(data[0],data[j]),strict=True):
                    result[f"{cond}_{cmp}_{k}"]=v
        for arm,j in (("A1",0),("A2",1),("B",2)):
            result[f"{arm}_legal_mass"]=float(np.exp(logsumexp(x[j,support])-logsumexp(x[j])))
        result["delta"]=result["legal_AB_JS"]-result["legal_AA_JS"]
        result["negative_delta"]=result["raw_AN_JS"]-result["raw_AA_JS"]
        stats.append(result)
    emit(D/f"{scope}_per_pair.csv",stats)
    fields=[k for k in stats[0] if any(k.startswith(x+"_") for x in ("raw","legal","A1","A2","B")) and k!="legal_size"]
    strata=lambda p:[r["split"] for r in p]
    describe=lambda p,k:bootstrap([r[k] for r in p],strata(p))
    base={k:describe(stats,k) for k in [*fields,"delta","negative_delta"]}
    aa_delta=max(r["max_AA_logit_delta"] for r in stats)
    aa_p95=float(np.quantile([r["raw_AA_JS"] for r in stats],.95))
    noise=aa_delta<=1e-5 and aa_p95<=1e-8
    negative=base["negative_delta"]["ci95"][0]>DELTA_JS
    lo,hi=base["delta"]["ci95"]
    follow=noise and negative and lo>0 and hi>=DELTA_JS
    within=[]; curve=[]
    for lo_pos,hi_pos in BINS:
        selected=[r for r in stats if lo_pos<=r["position"]<=hi_pos]
        for k in ("delta","legal_AB_JS","legal_AA_JS","raw_AN_JS","raw_AB_JS"):
            v=describe(selected,k)
            curve.append(dict(scope=scope,start=lo_pos,stop=hi_pos,metric=k,**v))
    emit(D/f"{scope}_position_curve.csv",curve)
    for value in sorted({r["split"] for r in stats}):
        selected=[r for r in stats if r["split"]==value]
        within.append(dict(scope=scope,split=value,**describe(selected,"delta")))
    sub=[r for r in stats if r["N_same_system"]]
    save(D/f"{scope}_summary.json",dict(protocol_sha256=protocol,logits_sha256=sha(path),pairs=len(stats),
         independent_structure_sha=len({r["structure_id"] for r in stats}),split_counts=dict(Counter(r["split"] for r in stats)),
         metric=base,per_split=within,negative_same_system=describe(sub,"negative_delta"),
         negative_same_system_count=len(sub),position_curve=curve,no_noise_violation=noise,negative_control_pass=negative,
         aa_max_logit_delta=aa_delta,aa_raw_JS_p95=aa_p95,practical_JS_nats=DELTA_JS,proceed_to_test=bool(scope=="pilot" and follow),
         empirical_signal_in_scope=bool(noise and negative and lo>0),above_practical_threshold=bool(noise and negative and lo>DELTA_JS),
         evaluation_scope="structure clustered, same weights, terminal property outcomes unavailable for these four teacher-forced arms",
         source_sha256=sha(__file__), resamples=10000,rng_seed=1092026))
    print(scope,"delta",base["delta"],"AA max/P95",aa_delta,aa_p95,"negative",base["negative_delta"],"test_gate",follow,flush=True)

if __name__=="__main__":
    run(sys.argv[1])
