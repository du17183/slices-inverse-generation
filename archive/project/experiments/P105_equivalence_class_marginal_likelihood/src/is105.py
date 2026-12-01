"""Exact binomial diagnostics on archived two-view scores and scoped Monte Carlo."""
from collections import defaultdict
from itertools import product
import math
import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom
from common105 import *

KS=(1,2,4,8,16,32,64,128)
MC=4096
SEED=1052027

def quantile(a,b=.95):
    return float(np.quantile(a,b))

def order_score(seq):
    from equivalent_view_validator import parse
    graph=parse(seq)
    assert graph and graph.edges
    endpoints=[frozenset(e[:2]) for e in graph.edges]
    n=len(endpoints)
    return sum(bool(a & b) for a,b in zip(endpoints,endpoints[1:]))/max(1,n-1)

def exact2(ll,q,k):
    """Expected log error, importance variance and ESS abstracted from two observed atoms."""
    lnorm=ll-logsumexp(ll)
    lw=lnorm-np.log(q)
    x=np.arange(k+1)
    prob=binom.pmf(x,k,q[0])
    assert math.isclose(prob.sum(),1.,abs_tol=1e-12)
    with np.errstate(divide="ignore"):
        c=np.stack((np.log(x),np.log(k-x)))
    lsum=logsumexp(c+lw[:,None],axis=0)
    lvar=logsumexp(c+2*lw[:,None],axis=0)
    ess=np.exp(2*lsum-lvar)
    var=max(0.,float(np.sum(q*np.exp(2*lw))-1))/k
    bias=float(np.dot(prob,lsum-math.log(k)))
    if abs(bias)<1e-12:
        bias=0.
    dominant=int(np.argmax(ll))
    return dict(ess_mean=float(prob@ess),ess_fraction=float(prob@ess/k),relative_variance=var,
                relative_RMSE=math.sqrt(var),log_bias_nats=bias,dominant_miss_probability=float((1-q[dominant])**k),
                max_normalized_weight=float(np.exp(lw.max())),min_normalized_weight_log=float(lw.min()))

def archive():
    hist=rows(asset(104,"manifests/P104_equivalence_admission.csv"))
    specimens={r["structure_id"]:r for r in hist if r["split"]=="test" and r["admission_status"]=="ELIGIBLE_HELDOUT_ONLY"}
    q={}
    for g,r in specimens.items():
        logits=4*np.array([order_score(r["original_slices"]),order_score(r["alternative_slices"])])
        q[g]=.15+.70*np.exp(logits-logsumexp(logits))
        assert math.isclose(q[g].sum(),1.,abs_tol=1e-12)
    read=defaultdict(dict)
    for r in rows(R/"P105_view_probability_manifest.csv"):
        read[int(r["seed"]),r["arm"],r["structure_id"]][r["view"]]=float(r["log_probability"])
    out=[]
    for (s,a,g),d in sorted(read.items()):
        ll=np.array([d["A0"],d["A1"]])
        proposals={"Uniform":np.array([.5,.5]),"Edge-order conditional":np.array([.5,.5]),
                   "Structure-aware":q[g]}
        for name,r in proposals.items():
            for k in KS:
                o=exact2(ll,r,k)
                out.append(dict(dataset="P104_FINITE_TWO_VIEW",seed=s,arm=a,structure_id=g,proposal=name,K=k,
                   q_A0=float(r[0]),q_A1=float(r[1]),known_support_coverage=1.,target_domain="two archived views",**o))
    emit(R/"P105_ess_analysis.csv",out)
    summaries=[]
    for (method,k) in product(("Uniform","Edge-order conditional","Structure-aware"),KS):
        these=[r for r in out if r["proposal"]==method and r["K"]==k]
        keys=("ess_mean","ess_fraction","relative_variance","relative_RMSE","log_bias_nats",
              "dominant_miss_probability","max_normalized_weight")
        summaries.append(dict(dataset="P104_FINITE_TWO_VIEW",proposal=method,K=k,draws_per_fixture="exact binomial; no sampling",
            target_n=len(these),proposal_support=2,support_mass_coverage=1.,mass_unbiased=True,
            **{h:float(np.mean([x[h] for x in these])) for h in keys},
            log_bias_median=float(np.median([x["log_bias_nats"] for x in these])),
            max_weight_p99=quantile([x["max_normalized_weight"] for x in these],.99)))
    return summaries

def draw_mc(rng,pi,q,k,total):
    ix=np.flatnonzero(q>0)
    qpos=q[ix]
    lw=np.log(pi[ix])-np.log(qpos)
    choice=rng.choice(len(ix),p=qpos,size=(MC,k))
    weights=lw[choice]
    logs=logsumexp(weights,axis=1)-math.log(k)
    ess=np.exp(2*logsumexp(weights,axis=1)-logsumexp(2*weights,axis=1))
    w=np.exp(logs)
    coverage=float(pi[ix].sum())
    true_var=float(max(0.,np.sum(pi[ix]**2/qpos)-coverage**2)/k)
    rmse=math.sqrt(true_var+(coverage-1)**2)
    return dict(ess_mean=float(ess.mean()),ess_fraction=float((ess/k).mean()),relative_variance=true_var,
                MC_relative_variance=float(w.var(ddof=1)),relative_RMSE=rmse, MC_relative_RMSE=float(np.sqrt(np.mean((w-1)**2))),
                exact_relative_expectation=coverage,MC_relative_mean=float(w.mean()),
                absolute_Z_bias=(coverage-1)*total, log_bias_nats=float(logs.mean()),log_bias_MC_SE=float(logs.std(ddof=1)/math.sqrt(MC)),
                log_error_p05=quantile(logs,.05),log_error_p95=quantile(logs),
                ess_p05=quantile(ess,.05),ess_p95=quantile(ess),dominant_miss_probability=float(np.mean(np.all(ix[choice]!=pi.argmax(),axis=1))),
                max_normalized_weight=float(np.exp(lw).max()),sample_weight_p99=quantile(np.exp(weights),.99),weight_max_draw_scaled=float(np.exp(weights.max())),
                max_weight_draw_Z_scaled=float(total*np.exp(weights.max())),proposal_support=len(ix),support_mass_coverage=coverage,
                mass_unbiased=len(ix)==len(pi),toy_Z=total)

def stratified_mc(rng,pi,labels,k,total):
    a=np.where(labels)[0]
    b=np.where(~labels)[0]
    if k<2:return None
    streams=[]
    var=0.
    for i,ns in ((a,k//2),(b,k-k//2)):
        w=pi[i]*len(i)
        streams.append(np.mean(rng.choice(w,size=(MC,ns)),axis=1))
        var+=w.var()/ns
    est=streams[0]+streams[1]
    ln=np.log(est)
    return dict(ess_mean=None,ess_fraction=None,relative_variance=var,MC_relative_variance=float(est.var(ddof=1)),
        relative_RMSE=math.sqrt(var),MC_relative_RMSE=float(np.sqrt(((est-1)**2).mean())),
        exact_relative_expectation=1.,MC_relative_mean=float(est.mean()),absolute_Z_bias=0.,
        log_bias_nats=float(ln.mean()),log_bias_MC_SE=float(ln.std(ddof=1)/math.sqrt(MC)),
        log_error_p05=quantile(ln,.05),log_error_p95=quantile(ln),proposal_support=len(pi),
        support_mass_coverage=1.,mass_unbiased=True,toy_Z=total)

def toys(out):
    rng=np.random.default_rng(SEED)
    fixtures=rows(D/"P105_exact_orbit_certificates.csv")
    real=[x for x in fixtures if x["scope"]=="REAL_FIXED_EDGE_MULTISET"]
    toy=[x for x in fixtures if x["scope"]=="TOY_SINGLE_NODE_RANK3_E2_FIXED_HEADER" and x["frozen_C2"]=="PASS"]
    # Synthetic scores on exact string-support sets. All other model outcomes
    # have remaining background probability, emitted as an explicit category.
    m,n=len(real),len(toy)
    exact_parts={}
    for name,items,total in (("SYNTHETIC_FLAT_REAL_ORBIT",real,.02),("SYNTHETIC_PEAKED_REAL_ORBIT",real,1e-30),
                             ("SYNTHETIC_FULL_SCOPED_GL3_MISSING_MODE",toy,1e-18)):
        z=len(items)
        if name.endswith("MISSING_MODE"):
            axes=set(["+oo","o+o","oo+"])
            edge=np.array([set(r["body"].split()[-9:][2::3])==axes for r in items])
            assert edge.sum()==6
            target=int(np.flatnonzero(~edge)[-1])
            pi=np.full(z,.01/(z-1))
            pi[target]=.99
            desc=np.asarray([sum(c in ("+", "-") for c in "".join(r["body"].split()[-9:][2::3]))/9 for r in items])
        elif name.endswith("PEAKED_REAL_ORBIT"):
            edge=np.arange(z)<max(1,z//4)
            target=z-1
            pi=np.full(z,.03/(z-1))
            pi[target]=.97
            desc=np.array([order_score(r["body"]) for r in items])
        else:
            edge=np.arange(z)<max(1,z//4)
            pi=np.linspace(1.,2.,z)
            pi/=pi.sum()
            desc=np.array([order_score(r["body"]) for r in items])
        uniform=np.full(z,1/z)
        original_edge=edge.astype(float)/edge.sum()
        struct_logits=4*desc
        priority=np.exp(struct_logits-logsumexp(struct_logits))
        proposals={"Uniform":uniform,"Edge order only":original_edge,"Structure-aware full support":.2*uniform+.8*priority,
                   "Defensive edge mixture":.1*uniform+.9*original_edge,
                   "Oracle posterior (infeasible without mass)":pi.copy()}
        assert math.isclose(pi.sum(),1.,abs_tol=1e-12) and total>0 and total<=1
        for method,w in proposals.items():
            assert np.all(w>=0) and math.isclose(w.sum(),1.,abs_tol=1e-12)
            for k in KS:
                out.append(dict(dataset=name,proposal=method,K=k,draws_per_fixture=MC,target_n=z,
                                **draw_mc(rng,pi,w,k,total)))
        for k in KS[1:]:
            out.append(dict(dataset=name,proposal="Stratified IS known disjoint support",K=k,draws_per_fixture=MC,target_n=z,
                       **stratified_mc(rng,pi,edge,k,total)))
        exact_parts[name]=dict(K_candidates=z,group_Z_exact=total,background_probability=1-total,
              background_probability_display="1−Z",bin_size=int(edge.sum()),known_domain=True,neural_forward=0)
    return exact_parts

def test_math():
    r=exact2(np.array([-2.,-9.]),np.array([.5,.5]),1)
    assert r["relative_variance"]>.9 and r["log_bias_nats"]<0 and r["ess_mean"]==1
    scores=np.array([-3.,-1234.])
    equally=exact2(scores,np.array([.5,.5]),1)
    assert equally["ess_mean"]==1 and equally["log_bias_nats"]<-500
    td=np.array([-2.,-2.])
    z=exact2(td,np.array([.5,.5]),4)
    assert abs(z["ess_mean"]-4)<1e-12 and z["log_bias_nats"]==0.
    # Verify plain and chunked logsumexp and eight-dimensional analytic gradients.
    l=np.array([-1.,-2.,-6.,-7.,-11.,-19.,-31.,-55.])
    w=np.exp(l-logsumexp(l))
    assert abs(float(np.logaddexp(logsumexp(l[:4]),logsumexp(l[4:])))-float(logsumexp(l)))<1e-12
    eps=1e-5
    for i,e in enumerate(np.eye(8)):
        num=-(logsumexp(l+eps*e)-logsumexp(l-eps*e))/(2*eps)
        assert abs(num+w[i])<1e-9

if __name__=="__main__":
    test_math()
    results=archive()
    known=toys(results)
    emit(R/"P105_importance_sampling_results.csv",results)
    save(D/"P105_estimator_run.json",dict(mc_seed=SEED,repetitions=MC,K=list(KS),test_fixtures=known,
              summary_rows=len(results),sig_checks="PASS"))
    print("P105 IS diagnostics",len(results),known,flush=True)
