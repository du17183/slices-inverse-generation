"""Pool-level diversity and outcome-conditioned progress associations."""
from collections import defaultdict
import csv

import numpy as np
from scipy.stats import spearmanr,t as tdist
from scipy.linalg import qr
from scipy.optimize import minimize_scalar
from pymatgen.core import Composition

from core38 import DATA,csv_out,dump,read,seed_for,stream


def interval(v):
    return [float(x) for x in np.quantile(v,[.025,.975])]


def fdr(p):
    p=np.asarray(p,dtype=float)
    order=np.argsort(p)
    corrected=np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1].clip(0,1)
    return corrected[np.argsort(order)]


def random_intercept(y,d,groups):
    """One random intercept per sampling block. Profile REML over the variance ratio."""
    cases=[np.flatnonzero(groups==g) for g in sorted(set(groups))]
    df=len(y)-d.shape[1]
    if df<=0:
        raise ValueError("No residual degrees of freedom")
    packed=np.column_stack((d,y))
    initial=packed.T@packed
    sums=np.asarray([packed[ids].sum(axis=0) for ids in cases])
    counts=np.asarray([len(i) for i in cases])

    def at(log_ratio,solve=False):
        ratio=np.expm1(log_ratio)
        lam=ratio/(1+ratio*counts)
        information=initial-sums.T@(lam[:,None]*sums)
        gram=information[:-1,:-1]
        beta=np.linalg.solve(gram,information[:-1,-1])
        rss=information[-1,-1]-information[:-1,-1]@beta
        noise=rss/df
        _,ld=np.linalg.slogdet(gram)
        objective=float(np.log1p(ratio*counts).sum()+ld+df*np.log(noise))
        if not solve:
            return objective
        variance=noise*np.linalg.inv(gram)[0,0]
        half=float(tdist.ppf(.975,df)*np.sqrt(variance))
        return dict(beta=float(beta[0]),lo=float(beta[0]-half),hi=float(beta[0]+half),
                    random_intercept_variance=float(ratio*noise),residual_variance=float(noise),
                    boundary=bool(log_ratio==0))

    search=minimize_scalar(at,bounds=(0,np.log1p(10000)),method="bounded")
    chosen=search.x if search.fun<at(0) else 0
    return dict(at(chosen,True),converged=bool(search.success))


def residual_fit(d,x,y):
    d=np.asarray(d)
    rem=np.column_stack((x,y))
    residuals=EMAIL_REDACTED(d,rem,rcond=None)[0]
    xx,yy=residuals.T
    if np.std(xx)<1e-10 or np.std(yy)<1e-10:
        return None
    beta=float(xx@yy/(xx@xx))
    r=float(xx@yy/np.sqrt((xx@xx)*(yy@yy)))
    return beta,r


def design(rs,entries,cps=True):
    fixed=[np.ones(len(rs))]
    names=["constant"]
    categorical=["target_system"]
    if cps:
        categorical=["checkpoint_id",*categorical]
    for k in categorical:
        col=[e[k] for e in entries]
        for v in sorted(set(col))[1:]:
            fixed.append(np.array([q==v for q in col],dtype=float))
            names.append(k+":"+v)
    for f in ("formation_energy_per_atom","band_gap"):
        fixed.append(np.array([e["condition"].get(f,0) for e in entries],dtype=float))
        names.append(f)
    fixed.extend(np.array([r["continuous"] for r in rs],dtype=float).T)
    names.extend(["length","nodes","completed_edges","mean_Z","elements_n","composition_PC1","composition_PC2","composition_PC3","composition_PC4"])
    d=np.asarray(fixed).T
    q=len(names)
    for j in range(1,q):
        sd=d[:,j].std()
        if sd>1e-12:
            d[:,j]=(d[:,j]-d[:,j].mean())/sd
    _,matrix,index=qr(d,pivoting=True,mode="economic")
    rank=int((abs(matrix.diagonal())>1e-8).sum())
    keep=index[:rank]
    return d[:,keep], [names[i] for i in keep], [names[i] for i in range(q) if i not in keep]


def coefficient(rs,mapping,arm,quarter):
    x=np.array([r["x"] for r in rs])
    y=np.array([r["y"] for r in rs])
    entries=[mapping[r["sample_id"]] for r in rs]
    d,terms,drop=design(rs,entries)
    blocks=np.array([r["block"] for r in entries])
    ref=residual_fit(d,x,y)
    if ref is None:
        return dict(arm=arm,quarter=quarter,n=len(rs),estimable=False)
    beta,cor=ref
    idx=defaultdict(list)
    for b in sorted(set(blocks)):
        idx[b.rsplit("_",1)[0]].append(np.flatnonzero(blocks==b))
    rng=np.random.default_rng(seed_for("stage",arm,quarter))
    draws=[]
    cor_draws=[]
    for _ in range(2000):
        chosen=np.concatenate([g[i] for g in idx.values() for i in rng.integers(len(g),size=len(g))])
        res=residual_fit(d[chosen],x[chosen],y[chosen])
        if res is not None:
            draws.append(res[0])
            cor_draws.append(res[1])
    if not draws:
        raise RuntimeError("Degenerate bootstrap")
    p=min(1.,2*min((1+sum(v<=0 for v in draws))/(len(draws)+1),(1+sum(v>=0 for v in draws))/(len(draws)+1)))
    mixed=None
    try:
        mixed=random_intercept(y,np.column_stack((x,d)),groups=blocks)
        if not all(np.isfinite(mixed[k]) for k in ("beta","lo","hi","random_intercept_variance")):
            mixed=dict(converged=False,error="Nonfinite random-intercept estimate")
    except (ValueError,np.linalg.LinAlgError,ZeroDivisionError) as ex:
        mixed=dict(converged=False,error=str(ex))
    strata={}
    for field in ("task","train_seed","checkpoint_id"):
        for val in sorted({r[field] for r in entries}):
            take=[i for i,r in enumerate(entries) if r[field]==val]
            if len(take)>3 and np.std(x[take])>0 and np.std(y[take])>0:
                strata[str(val)]=dict(n=len(take),rho=float(spearmanr(x[take],y[take]).statistic))
    return dict(arm=arm,quarter=quarter,n=len(rs),estimable=True,slope=beta,partial_r=cor,ci=interval(draws),
                r_ci=interval(cor_draws),p=p,mixed=mixed,raw_rho=float(spearmanr(x,y).statistic),terms=terms,
                aliased_terms=drop,strata=strata,clusters=len(set(blocks)))


def pool_bootstrap(mapping):
    totals={}
    blocks=sorted({r["block"] for r in mapping.values()})
    cps=defaultdict(list)
    for i,b in enumerate(blocks):
        cps[b.rsplit("_",1)[0]].append(i)
    rng=np.random.default_rng(seed_for("diversity"))
    weights=np.zeros((5000,len(blocks)),dtype=int)
    for a in cps.values():
        weights[:,a]=rng.multinomial(len(a),np.full(len(a),1/len(a)),size=len(weights))
    for arm in ("C0","C2"):
        with np.load(DATA/f"unique_geometry_{arm}.npz",allow_pickle=False) as f:
            ids=f["sample_id"].tolist()
            groups=[blocks.index(mapping[s]["block"]) for s in ids]
            w=weights[:,groups]
            result={}
            for outcome in ("distance","angle"):
                d=f[outcome].copy()
                mask=np.isfinite(d).astype(float)
                np.fill_diagonal(mask,0)
                d=np.nan_to_num(d)
                np.fill_diagonal(d,0)
                sums=np.einsum("bi,ij,bj->b",w,d,w,optimize=True)
                counts=np.einsum("bi,ij,bj->b",w,mask,w,optimize=True)
                v=sums/counts
                result[outcome]=v
            totals[arm]=result
    return {name:dict(C0=interval(totals["C0"][name]),C2=interval(totals["C2"][name]),
        C2_minus_C0=interval(totals["C2"][name]-totals["C0"][name])) for name in ("distance","angle")}


def main():
    mapping={r["sample_id"]:r for r in stream(DATA/"request_manifest.jsonl.gz")}
    cov=read(DATA/"stage_covariates.json")
    with (DATA/"historical_structure_geometry.csv").open() as f:
        geom=[r for r in csv.DictReader(f) if r["unique"]=="True"]
    from pymatgen.core import Element
    symbols=[str(Element.from_Z(i)) for i in range(1,119)]
    comp=np.array([[Composition(r["composition"]).get_atomic_fraction(s) for s in symbols] for r in geom])
    u,s,_=np.linalg.svd(comp-comp.mean(axis=0),full_matrices=False)
    crs={r["sample_id"]:vec.tolist() for r,vec in zip(geom,(u*s)[:,:4],strict=True)}
    results=[]
    rows=[]
    for arm in ("C0","C2"):
        for q in range(4):
            m=[]
            for r in geom:
                if r["arm"]!=arm or not r["mean_same_pool"]:
                    continue
                sid=r["sample_id"]
                timeline=cov[sid]
                data=[x for x in timeline if x[0]==q and x[1] is not None]
                if not data:
                    continue
                _,xx,ill,e,n,margin=zip(*data,strict=True)
                v=comp[next(i for i,v in enumerate(geom) if v["sample_id"]==sid)]
                base=[len(timeline),int(r["nodes"]),np.mean(e),float(EMAIL_REDACTED(1,119)),int((v!=0).sum()),*crs[sid]]
                rs=dict(sample_id=sid,x=float(np.mean(xx)),y=float(r["mean_same_pool"]),n_positions=len(data),
                        mean_nearest=float(r["nearest_same_pool"]),continuous=base,arm=arm,quarter=q,
                        illegal=float(np.mean(ill)),node_count=float(np.mean(n)),mean_margin=float(np.mean(margin)))
                m.append(rs)
            z=coefficient(m,mapping,arm,q)
            if z.get("estimable"):
                nr=coefficient([dict(x,y=x["mean_nearest"]) for x in m],mapping,arm,q)
                z["nearest_sensitivity_r"]=nr.get("partial_r")
                z["nearest_sensitivity_ci"]=nr.get("r_ci")
            results.append(z)
            rows.extend(m)
    for a in ("C0","C2"):
        active=[x for x in results if x["arm"]==a and x["estimable"]]
        for x,q in zip(active,fdr([x["p"] for x in active]),strict=True):
            x["q"]=float(q)
    dump(DATA/"stage_analysis.json",dict(progress=results,distance_ci=pool_bootstrap(mapping)))
    csv_out(DATA/"stage_structure_covariates.csv",rows)
    print("Stage correlation and pool resampling complete",flush=True)


if __name__=="__main__":
    main()
