"""Separate fixed-checkpoint sampling error from three-seed training uncertainty."""
from collections import Counter
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.stats import t

from stats45 import Equivalences, geom_stat, safe_ratio
from study46 import DATA, PLAN, data, derived, dump, runpath


def gen(*key):
    return np.random.default_rng(derived("stat",PLAN["bootstrap_seed"],*key))


def quantile(values):
    values=np.asarray(values,dtype=float)
    finite=values[np.isfinite(values)]
    return np.quantile(finite,[.025,.975]).tolist() if finite.size else None


def geometry_boot(dist, key):
    n=len(dist)
    size=PLAN["bootstrap"]
    if n<2:
        return np.full(size,np.nan)
    g=gen("geometry",*key)
    w=g.multinomial(n,np.full(n,1/n),size=PLAN["geo_bootstrap"]).astype(np.float32)
    adjacency=np.isfinite(dist)&~np.eye(n,dtype=bool)
    v=np.where(adjacency,dist,0).astype(np.float32)
    den=adjacency.astype(np.float32)
    val=safe_ratio(((w@v)*w).sum(1),((w@den)*w).sum(1))
    return val[g.integers(len(val),size=size)]


def outcomes(loc,seed,arm,dec,groups,bootstrap):
    rr=data(loc/"outcomes.json")
    match=data(loc/"matching.json")
    cp=data(loc/"cpu_timing.json")
    gpu=data(loc/"decode_timing.json")
    n=len(rr)
    assert [r["candidate_id"] for r in rr]==list(range(PLAN["gen_count"]))
    g=Equivalences(match,rr,groups)
    nu,nn=g.unique(g.all)
    assert sum(r["unique"] for r in rr)==nu and sum(r["novel_unique"] for r in rr)==nn
    rededup=g.bootstrap(bootstrap)
    profile=np.load(loc/"distances.npz",allow_pickle=False)
    p30,angles=profile["p30"],profile["angular"]
    if p30.size:
        no_diag=p30.copy()
        np.fill_diagonal(no_diag,np.inf)
        nearest_mean=float(no_diag.min(1).mean())
        clusters,cluster_labels=connected_components(csr_matrix(no_diag<=PLAN["geo_cluster_at"]),directed=False)
        dump(loc/"geometry_clusters.json",dict(request_candidates=match["representatives"],
              cutoff=PLAN["geo_cluster_at"],frozen_rule="connected-components",labels=cluster_labels.tolist()))
    else:
        clusters=len(match["representatives"])
        nearest_mean=None

    durations=[gpu["seconds"],cp["seconds"],match["matching_wall_s"]]
    frac=lambda count: count/n
    allrows=lambda row:True
    eligible=lambda row:row["eligible"]
    proxy_ok=lambda row:row["eform_proxy"] is not None and eligible(row) if "eform_proxy" in row else False
    hit=lambda row:proxy_ok(row) and abs(row["eform_proxy"]-PLAN["target"])<=PLAN["proxy_window"]
    no_eos=lambda row:row["first_eos"] is None
    envelope=lambda row:no_eos(row) or not row["eos_prefix_legal"]
    metrics={}
    def row_stat(name, fn, den=allrows):
        v=np.zeros((2,len(groups)))
        g_index={k:i for i,k in enumerate(groups)}
        for r in rr:
            if den(r):
                col=g_index[r["crystal_group"]]
                v[0,col]+=fn(r)
                v[1,col]+=1
        metrics[name]=(float(safe_ratio(v[0].sum(),v[1].sum())),safe_ratio(bootstrap@v[0],bootstrap@v[1]))
        return int(v[1].sum())
    row_stat("reasonable",eligible)
    row_stat("proxy_hit_all",hit)
    row_stat("proxy_hit_eligible",hit,eligible)
    row_stat("proxy_coverage",proxy_ok,eligible)
    proxy_n=row_stat("proxy_mae",lambda r:abs(r["eform_proxy"]-PLAN["target"]),proxy_ok)
    row_stat("eos_error",envelope)
    row_stat("long_closure",lambda r:not envelope(r),
        lambda r:no_eos(r) or r["first_eos"]>=PLAN["long_tokens"])
    for m,k in (("syntax","syntax_valid"),("parsed","parse_ok"),("reconstruction","full_reconstruction")):
        row_stat(m,lambda r:bool(r[k]))
    metrics.update(unique=(frac(nu),rededup[:,0]/n),novel=(frac(nn),rededup[:,1]/n),
        seen_unique=(frac(nu-nn),(rededup[:,0]-rededup[:,1])/n),
        geometry=(geom_stat(p30),geometry_boot(p30,(seed,arm,dec,"p30"))),
        angular=(geom_stat(angles),geometry_boot(angles,(seed,arm,dec,"angle"))))
    safe=lambda x:float(x) if x is not None and np.isfinite(x) else None
    main={k:safe(v[0]) for k,v in metrics.items()}
    summary=dict(seed=seed,arm=arm,decode=dec,requests=n,unique=nu,novel=nn,heldout_matches=sum(r["test_match"] for r in rr),
      seen=nu-nn,reasonable_count=sum(r["eligible"] for r in rr),reasonable_raw=sum(r["reasonable"] for r in rr),
      raw_recon=sum(r["full_reconstruction"] for r in rr),proxy_n=proxy_n,**{f"rate_{k}":v for k,v in main.items()},
      mean_nearest=nearest_mean,geometry_clusters=int(clusters),ns_geo=len(p30),dec_s=durations[0],
      recon_s=durations[1],match_s=durations[2],serial_service_s=sum(durations),
      reasonable_unique_min=60*nu/sum(durations),raw_status=Counter(r["status"] for r in rr))
    return summary,metrics


def effect(a,b,key):
    left,l=a
    right,r=b
    if left is None or right is None or not np.isfinite(left) or not np.isfinite(right):
        return dict(delta=None,ci=None,raw_boot_ci=None,relative=None),np.full(len(l),np.nan)
    delta=left-right
    dif=l-r
    raw=quantile(dif)
    if raw is None:
        return dict(delta=float(delta),ci=None,raw_boot_ci=None,relative=None),dif
    if key in ("unique","novel","seen_unique"):
        draws=delta-(dif-np.nanmean(dif))
    else:
        draws=dif
    return dict(delta=float(delta),ci=quantile(draws),raw_boot_ci=raw,
                relative=float(delta/right) if right else None),draws


def aggregate(seed_values, within, key):
    if any(x is None or not np.isfinite(x) for x in seed_values):
        return dict(delta=None,ci=None,t_ci=None,nested_ci=None)
    d=np.array(seed_values,dtype=float)
    mean=float(d.mean())
    n=len(d)
    err=float(t.ppf(.975,n-1)*d.std(ddof=1)/math.sqrt(n))
    t95=[mean-err,mean+err]
    g=gen("outer",key)
    which=g.integers(n,size=(PLAN["bootstrap"],n))
    read=g.integers(PLAN["bootstrap"],size=which.shape)
    nested=np.stack(within)[which,read].mean(1)
    boot=quantile(nested)
    if boot:
        ci=[min(t95[0],boot[0]),max(t95[1],boot[1])]
    else:
        ci=t95
    return dict(delta=mean,ci=ci,t_ci=t95,nested_ci=boot)


def compare_arms(results, metrics):
    pairs=[("M3",a) for a in ("M1","M2","M0")]+[("M3T","M1")]
    dest={}
    for a,b in pairs:
        for d in ("C0","C2"):
            seed_effects={}
            metrics_in={}
            for s in PLAN["seeds"]:
                l,r=metrics[s,a,d],metrics[s,b,d]
                sd={}
                for k in l:
                    info,vec=effect(l[k],r[k],k)
                    metrics_in.setdefault(k,[]).append(vec)
                    sd[k]=info
                geometry=results[s,b,d]["rate_geometry"]
                sd["geometry_ratio"]=results[s,a,d]["rate_geometry"]/geometry if geometry else None
                sd["serial_service_throughput_ratio"]=results[s,a,d]["reasonable_unique_min"]/results[s,b,d]["reasonable_unique_min"]
                seed_effects[str(s)]=sd
            prefix=f"{a}-{b}:{d}"
            combined={key:aggregate([s[key]["delta"] for s in seed_effects.values()],stack,prefix+key)
                      for key,stack in metrics_in.items()}
            dest[prefix]=dict(seeds=seed_effects,combined=combined)
    return dest


def timing():
    rows=[]
    for round_id in range(1,PLAN["timing_blocks"]+1):
        for a in PLAN["arms"]:
            for d in ("C0","C2"):
                p=runpath(42,a,round_id)/d
                g,c,m=(data(p/f) for f in ("decode_timing.json","cpu_timing.json","eval_done.json"))
                assert m["round_id"]==round_id and m["clock_scope"]=="end_to_end" and m["requests"]==PLAN["timing_requests"]
                rows.append(dict(round_id=round_id,arm=a,decode=d,requests=m["requests"],unique=m["unique"],
                      decode_seconds=g["seconds"],cpu_seconds=c["seconds"],matcher_seconds=m["matching_s"],
                      cpu_queue_seconds=m["cpu_ready_s"],total_seconds=m["wall_s"],
                      decoded_per_min=60*m["requests"]/g["seconds"],reconstructed_per_min=60*c["valid_worker_results"].get("FULL_ENDPOINT",0)/c["seconds"],
                      reasonable_unique_per_min=60*m["unique"]/m["wall_s"]))
    return rows


def main():
    ro=data(DATA/"roster.json")
    arms=[*PLAN["arms"],PLAN["auxiliary_arm"]]
    results,metrics={},{}
    for s in PLAN["seeds"]:
        gs=sorted({r["crystal_group"] for r in ro[str(s)]})
        g=gen("group",s)
        bs=g.multinomial(len(gs),np.full(len(gs),1/len(gs)),size=PLAN["bootstrap"])
        for a in arms:
            for d in ("C0","C2"):
                val=outcomes(runpath(s,a)/d,s,a,d,gs,bs)
                results[s,a,d],metrics[s,a,d]=val
        print("within-seed metrics",s,flush=True)
    comparison=compare_arms(results,metrics)
    dump(DATA/"generation_statistics.json",dict(metrics=list(results.values()),contrasts=comparison,timing=timing()))
    print("generation statistics saved",flush=True)


if __name__=="__main__":
    main()
