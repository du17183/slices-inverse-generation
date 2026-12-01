"""Paired structure-group bootstrap that re-runs greedy equivalence deduplication."""
import argparse
from collections import Counter
import math

from data45 import *
from io27 import tab


def q(v):
    x=np.asarray(v,dtype=float)
    x=x[np.isfinite(x)]
    return np.quantile(x,[.025,.975]).tolist() if len(x) else None


def safe_ratio(x,y):
    x=np.asarray(x,dtype=float)
    y=np.asarray(y,dtype=float)
    return np.divide(x,y,out=np.full(np.broadcast(x,y).shape,np.nan),where=y>0)


def sample_counts(groups,tag):
    gen=np.random.default_rng(seed("stats",PLAN["stats_seed"],tag))
    return gen.multinomial(groups,np.full(groups,1/groups),size=PLAN["bootstrap_n"])


class Equivalences:
    def __init__(self,info,records,groups):
        self.all=0
        self.exclude=set(info["reference_absent_or_new"])
        self.group_bits=[0]*len(groups)
        self.same={}
        for n in info["eligible"]:
            bit=1<<n
            self.all|=bit
            group=groups.index(records[n]["crystal_group"])
            self.group_bits[group]|=bit
            self.same[bit]=bit
        for a,b in info["pairs"]:
            self.same[1<<a]|=1<<b
            self.same[1<<b]|=1<<a

    def unique(self,remaining):
        count=novel=0
        while remaining:
            bit=remaining&-remaining
            count+=1
            novel+=bit.bit_length()-1 in self.exclude
            remaining&=~self.same[bit]
        return count,novel

    def bootstrap(self,counts):
        res=[]
        for w in counts:
            available=0
            for i in np.flatnonzero(w):
                available|=self.group_bits[i]
            res.append(self.unique(available))
        return np.asarray(res)


def geom_stat(dist):
    if len(dist)<2:
        return None
    i,j=np.triu_indices(len(dist),1)
    relevant=dist[i,j]
    return float(np.nanmean(relevant)) if np.isfinite(relevant).any() else None


def geom_draws(dist,tag):
    n=len(dist)
    if n<2:
        return np.full(PLAN["bootstrap_n"],np.nan)
    weights=sample_counts(n,tag).astype(float)
    mask=np.isfinite(dist)&~np.eye(n,dtype=bool)
    act=np.where(mask,dist,0)
    return safe_ratio(((weights@act)*weights).sum(1),((EMAIL_REDACTED(float))*weights).sum(1))


def cohort(a,dec,groups,bs):
    p=HERE/"runs"/a/dec
    rr=data(p/"outcomes.json")
    eqs=data(p/"matching.json")
    generation=data(p/"decode_timing.json")
    cpu=data(p/"cpu_timing.json")
    n=len(rr)
    assert n==PLAN["gen_count"] and list(range(n))==[r["candidate_id"] for r in rr]
    g=Equivalences(eqs,rr,groups)
    unique,novel=g.unique(g.all)
    assert unique==sum(r["unique"] for r in rr) and novel==sum(r["novel_unique"] for r in rr)
    rededup=g.bootstrap(bs)
    matrix=dict(np.load(p/"distances.npz",allow_pickle=False))
    geom=geom_stat(matrix["p30"])
    angular=geom_stat(matrix["angular"])
    nearest=matrix["p30"].copy()
    if len(nearest):
        np.fill_diagonal(nearest,np.inf)
    recent=[r["first_eos"] for r in rr if r["first_eos"] is not None]
    counts=Counter(r["status"] for r in rr)
    a_scores={}
    def r(metric,num,den):
        acc=np.zeros((2,len(groups)))
        for x in rr:
            i=groups.index(x["crystal_group"])
            if den(x):
                acc[0,i]+=num(x)
                acc[1,i]+=1
        a_scores[metric]=(float(safe_ratio(acc[0].sum(),acc[1].sum())),safe_ratio(bs@acc[0],bs@acc[1]))
        return int(acc[1].sum())
    hit=lambda x:x["eligible"] and x.get("eform_proxy") is not None and abs(x["eform_proxy"]-PLAN["target"])<=PLAN["proxy_half_window"]
    valid=lambda _:True
    long=lambda x:(x["first_eos"] if x["first_eos"] is not None else WINDOW)>=PLAN["long_tokens"]
    eos_fail=lambda x:not x["eos_prefix_legal"] or x["first_eos"] is None
    r("reasonable",lambda x:x["eligible"],valid)
    r("EOS_errors",eos_fail,valid)
    nd=r("long_closure",lambda x:not eos_fail(x),long)
    r("proxy_hit_all",hit,valid)
    r("proxy_hit_reasonable",hit,lambda x:x["eligible"])
    proxy_n=r("proxy_mae",lambda x:abs(x["eform_proxy"]-PLAN["target"]),
              lambda x:x["eligible"] and x.get("eform_proxy") is not None)
    a_scores["unique"]=(unique/n,rededup[:,0]/n)
    a_scores["novel"]=(novel/n,rededup[:,1]/n)
    a_scores["geometry"]=(geom,geom_draws(matrix["p30"],a+dec+"geo"))
    a_scores["angle"]=(angular,geom_draws(matrix["angular"],a+dec+"angle"))
    e2e=generation["seconds"]+cpu["seconds"]+eqs["matching_wall_s"]
    def value(name):
        v=a_scores[name][0]
        return v if v is not None and np.isfinite(v) else None
    overview=dict(arm=a,decode=dec,requests=n,reasonable=sum(r["eligible"] for r in rr),unique=unique,novel=novel,
       syntax=sum(r["syntax_valid"] for r in rr),parsed=sum(r["parse_ok"] for r in rr),
       graph=sum(r["native_graph_ok"] for r in rr),reconstructed=sum(r["full_reconstruction"] for r in rr),
       test_matches=sum(r["test_match"] for r in rr),geometry=geom,angular=angular,
       nearest=float(nearest.min(axis=1).mean()) if len(nearest) else None,
       eos_errors=sum(map(eos_fail,rr)),first_eos_n=len(recent),length_mean=float(np.mean(recent)) if recent else None,
       long_n=nd,long_rate=value("long_closure"),proxy_mae=value("proxy_mae"),proxy_n=proxy_n,
       proxy_hit=value("proxy_hit_all"),proxy_hit_reasonable=value("proxy_hit_reasonable"),
       e2e_seconds=e2e,decode_s=generation["seconds"],cpu_s=cpu["seconds"],match_s=eqs["matching_wall_s"],
       unique_min=60*unique/e2e,counts=dict(counts),dedup_edges=len(eqs["pairs"]),
       prefix32=data(p/"prefix_32.json"),prefix128=data(p/"prefix_128.json"))
    return overview,a_scores


def interval(a,b,dedup=False):
    v,av=a
    w,bv=b
    if v is None or w is None or not (np.isfinite(v) and np.isfinite(w)):
        return dict(delta=None,ci=None,relative=None,raw_boot_ci=None)
    delta=v-w
    draws=av-bv
    raw=q(draws)
    if dedup:
        dev=draws-np.mean(draws)
        r=q(dev)
        ci=[delta-r[1],delta-r[0]]
    else:
        ci=raw
    return dict(delta=delta,ci=ci,relative=delta/w if w else None,raw_boot_ci=raw)


def val_for(a):
    t=data(D/"benchmark_and_budget.json")
    if a=="M3F":
        folder=HERE/"runs"/"M3"/f"step_{t['m3_equal_flop_step']}"
    else:
        n=0 if a=="M0" else t["max_updates"]
        folder=HERE/"runs"/a/f"step_{n}"
    return data(folder/"validation.json"),sorted(data(folder/"validation_rows.json"),key=lambda r:r["group"])


def compare_val(a,b):
    u=val_for(a)[1]
    v=val_for(b)[1]
    assert [x["group"] for x in u]==[x["group"] for x in v]
    target={}
    for key in ("nll","long_nll","EOS","sequence",*ROLES):
        take=[i for i,r in enumerate(u) if r["long"] or key!="long_nll"]
        sel_u=[u[i] for i in take]
        sel_v=[v[i] for i in take]
        bs=sample_counts(len(take),"validation_"+key)
        def select(rows):
            if key in ROLES:
                x=np.array([r["roles"][key]["sum"] for r in rows])
                n=np.array([r["roles"][key]["n"] for r in rows])
            else:
                x=np.array([r["eos_nll"] if key=="EOS" else r["nll_sum"] for r in rows])
                n=np.array([r["n"] if key in ("nll","long_nll") else 1 for r in rows])
            return float(x.sum()/n.sum()),safe_ratio(bs@x,bs@n)
        target[key]=interval(select(sel_u),select(sel_v))
    return target


def main(phase):
    first=tuple(PLAN["eval_arms"])
    arms=first if phase=="base" else (*first,"M4")
    g=sorted({r["crystal_group"] for r in data(D/"roster.json")})
    b=sample_counts(len(g),"request-groups")
    assert len(g)==30
    info={}
    arr={}
    for a in arms:
        for d in ("C0","C2"):
            info[a,d],arr[a,d]=cohort(a,d,g,b)
    pairs=[("M3",i) for i in ("M0","M1","M2","M3K2")]+[("M3F","M1"),("M3K2","M1")]
    if phase=="ea":
        pairs.extend(("M4",a) for a in ("M3","M1","M2"))
    e={}
    val={a:val_for(a)[0] for a in arms}
    vc={}
    for a,c in pairs:
        k=f"{a}-{c}"
        vc[k]=compare_val(a,c)
        for dec in ("C0","C2"):
            e[k+":"+dec]={x:interval(va,arr[c,dec][x],x in ("unique","novel")) for x,va in arr[a,dec].items()}
    def guard(a,c):
        x=info[a,"C2"];y=info[c,"C2"]
        return dict(geometry=x["geometry"] is not None and y["geometry"] is not None and x["geometry"]>=PLAN["geometry_ratio"]*y["geometry"],
           proxy=x["proxy_mae"] is not None and y["proxy_mae"] is not None and x["proxy_mae"]-y["proxy_mae"]<=PLAN["proxy_mae_tolerance"],
           novelty=x["novel"]>=y["novel"])
    guardrails={a:guard("M3",a) for a in ("M1","M2")}
    st=PLAN["min_gain_pp"]/100
    lo=PLAN["unique_noninferiority_pp"]/100
    c2=[e[f"M3-{a}:C2"]["unique"] for a in ("M1","M2")]
    c0=[e[f"M3-{a}:C0"]["unique"] for a in ("M1","M2")]
    fine=all(all(x.values()) for x in guardrails.values())
    v=vc["M3-M1"]["nll"]
    limit=PLAN["validation_noninferiority"]
    fcmp=e["M3F-M1:C2"]["unique"]
    passes=all(x["delta"]>=st and x["ci"][0]>0 for x in c2) and fcmp["delta"]>=st and all(x["ci"][0]>=lo for x in c0) and fine and v["delta"]<=limit
    tentative=all(x["delta"]>=st for x in c2) and fine and v["delta"]<=limit and all(x["delta"]>=lo for x in c0) and fcmp["delta"]>=0
    harm=any(x["ci"][1]<st for x in c2) or any(x["ci"][1]<lo for x in c0) or v["ci"][0]>limit or (
        any(e[f"M3-{a}:C2"]["proxy_mae"]["ci"] and e[f"M3-{a}:C2"]["proxy_mae"]["ci"][0]>PLAN["proxy_mae_tolerance"] for a in ("M1","M2")))
    decision="GO" if passes else "CONDITIONAL GO" if tentative else "STOP" if harm else "INCONCLUSIVE"
    vx=vc["M3-M1"]["long_nll"]
    ea_val=vx["delta"]<=-PLAN["ea_long_decrease"] and vx["ci"][1]<0 and v["delta"]<=limit
    ea_gen=all(x["delta"]>=st for x in c2) and fine
    extra=None
    if phase=="ea":
        x=e["M4-M3:C2"]["unique"]; l=vc["M4-M3"]["nll"]
        additional=guard("M4","M3")
        extra=dict(quality=x,guard=additional,decision="GO" if x["delta"]>=st and x["ci"][0]>0 and
         all(additional.values()) and l["delta"]<=limit else "STOP" if x["ci"][1]<st or l["ci"][0]>limit else "INCONCLUSIVE")
    result=dict(metrics=list(info.values()),effects=e,validation=val,validation_differences=vc,geometry_guards=guardrails,
        decision=decision,ea_allowed=ea_val or ea_gen,ea_validation_signal=ea_val,ea_generation_signal=ea_gen,ea_result=extra)
    dump(D/f"{phase}_results.json",result)
    report_rows=[{k:v for k,v in row.items() if not isinstance(v,dict)} for row in info.values()]
    if not (HERE/"reports/P45_experiment_summary.csv").exists():
        tab(HERE/"reports/P45_experiment_summary.csv",report_rows)
    print(phase,decision,"EA gate",ea_val,ea_gen,extra,flush=True)

if __name__=="__main__":
    arg=argparse.ArgumentParser()
    arg.add_argument("phase",choices=("base","ea"))
    main(arg.parse_args().phase)
