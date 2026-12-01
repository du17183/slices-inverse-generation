"""CPU replays with logged actions and a one-way reveal of paid historical outcomes."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import math

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from read_history import group_split

BUDGETS=(0.10, 0.25, 0.50, 0.75, 1.00)
POLICIES=("B0","B1","B2","B3","B4","B5","B6")
BOOT=2000


@dataclass(frozen=True)
class Candidate:
    ident: int
    group: str
    prob: float
    estimated: float
    rich_prob: float
    rich_estimated: float


@dataclass(frozen=True)
class Outcome:
    service: float
    reasonable: bool
    duplicate_keys: frozenset


def schedule(queues, hidden, cap, policy):
    """Ordering can read Candidate and feedback from completed jobs, never hidden."""
    observed, gained, spent = Counter(), Counter(), Counter()
    common = set()
    use = 0.0
    completed = []
    scheduled = []
    aborted = []
    order = sorted(queues, key=lambda g:queues[g][0].ident)
    pending = {g:deque(queues[g]) for g in order}
    rank = {g:i for i,g in enumerate(order)}
    turn = 0
    unique_arrivals = 0

    def priority(g):
        c = pending[g][0]
        if policy == "B0":
            return (-c.ident,)
        if policy == "B1":
            return (-((rank[g]-turn) % len(order)),)
        if policy == "B2":
            return (-spent[g], -c.ident)
        if policy == "B3":
            return (c.prob/c.estimated, -c.ident)
        if policy == "B4":
            return (c.rich_prob/c.rich_estimated, -c.ident)
        mean = (2*c.prob + gained[g])/(2+observed[g])
        explore = math.sqrt(math.log(2+len(completed))/(2+observed[g]))*.20 if policy=="B6" else 0
        return (observed[g] == 0, min(1.0, mean+explore)/c.estimated, -c.ident)

    while use+1e-9 < cap and pending:
        g=max(pending, key=priority)
        c=pending[g].popleft()
        turn=(rank[g]+1)%len(order)
        if not pending[g]:
            del pending[g]
        remaining=cap-use
        if policy=="B2":
            remaining=min(remaining,cap/len(order)-spent[g])
        if remaining<=1e-9:
            pending.pop(g,None)
            continue
        # Reveal cost after choosing the next job. Outcome is inaccessible to priority.
        scheduled.append(c.ident)
        o=hidden[c.ident]
        paid=min(remaining,o.service)
        use += paid
        spent[g] += paid
        if o.service>remaining+1e-9:
            aborted.append(c.ident)
            if policy=="B2":
                pending.pop(g,None)
                continue
            break
        new=o.reasonable and not (o.duplicate_keys & common)
        if new:
            unique_arrivals+=1
            if any(key[0]=="self" for key in o.duplicate_keys):
                common.add(("self",c.ident))
            else:
                common.update(o.duplicate_keys)
        observed[g]+=1
        gained[g]+=int(new)
        completed.append(c.ident)
    assert use <= cap+1e-7 and len(set(scheduled))==len(scheduled)
    return dict(selected=completed, simulated_launch_order=scheduled, partial=aborted, spent=use,
                budget=cap, feedback_new=unique_arrivals, evaluated_groups=len(observed),
                deferred_candidates=sum(len(v) for v in queues.values())-len(completed),
                groups_unfinished=sum(observed[g]<len(q) for g,q in queues.items()))


def regress(train, target, x, cost=False):
    y=np.asarray(target)
    if cost:
        z=make_pipeline(StandardScaler(),Ridge(alpha=10.0))
        z.fit(train,np.log(y))
        return np.clip(np.exp(z.predict(x)),y.min(),y.max()),z
    if len(np.unique(y))==1:
        p=(float(y.sum())+.5)/(len(y)+1)
        return np.full(len(x),p),dict(constant=p)
    z=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=400,random_state=58025))
    z.fit(train,y)
    return z.predict_proba(x)[:,1],z


def dump_linear(obj):
    if isinstance(obj,dict):
        return obj
    scaler, model=obj.steps[0][1],obj.steps[1][1]
    return dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                coefficient=np.ravel(model.coef_).tolist(),intercept=float(np.ravel(model.intercept_)[0]),
                kind=type(model).__name__)


def scores(probs, ys):
    if len(np.unique(ys))<2:
        return dict(n=len(ys),success=int(sum(ys)),auc=None,ap=None,brier=float(brier_score_loss(ys,probs)))
    return dict(n=len(ys),success=int(sum(ys)),auc=float(roc_auc_score(ys,probs)),
                ap=float(average_precision_score(ys,probs)),brier=float(brier_score_loss(ys,probs)))


def median_error(estimates, observed):
    return float(np.median(np.abs(estimates-observed)))


def group_fit(cells):
    names={r["crystal_group"] for c in cells.values() for r in c["rows"]}
    split=group_split(names)
    preds, metrics, models={},{},{}
    # Assign each reference condition group to the same partition across seeds and modes.
    for dec in ("C0","C2"):
        keys=sorted(k for k in cells if k[1]==dec)
        cohorts=[cells[k] for k in keys]
        rows=sum([c["rows"] for c in cohorts],[])
        t=np.array([split[r["crystal_group"]] for r in rows])
        y=np.array([r["reasonable"] for r in rows])
        cost=np.array([max(float(r["worker_cpu_s"]),.001) for r in rows])
        feats=[np.concatenate([c[k] for c in cohorts]) for k in ("x","rich")]
        result=[]
        metrics[dec]={}
        models[dec]={}
        for label,x in zip(("simple","rich"),feats,strict=True):
            p,model=regress(x[t=="train"],y[t=="train"],x)
            q,timing=regress(x[t=="train"],cost[t=="train"],x,cost=True)
            result.extend([p,q])
            models[dec][label]=dict(success=dump_linear(model),log_cost=dump_linear(timing))
            metrics[dec][label]={s:dict(**scores(p[t==s],y[t==s]), med_abs_cost_s=median_error(q[t==s],cost[t==s]))
                                 for s in ("train","validation","test")}
        for i,k in enumerate(keys):
            preds[k]=np.stack([x[500*i:500*(i+1)] for x in result],axis=1)
    return split,preds,metrics,models


def metrics_for(ids, universe):
    ids=sorted(ids)
    reps=universe["dedup"](ids)
    dist=universe["distance"]
    repaired=[i for i in reps if universe["geo"][i]]
    if len(repaired)>=2:
        mat=dist[np.ix_(repaired,repaired)]
        geo=float(mat[np.triu_indices(len(repaired),1)].mean())
    else:
        geo=None
    errs=universe["errs"][reps]
    finite=errs[np.isfinite(errs)]
    reasonable=int(universe["reasonable"][ids].sum())
    return dict(completed=len(ids),reasonable=reasonable,unique=len(reps),
                novel=int(universe["novel"][reps].sum()),geometry=geo,
                geometry_n=len(repaired),proxy_n=len(finite),
                proxy_mae=float(finite.mean()) if len(finite) else None,
                duplicates=int(universe["eligible"][ids].sum())-len(reps),
                reconstruction_failed=int((~universe["reconstructed"][ids]).sum()),
                reconstructed=int(universe["reconstructed"][ids].sum()),
                requested_group_coverage=len({universe["groups"][i] for i in ids}),representatives=reps)


def make_universe(rows, eligible, novel, distances, geo, which, same, errs, groups):
    def dedup(ids):
        if which=="graph":
            keep=[]
            used=set()
            for i in ids:
                if eligible[i] and not (same[i]&used):
                    keep.append(i);used.add(i)
            return keep
        seen=set()
        keep=[]
        for i in ids:
            if eligible[i] and same[i] not in seen:
                keep.append(i);seen.add(same[i])
        return keep
    return dict(dedup=dedup,geo=geo,distance=distances,eligible=eligible,novel=novel,errs=errs,groups=groups,
                reasonable=np.array([r["reasonable"] for r in rows],bool),
                reconstructed=np.array([r["full_reconstruction"] for r in rows],bool))


def p46_universe(c):
    rows=c["rows"]
    n=len(rows)
    matching=c["matching"]
    g=[r["crystal_group"] for r in rows]
    names=set(matching["eligible"])
    e=np.array([i in names for i in range(n)],bool)
    neigh=[set() for _ in rows]
    for i,j in matching["pairs"]:
        neigh[i].add(j);neigh[j].add(i)
    pre=c["geometry"]["request_candidates"]
    d=np.full((n,n),np.nan)
    d[np.ix_(pre,pre)]=c["distances"]
    geo=np.zeros(n,bool);geo[pre]=True
    errors=np.array([abs(float(r["eform_proxy"])-r["condition"]["formation_energy_per_atom"])
                     if r.get("eform_proxy") is not None else np.nan for r in rows])
    u=make_universe(rows,e,np.array([not r["training_match"] for r in rows],bool),d,geo,"graph",neigh,errors,g)
    assert u["dedup"](list(range(n))) == matching["representatives"]
    return u,{i:Outcome(max(float(r["worker_cpu_s"]),.001),bool(e[i]),
                         frozenset([("self",i),*(("self",j) for j in neigh[i])])) for i,r in enumerate(rows)}


def p39_universe(rows, profile):
    n=len(rows)
    fetch={k:i for i,k in enumerate(profile["sample_id"].tolist())}
    p=[(i,fetch[r["sample_id"]]) for i,r in enumerate(rows) if r["sample_id"] in fetch]
    where, indices=zip(*p,strict=True)
    rdf,el,v=[profile[x][list(indices)] for x in ("rdf","element","volume")]
    d=np.full((n,n),np.nan)
    d[np.ix_(where,where)]=1-np.clip(.75*(rdf@rdf.T)+.15*(el@el.T)+.10*np.exp(-np.abs(np.log(v[:,None])-np.log(v[None,:]))),0,1)
    geo=np.zeros(n,bool);geo[list(where)]=True
    e=np.array([r["reasonable"] for r in rows],bool)
    errors=np.array([abs(float(r["eform_proxy"])-r["condition"]["formation_energy_per_atom"])
                     if r.get("eform_proxy") is not None and "formation_energy_per_atom" in r["condition"] else np.nan for r in rows])
    assert all((r["class_id"] is not None)==r["reasonable"] for r in rows)
    u=make_universe(rows,e,np.array([r["novel"] for r in rows],bool),d,geo,"class",
                    [r["class_id"] for r in rows],errors,[r["unit_id"] for r in rows])
    return u


def cap_relaxed_upper_bound(queues, hidden, universe, cap):
    ids=sorted(c.ident for q in queues.values() for c in q)
    earliest=sorted(hidden[i].service for i in ids if universe["eligible"][i])
    max_count=int(np.sum(np.cumsum(earliest)<=cap+1e-8))
    # A fixed archived representative set need not be maximum under nontransitive matches.
    # The count relaxation remains valid even when StructureMatcher has nontransitive edges.
    return min(max_count, len(earliest))


def compare(queues,hidden,u,dataset,seed,dec,cost_name):
    records=[]
    pool=[r.ident for q in queues.values() for r in q]
    total=sum(hidden[i].service for i in pool)
    for ratio in BUDGETS:
        budget=ratio*total
        for policy in POLICIES:
            res=schedule(queues,hidden,budget,policy)
            counts=metrics_for(res["selected"],u)
            records.append(dict(dataset=dataset,decoder=dec,seed=seed,cost=cost_name,budget_fraction=ratio,policy=policy,
                                total_pool=len(pool),population_groups=len(queues),**res,**counts,
                                interruption_n=len(res["partial"]),
                                budget_use=res["spent"]/budget if budget else None,
                                reasonable_per_resource=counts["reasonable"]/budget if budget else None,
                                unique_per_resource=counts["unique"]/budget if budget else None,
                                unobserved_policy_continuation_bound=None,
                                archived_unprocessed_optimistic_bound=sum(bool(u["eligible"][i]) for i in pool if i not in res["selected"])))
        records.append(dict(dataset=dataset,decoder=dec,seed=seed,cost=cost_name,budget_fraction=ratio,policy="B8",
                            total_pool=len(pool),population_groups=len(queues),budget=budget,
                            upper_bound=cap_relaxed_upper_bound(queues,hidden,u,budget)))
    return records


def p39_fit(prefixes,runs,splits):
    rows=[]
    x=[]
    rich=[]
    for p in prefixes:
        basic=[len(p["ids"]),p["state"]["n"],p["state"]["edge_count"],p["n_legal_non_eos"]]
        entropy=-sum(v*np.log(v) for v in p["c2_support"].values() if v>0)
        expanded=[*basic,p["state"]["components"],p["p_eos"],entropy,p["sampling_non_eos"]]
        for r in runs[p["unit_id"]]:
            rows.append(r);x.append(basic);rich.append(expanded)
    t=np.array([splits[x["unit_id"]] for x in rows])
    y=np.array([r["reasonable"] for r in rows])
    metrics={}
    models={}
    estimates={}
    for kind,cost in (
      ("conditional_suffix_positions",np.array([r["observed_suffix_positions"] for r in rows],float)),
      ("cpu_worker_service_s",np.array([max(float(r["worker_cpu_s"]),.001) for r in rows]))):
        # An immediate logged dead action has no generated token. Charge one decision position
        # for that case so simulated actions always make time progress; audit the count.
        charge=np.maximum(cost,1 if kind=="conditional_suffix_positions" else .001)
        result=[]
        models[kind]={}
        metrics[kind]={}
        for name,features in (("simple",x),("rich",rich)):
            feats=np.array(features)
            p,m=regress(feats[t=="train"],y[t=="train"],feats)
            q,mt=regress(feats[t=="train"],charge[t=="train"],feats,cost=True)
            result.extend([p,q])
            models[kind][name]=dict(success=dump_linear(m),log_cost=dump_linear(mt))
            metrics[kind][name]={s:dict(**scores(p[t==s],y[t==s]),med_abs_cost=median_error(q[t==s],charge[t==s]))
                                 for s in ("train","validation","test")}
        estimates[kind]=(np.stack(result,axis=1),charge,int(np.sum(charge!=cost)))
    return rows, estimates, metrics, models


def distributions(u, pairs, rng):
    names=sorted(set(u["groups"]))
    gp={g:i for i,g in enumerate(names)}
    pair_rows=[]
    for left,right in pairs:
        test_groups=set(left["heldout_groups"])
        gs=sorted(test_groups)
        G=len(gs)
        counts=rng.multinomial(G,np.full(G,1/G),size=BOOT)
        avail=np.zeros((BOOT,len(names)),bool)
        avail[:,[gp[g] for g in gs]]=counts>0
        a,b=[],[]
        for active in avail:
            collect=lambda chosen: [i for i in chosen if active[gp[u["groups"][i]]]]
            am=metrics_for(collect(left["selected"]),u)
            bm=metrics_for(collect(right["selected"]),u)
            a.append(am);b.append(bm)
        for m in ("reasonable","unique","novel","geometry","proxy_mae"):
            d=[x[m]-y[m] for x,y in zip(a,b,strict=True) if x[m] is not None and y[m] is not None]
            rr=[(x[m]-y[m])/y[m] for x,y in zip(a,b,strict=True)
                if x[m] is not None and y[m] is not None and y[m]!=0]
            pair_rows.append(dict(dataset=left["dataset"],decoder=left["decoder"],seed=left["seed"],
               cost=left["cost"],budget_fraction=left["budget_fraction"],comparison=left["policy"]+"-"+right["policy"],
               metric=m,point=(left[m]-right[m]) if left[m] is not None and right[m] is not None else None,
               ci95_conditional=np.quantile(d,[.025,.975]).tolist() if d else None,
               relative_ci95_conditional=np.quantile(rr,[.025,.975]).tolist() if rr else None,
               valid_boot=len(d),group_n=G,applies_to_gate=False))
    return pair_rows


def planned_pairs(replays,groups):
    pool={r["policy"]:dict(r,heldout_groups=sorted(groups)) for r in replays if r["budget_fraction"]==.50}
    return [(pool[a],pool[b]) for a,b in (("B5","B3"),("B6","B3"),("B5","B4"))]


def feedback_tests(rows,u,queue_ids):
    counts=Counter()
    details={}
    for group,ids in queue_ids.items():
        if len(ids)<2:
            continue
        prev=[]
        previous_new=None
        for current in ids:
            r=rows[current]
            visible=metrics_for([*prev,current],u)["unique"]-metrics_for(prev,u)["unique"]
            if previous_new is not None:
                status=previous_new
                counts[status, "observed_next"]+=1
                counts[status, "adds_next"]+=int(visible>0)
            # Rank-canonical prefix results are evaluated sequentially. A changed
            # representative can make a non-transitive matching graph's count shrink.
            previous_new=("new" if visible>0 else "duplicate_or_ineligible" if r["reasonable"] else "not_reasonable")
            prev.append(current)
        details[group]=metrics_for(ids,u)["unique"]
    return {"transition_counts":{f"{i}:{j}":n for (i,j),n in sorted(counts.items())},"unique_by_group":details}
