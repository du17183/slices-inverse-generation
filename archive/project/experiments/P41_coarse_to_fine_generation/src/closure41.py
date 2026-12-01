"""Evaluate historical risk with distinct endpoint and prefix estimands."""
from collections import Counter, defaultdict
from time import monotonic

from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
import joblib

from common41 import *
from constraints import Grammar
from prefix_graph import PrefixGraph
from planner41 import predict_tuple

SEED=41032
LIMITS=(32,64,128)
G=Grammar(load(VOCAB_PATH)["stoi"])
VOCAB={i:s for s,i in G.stoi.items()}
EOS=G.stoi["<"]


def inventory():
    files = [("historical_validation",P30A/"runs/C2/outcomes.json")]
    files += [("historical_train",p) for p in sorted(P30B.glob("curriculum/runs/*/S*/evaluation/outcomes.json"))]
    rows=[]
    for split,p in files:
        for r in load(p):
            if r["arm"]!="C2" or r["task"]!="eform": continue
            rows.append(dict(source=str(p.relative_to(ROOT)),split=split,r=r))
    assert Counter(a["split"] for a in rows)=={"historical_train":900,"historical_validation":100}
    assert len({x["r"]["sample_id"] for x in rows})==1000
    return rows


def summaries(entry):
    r=entry["r"]
    k=PrefixGraph(G,distances=False)
    seq=r["token_ids"]
    first=seq.index(EOS) if EOS in seq else None
    assert first==r["first_eos"]
    snapshots=[]
    b=seq if first is None else seq[:first]
    body=tuple(VOCAB[v] for v in b)
    for idx,t in enumerate(body,1):
        k.feed(t)
        if idx in LIMITS and idx<len(body):
            n=len(k.symbols)
            snapshots.append(dict(length=idx,n=n,edges=len(k.edges),d=len(k.edges)/max(1,n),phase=k.phase,
                                  covered=len(k.current_cov),c2_eos=k.c2_eos))
    c=graph_counts(k.symbols,k.edges)
    # "complete edge" is lexical completion, distinct from native graph acceptance.
    assert c["n"]==r["n_nodes"] and c["covered"]==r["covered"],r["sample_id"]
    out=dict(sample_id=r["sample_id"],split=entry["split"],source=entry["source"],train_seed=int(r["train_seed"]),
        sampling_seed=r["rng_seed"],e=float(r["condition"]["formation_energy_per_atom"]),system=r["target_system"],
        length=len(body),eos=first,n=c["n"],edges=c["edge_raw"],d=c["density"] or 0.,covered=c["covered"],phase=k.phase,
        coverage_success=bool(c["n"] and c["covered"]==c["n"]),edge_closed=bool(k.phase=="edge"),
        legal_eos=bool(first is not None and k.c2_eos),native=bool(r["native_graph_ok"]),
        parse=bool(r["parse_ok"]),reconstruction=bool(r["full_reconstruction"]),
        reasonable=bool(r["reasonable"]),status=r["status"],fingerprint="")
    # Exact token identity is retained for all failures; structure matches are added independently.
    out["fingerprint"]=hashlib.sha256(" ".join(body).encode()).hexdigest()
    return out,snapshots


def group_records(rows,invent):
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    by_yield=defaultdict(list)
    unions={q["sample_id"]:q["sample_id"] for q in rows}
    def root(key):
        while unions[key]!=key:
            key=unions[key]
        return key
    def connect(a,b):
        a,b=root(a),root(b)
        if a!=b:unions[max(a,b)]=min(a,b)
    looks={x["r"]["sample_id"]:x["r"] for x in invent}
    seen={}
    exceptions=[]
    comparisons=0
    structure_n=0
    for row in rows:
        key=row["sample_id"]
        prev=seen.setdefault(row["fingerprint"],key)
        if key!=prev:connect(key,prev)
        record=looks[key]
        if not record.get("structure_json"):continue
        p=Path(record["evidence_dir"])/record["structure_json"]
        try:
            s=Structure.from_dict(load(p))
        except (ValueError,TypeError,KeyError,OSError) as e:
            exceptions.append(dict(sample_id=key,path=str(p),error=f"{type(e).__name__}: {e}"))
            continue
        structure_n+=1
        cohort=by_yield[s.composition.reduced_formula]
        for ok,o in cohort:
            comparisons+=1
            try:
                if matcher.fit(s,o) and matcher.fit(o,s):connect(key,ok)
            except (ValueError,TypeError,KeyError,RuntimeError,ArithmeticError) as e:
                exceptions.append(dict(sample_id=key,other=ok,error=f"{type(e).__name__}: {e}"))
        cohort.append((key,s))
    for row in rows:row["analysis_group"]=root(row["sample_id"])
    groups={row["analysis_group"] for row in rows if row["split"]=="historical_validation"}
    overlap=[row["sample_id"] for row in rows if row["split"]=="historical_train" and row["analysis_group"] in groups]
    return set(overlap),dict(structures_read=structure_n,matcher_pairs=comparisons,exceptions=exceptions,
                             split_shared_train_rows=overlap,validation_groups=len(groups))


def stat_entry(x):
    x=np.asarray(x,dtype=float)
    return [float(np.nanquantile(x,.025)),float(np.nanquantile(x,.975))] if np.any(np.isfinite(x)) else None


def group_weights(val,groups):
    unique=sorted({r[groups] for r in val})
    ids={k:j for j,k in enumerate(unique)}
    n=len(unique)
    rng=np.random.default_rng(SEED)
    w=rng.multinomial(n,np.repeat(1./n,n),size=10000)
    return w[:,[ids[r[groups]] for r in val]]


def stats(p,y,w):
    ll=-(y*np.log(np.maximum(1e-15,p))+(1-y)*np.log(np.maximum(1e-15,1-p)))
    bs=(p-y)**2
    def metric(v):
        return dict(point=float(v.mean()),ci=stat_entry((w@v)/w.sum(1)))
    cnum=np.minimum(9,(10*p).astype(int))
    e=abs((np.eye(10)[cnum]*(p-y)[:,None]).mean(0)).sum()
    rb=[]
    for b in range(10):
        mb=cnum==b
        rb.append(dict(n=int(mb.sum()),forecast=float(p[mb].mean()) if mb.any() else None,
                       observed=float(y[mb].mean()) if mb.any() else None))
    # AUC and AP over weighted unique bootstrap datasets; repeated landmarks retain common parent weights.
    metric_draws=[[],[]]
    for ww in w[:2000]:
        ok=ww>0
        if len(set(y[ok]))<2: continue
        metric_draws[0].append(roc_auc_score(y,p,sample_weight=ww))
        metric_draws[1].append(average_precision_score(y,p,sample_weight=ww))
    return dict(n=len(y),successes=int(y.sum()),nll=metric(ll),brier=metric(bs),ece10=float(e),
                auroc=dict(point=float(roc_auc_score(y,p)),ci=stat_entry(metric_draws[0])),
                average_precision=dict(point=float(average_precision_score(y,p)),ci=stat_entry(metric_draws[1])),
                bootstrap_rank_used=len(metric_draws[0]),reliability=rb),ll


def run_fit(train,val,planner,scope):
    models={"F0":("length",),"F1":("length","n"),"F2":("length","n","d"),
            "F3":("length","n","d","e"),"F2_interaction":("length","n","d","interaction"),
            "F1_plus_plan":("length","n","plan_n","plan_d"),"F2_plus_plan":("length","n","d","plan_n","plan_d")}
    for rows in (train,val):
        z=np.array([[*[float(r["system"]==s) for s in SYMS],r["e"]] for r in rows])
        cc=np.array(load(HERE/"config/planner_config.json")["train_centers"])
        pp=predict_tuple(planner["joint"],z).reshape(-1,4,4)
        for r,n,d in zip(rows,pp.sum(2)@cc[0],pp.sum(1)@cc[1],strict=True):
            r.update(plan_n=n,plan_d=d,interaction=r["n"]*r["d"])
    y=np.array([r["reasonable"] for r in train],dtype=int)
    vy=np.array([r["reasonable"] for r in val],dtype=int)
    w=group_weights(val,"analysis_group")
    details=[]; losses={}; out={}
    for n, cols in models.items():
        x,xx=(np.array([[r[q] for q in cols] for r in p],dtype=float) for p in (train,val))
        sc=StandardScaler().fit(x)
        model=LogisticRegression(C=1.,random_state=SEED,max_iter=1500).fit(sc.transform(x),y)
        s=model.predict_proba(sc.transform(xx))[:,1]
        u, l=stats(s,vy,w)
        losses[n]=l
        out[n]=dict(**u,coefs=dict(zip(cols,model.coef_[0].tolist(),strict=True)))
        for r,p in zip(val,s,strict=True):
            details.append(dict(model=n,sample_id=r["sample_id"],group=r["analysis_group"],
                                 prefix_length=r["length"],reasonable=r["reasonable"],probability=float(p)))
    changes={}
    for a,b in (("F1","F0"),("F2","F1"),("F3","F2"),("F2_interaction","F2"),("F1_plus_plan","F1"),("F2_plus_plan","F2")):
        d=losses[a]-losses[b]
        changes[f"{a}_minus_{b}"]=dict(point=float(d.mean()),ci=stat_entry((w@d)/w.sum(1)))
    write_csv(DATA/f"closure_predictions_{scope}.csv",details)
    return dict(train_n=len(train),val_n=len(val),by_model=out,nll_changes=changes)


def strata(rows,edges):
    comp={}
    for j,name in enumerate(("short","medium","long","longest_20pct")):
        bag=[r for r in rows if np.searchsorted(edges,r["length"])==j]
        n=len(bag)
        d={}
        for k in ("coverage_success","edge_closed","legal_eos","parse","native","reconstruction","reasonable"):
            v=sum(r[k] for r in bag)
            phat=v/n if n else 0.
            half=1.96*((phat*(1-phat)/n+1.96**2/(4*n*n))**.5)/(1+1.96**2/n) if n else None
            pt=(phat+1.96**2/(2*n))/(1+1.96**2/n) if n else None
            d[k]=dict(events=v,ci=[max(0.,pt-half),min(1.,pt+half)] if n else None)
        comp[name]=dict(n=n,stats=d)
    return comp


def main():
    start=monotonic()
    source=inventory()
    ends=[]; snaps={}
    for q in source:
        row,ss=summaries(q)
        ends.append(row)
        snaps[row["sample_id"]]=ss
    dup,receipt=group_records(ends,source)
    train=[r for r in ends if r["split"]=="historical_train" and r["sample_id"] not in dup]
    val=[r for r in ends if r["split"]=="historical_validation"]
    assert set(r["analysis_group"] for r in train).isdisjoint(r["analysis_group"] for r in val)
    write_csv(DATA/"closure_historical_endpoints.csv",ends)
    all_prefix=[{**r,**s} for r in ends for s in snaps[r["sample_id"]]]
    write_csv(DATA/"closure_historical_prefixes.csv",all_prefix)
    prefix_train=[x for x in all_prefix if x["split"]=="historical_train" and x["sample_id"] not in dup]
    prefix_val=[x for x in all_prefix if x["split"]=="historical_validation"]
    pth=HERE/"models/P8_logistic.joblib"
    assert sha(pth)==load(DATA/"planner_results.json")["models"]["P8:logistic"]["sha256"]
    planner=joblib.load(pth)
    a=run_fit(train,val,planner,"endpoint")
    b=run_fit(prefix_train,prefix_val,planner,"prefix")
    effect=b["nll_changes"]["F2_minus_F1"]
    assert all(r["e"]==train[0]["e"] for r in train+val), "Formation energy variation needs explicit audit"
    cut=load(DATA/"label_audit.json")["train_length_cutoffs"]
    corr=float(spearmanr([r["length"] for r in val],[r["n"] for r in val]).statistic)
    dump(DATA/"closure_results.json",dict(counts=receipt,endpoint=a,prefix=b,conditions=sorted({x["e"] for x in ends}),
         historical_val_by_length=strata(val,cut),cutoffs=cut,validation_length_nodes_rho=corr,
         gate=(effect["point"]<=-.02 and effect["ci"][1]<0 and not receipt["exceptions"]),
         seconds=monotonic()-start))
    print("closure",effect,"group receipt",receipt,flush=True)


if __name__=="__main__":
    main()
