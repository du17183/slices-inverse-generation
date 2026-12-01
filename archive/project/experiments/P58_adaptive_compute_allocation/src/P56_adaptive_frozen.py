"""Counterfactual scheduling in a fixed replay pool, without changing any tokens."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE=Path(__file__).resolve().parents[1]
P46=HERE.parent/"P46_mtp_k2_replication/runs"
P55=HERE.parent/"P55_constraint_triggered_mtp/data"
BS=(.25,.5,.75,1.)
T=64
SEEDS=(42,43,44)

def load(p):
    return json.loads(p.read_text())

def rows(p):
    with gzip.open(p,"rt") as f:return list(map(json.loads,f))

def contexts(seed):
    hist=rows(P55/f"rollout_{seed}_manifest.jsonl.gz")
    with np.load(P55/f"rollout_{seed}_masks.npz",allow_pickle=False) as a:
        p=a["positions"];off=a["offsets"];keys=a["keys"]
    with np.load(P55/f"metrics_{seed}_rollout.npz",allow_pickle=False) as a:
        fields={k:a[k] for k in ("M3_r","M3_entropy","M3_top1_blocked","M3_candidate_xor","M3_sample_tv")}
    assert keys.tolist()==[r["key"] for r in hist]
    lookup={}
    for i,r in enumerate(hist):
        if r["arm"]!="M3":continue
        j=int(off[i]);end=int(off[i+1])
        passed=min(T,end-j)
        z=p[j:j+passed]
        state=z[-1]
        stop=end-j<=T
        prefixes=[q for q in r["ids"][1:1+passed]]
        valid=z[:,8]>0
        arr=[]
        for key,values in fields.items():
            v=values[j:j+passed]
            keep=valid&np.isfinite(v)
            log=v[keep].astype(float)
            arr.extend([float(log.mean()),float(log[-1]),float(log.max())] if len(log) else [0.,0.,0.])
        small=[passed,state[1],state[2],state[3],int(stop)]
        full=[*small,state[4],state[5],state[7],state[8],state[11],int(valid.sum()),
              *arr]
        bucket=(r["system"],tuple(prefixes[:min(24,len(prefixes))]))
        lookup[r["key"]]=(small,full,bucket,int(stop))
    return lookup

def cohort(seed,dec,lookup):
    box=P46/f"seed_{seed}/M3"/dec
    meta=load(box/"outcomes.json");match=load(box/"matching.json")
    geo=load(box/"geometry_clusters.json")
    dist=np.load(box/"distances.npz",allow_pickle=False)["p30"]
    assert len(meta)==500 and [r["candidate_id"] for r in meta]==list(range(500))
    features=[]; rich=[]; buckets=[]; ended=[]
    for r in meta:
        a,b,c,d=lookup[r["sample_id"]]
        features.append(a);rich.append(b);buckets.append(c);ended.append(d)
    cost=np.array([max(float(r["worker_cpu_s"]),.001) for r in meta])
    good=np.array([r["reasonable"] for r in meta],dtype=bool)
    eligible=np.array([i in set(match["eligible"]) for i in range(len(meta))])
    nmap={i:j for j,i in enumerate(geo["request_candidates"])}
    assert dist.shape==(len(nmap),len(nmap))
    neigh=defaultdict(set)
    for i,j in match["pairs"]:
        neigh[i].add(j);neigh[j].add(i)
    return dict(seed=seed,dec=dec,meta=meta,good=good,eligible=eligible,worker=cost,buckets=buckets,
        s=np.array(features),r=np.array(rich),ended=np.array(ended,dtype=bool),neigh=neigh,dist=dist,geo=nmap,
        groups=np.array([r["crystal_group"] for r in meta]),representatives=match["representatives"],
        jobs_s=load(box/"cpu_timing.json")["seconds"],GPU_s=load(box/"decode_timing.json")["seconds"])

def continuous(t,y,test):
    scale=StandardScaler().fit(t)
    return Ridge(alpha=10.).fit(scale.transform(t),y).predict(scale.transform(test))

def train(train_x,y,test_x):
    if np.unique(y).size==1:return np.full(len(test_x),y.mean())
    s=StandardScaler().fit(train_x)
    p=LogisticRegression(C=1.,max_iter=200,random_state=560042).fit(s.transform(train_x),y)
    return p.predict_proba(s.transform(test_x))[:,1]

def out_of_fold(X,y,cost,groups):
    p=np.empty(len(y));dt=np.empty(len(y));proof=[]
    for tr,te in GroupKFold(4).split(X,y,groups):
        assert not set(groups[tr])&set(groups[te])
        p[te]=train(X[tr],y[tr],X[te])
        dt[te]=np.clip(np.exp(continuous(X[tr],np.log(cost[tr]),X[te])),.001,np.max(cost[tr]))
        proof.append(dict(train_groups=len(set(groups[tr])),test_groups=sorted(set(groups[te]))))
    return p,dt,proof

def pick(ranking,amounts,limit):
    # The order uses only known state. Hidden actual costs are charged afterward.
    # If the deadline interrupts a job it produces no endpoint.
    r=np.asarray(ranking,dtype=int)
    return r[np.cumsum(amounts[r])<=limit+1e-9].tolist()

def density_order(weight,keys):
    result=[];seen=defaultdict(int)
    left=set(range(len(weight)))
    while left:
        i=max(left,key=lambda j:(weight[j]/(1+seen[keys[j]]),-j))
        left.remove(i);result.append(i);seen[keys[i]]+=1
    return result

def outcome(ids,c):
    ids=sorted(ids)
    rep=[]
    rel=c["neigh"]
    e=c["eligible"]
    representatives=set()
    for j in ids:
        if e[j] and not (rel[j]&representatives):
            rep.append(j);representatives.add(j)
    meta=c["meta"]
    vr=[c["geo"][j] for j in rep if j in c["geo"]]
    med=[abs(float(meta[j]["eform_proxy"])+1.) for j in rep if meta[j]["eform_proxy"] is not None]
    hit=sum(x<=.1 for x in med)
    arr=c["dist"][np.ix_(vr,vr)]
    geo=float(arr[np.triu_indices(len(vr),1)].mean()) if len(vr)>1 else None
    return dict(launched=len(ids),reasonable=int(c["good"][ids].sum()),unique=len(rep),
        novel_unique=sum(not meta[j]["training_match"] for j in rep),proxy_n=len(med),
        proxy_abs_error=float(np.mean(med)) if med else None,proxy_hit=hit,
        geometry=geo,geometry_support=len(vr),strata_coverage=len(set(c["groups"][ids])),
        cpu_service_s=float(c["worker"][ids].sum()),representatives=rep)

def boot(cand,base,cohorts):
    dd=defaultdict(int)
    for a,b,c in zip(cand,base,cohorts,strict=True):
        for i in a:dd[c["groups"][i]]+=1
        for i in b:dd[c["groups"][i]]-=1
    x=np.array(list(dd.values()),float)
    rng=np.random.default_rng(560043)
    if not len(x):return dict(delta_count=0.,CI=[0.,0.],groups=0)
    t=rng.choice(x,(3000,len(x)),replace=True).sum(1)
    return dict(delta_count=float(x.sum()),CI=np.quantile(t,[.025,.975]).tolist(),groups=len(x))

def main():
    source={seed:contexts(seed) for seed in SEEDS}
    result={};selected={}
    for dec in ("C0","C2"):
        cs=[cohort(s,dec,source[s]) for s in SEEDS]
        short=np.vstack([c["s"] for c in cs]);full=np.vstack([c["r"] for c in cs])
        y=np.concatenate([c["good"] for c in cs]);cost=np.concatenate([c["worker"] for c in cs])
        g=np.concatenate([c["groups"] for c in cs])
        simple,ds,proof=out_of_fold(short,y,cost,g)
        p,dr,_=out_of_fold(full,y,cost,g)
        report=dict(AUC_simple=float(roc_auc_score(y,simple)),AUC_rich=float(roc_auc_score(y,p)),
            AP_simple=float(average_precision_score(y,simple)),AP_rich=float(average_precision_score(y,p)),
            brier_simple=float(np.square(simple-y).mean()),brier_rich=float(np.square(p-y).mean()),folds=proof,cells={})
        for j,c in enumerate(cs):
            s=slice(j*500,(j+1)*500)
            assert outcome(list(range(500)),c)["representatives"]==c["representatives"]
            idx=list(range(500))
            rng=np.random.default_rng(560042+c["seed"])
            fee=c["worker"]
            simple_score=simple[s]/ds[s]
            rich=p[s]/dr[s]
            rankings=dict(FIFO=idx,RoundRobin=sorted(idx,key=lambda n:(n%10,n//10)),
                          Random=rng.permutation(500).tolist(),Simple=np.argsort(-simple_score,kind="stable").tolist(),
                          RiskPerCost=np.argsort(-rich,kind="stable").tolist(),Density=density_order(rich,c["buckets"]))
            cuts={}
            by_fields={}
            for budget in BS:
                variants={}
                tagged={}
                for name,ordered in rankings.items():
                    ids=pick(ordered,fee,float(fee.sum()*budget))
                    metrics=outcome(ids,c)
                    variants[name]=metrics
                    tagged[name]=ids
                cuts[str(budget)]=variants
                selected[dec,c["seed"],str(budget)]=tagged
            # Token simulation charges 64-prefix startup for all 500 requests. Under old
            # batch padding each continued row consumes the same suffix quota. No wall-clock claim.
            rr={"FIFO":rankings["FIFO"],"RoundRobin":rankings["RoundRobin"],"Random":rankings["Random"],
                "Simple":np.argsort(-simple[s],kind="stable").tolist(),
                "Risk":np.argsort(-p[s],kind="stable").tolist(),"Density":density_order(p[s],c["buckets"])}
            gpu={}
            for budget in BS:
                available=max(0,int((budget*415*500-500*T)//(415-T)))
                gpu[str(budget)]={n:outcome(v[:available],c) for n,v in rr.items()}
            report["cells"][c["seed"]]=dict(CPU_worker_sum=float(fee.sum()),historical_cpu_wall=c["jobs_s"],
                historical_gpu_wall=c["GPU_s"],completed_by_prefix=int(c["ended"].sum()),
                curves=cuts,row_token_sim=gpu)
        report["primary_vs_baselines"]={}
        for name in ("RiskPerCost","Density"):
            for other in ("FIFO","RoundRobin","Random","Simple"):
                a=[report["cells"][s]["curves"]["0.5"][name]["representatives"] for s in SEEDS]
                b=[report["cells"][s]["curves"]["0.5"][other]["representatives"] for s in SEEDS]
                report["primary_vs_baselines"][f"{name}-{other}"]=dict(
                    individual=[len(i)-len(j) for i,j in zip(a,b,strict=True)],**boot(a,b,cs),
                    overall_relative=(sum(map(len,a))/sum(map(len,b))-1))
        result[dec]=report
    result["scope"]="completed P46 K=2 C0/C2 pool. No new trajectories. Fixed worker service budget and a separate padded row-token proxy."
    dst=HERE/"adaptive_inference"
    (dst/"cpu.json").write_text(json.dumps(result,indent=2)+"\n")
    (dst/"selected_requests.json").write_text(json.dumps({"|".join(map(str,k)):v for k,v in selected.items()},indent=1)+"\n")
    for key in ("C0","C2"):
        r=result[key]
        print(key,r["AUC_simple"],r["AUC_rich"],r["primary_vs_baselines"],flush=True)

if __name__=="__main__":main()
