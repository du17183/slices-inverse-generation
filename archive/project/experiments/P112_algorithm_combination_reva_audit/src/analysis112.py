"""D4 decomposition in old or new candidate pools and crossed model comparisons."""
from itertools import product
import sys
import numpy as np
from scipy.stats import t
from core112 import *
from select111 import take,measure,QUALITY
from stats111 import effect,holm
METHODS=("D2","Random","D4-Random","D4-MaxMin","D4-Fallback")
FIELDS=(*QUALITY,"geometry","unique_ratio","angle_geometry","cluster_coverage","eform_mae","gap_mae","nearest","unique_conditional_geometry","e3_coverage")

def selection(pool,k,r):
    rows_=pool["rows"][:k];dist=pool["distance"][:k]
    sd=pool["seed"];target=pool["target_id"]
    valid=[i for i,x in enumerate(rows_) if x["valid"] and x["score"] is not None and x["fingerprint"] and x["P0_error"]<=.35]
    rng=sorted(range(k),key=lambda j:key112("selector",sd,target,j))
    q,qlog=take(rows_,dist,"D2",r,sd,target)
    f,flog=take(rows_,dist,"D4",r,sd,target)
    strict=[a["candidate"] for a in flog if a["reason"]!="quality-fallback"]
    assert len(strict)==min(len(valid),r) and set(strict).issubset(valid)
    a=pool|dict(rows=rows_+[dict(id=None,valid=False,parsed=False,native=False,relax=False,eform_hit=False,gap_hit=False,joint=False,
             fingerprint=False,eform_error=None,gap_error=None)]*r,
       distance=[*(rr[:k]+[0.]*r for rr in dist),*([[0.]*(k+r)]*r)],
       angle_distance=[*(rr[:k]+[-1.]*r for rr in pool["angle_distance"][:k]),*([[-1.]*(k+r)]*r)])
    results=[]
    for name,ids,steps in zip(METHODS,[q,rng[:r],[i for i in rng if i in valid][:r],strict,f],[qlog,[],[],[x for x in flog if x["reason"]!="quality-fallback"],flog]):
        z=measure(a,ids+list(range(k,k+r-len(ids))),k)
        pp=[x["P0_error"] for x in rows_ if x["P0_error"] is not None]
        results.append(dict(model=pool["policy"],seed=sd,target=target,K=k,R=r,method=name,
            eligible_n=len(valid),valid_n=sum(x["valid"] for x in rows_),pool_mean_P0_MAE=float(np.mean(pp)) if pp else None,
            missing=r-len(ids),fallback=sum(x["reason"]=="quality-fallback" for x in steps),composition=rows_[0]["composition"],
            P0_selected=[rows_[i]["P0_error"] for i in ids],selected_steps=steps,**z))
    return results

def ti(values):
    if len(values)<2:return dict(seed_n=len(values),by_seed=values,seed_ci95=None,seed_sd=None)
    y=np.array(values);sd=float(y.std(ddof=1));h=float(t.ppf(.975,len(y)-1)*sd/np.sqrt(len(y)))
    return dict(seed_n=len(y),by_seed=values,seed_ci95=[float(y.mean()-h),float(y.mean()+h)],seed_sd=sd)

def averages(a):
    z=[x for x in a if x is not None]
    return float(np.mean(z)) if z else None

def cond(data,terms,field,method_attr="method"):
    cols=[]
    for arm,sel,weight in terms:
        v={(r["target"],r["seed"]):r[field] for r in data if r["model"]==arm and r[method_attr]==sel}
        assert v
        cols.append((v,weight))
    keys=set.intersection(*(set(c) for c,_ in cols)); d=defaultdict(list); ds=defaultdict(list)
    base=defaultdict(list);upper=defaultdict(list)
    for k in sorted(keys):
        if any(c[k] is None for c,_ in cols):continue
        neg=sum(c[k]*(-w) for c,w in cols if w<0)
        pos=sum(c[k]*w for c,w in cols if w>0)
        base[k[0]].append(neg);upper[k[0]].append(pos);ds[k[1]].append(pos-neg)
    u=effect({k:averages(v) for k,v in base.items()},{k:averages(v) for k,v in upper.items()},1122026)
    return u|ti([averages(v) for _,v in sorted(ds.items())])

def separate(stage):
    start=P111/"data/test/pools.json" if stage=="history" else D/stage/"pools.json"
    data_=[d for p in read(start) if p["policy"]!="greedy" for d in selection(p,8,3)]
    root=D/stage;root.mkdir(exist_ok=True)
    save(root/"D4_selection.json",data_)
    feat=(*FIELDS,"eligible_n","valid_n","fallback","missing","pool_mean_P0_MAE")
    arms=sorted(set(q["model"] for q in data_))
    panel=[]
    for a,m in product(arms,METHODS):
        data=[x for x in data_ if (x["model"],x["method"])==(a,m)]
        bins=Counter(x["eligible_n"] for x in data)
        panel.append(dict(model=a,method=m,blocks=len(data),slots=len(data)*3,eligibility=bins,
                          **{f:averages([x[f] for x in data]) for f in feat}))
    emit(root/"D4_arm_summary.csv",panel)
    pair=[]
    if stage=="history":
        contrasts=[(f"{b}-{a}",[("default",a,-1),("default",b,1)]) for a,b in (
          ("D2","D4-Fallback"),("Random","D4-Random"),("D2","D4-Random"),("D4-Random","D4-MaxMin"),("D4-MaxMin","D4-Fallback"))]
    else:
        contrasts=[(f"{m}:{b}-{a}",[(m,a,-1),(m,b,1)]) for m,a,b in product(arms,["D2"],["D4-Fallback"])]
        contrasts+=[(f"{m}:{b}-{a}",[(m,a,-1),(m,b,1)]) for m in arms for a,b in (
          ("Random","D4-Random"),("D2","D4-Random"),("D4-Random","D4-MaxMin"),("D4-MaxMin","D4-Fallback"))]
        for a in ("K2","PRA"):
            contrasts.extend([
                (f"{a}:model_at_D2",[("MLE","D2",-1),(a,"D2",1)]),
                (f"{a}:average_model_main",[("MLE","D2",-.5),("MLE","D4-Fallback",-.5),(a,"D2",.5),(a,"D4-Fallback",.5)]),
                (f"{a}:average_D4_main",[("MLE","D2",-.5),(a,"D2",-.5),("MLE","D4-Fallback",.5),(a,"D4-Fallback",.5)]),
                (f"{a}:interaction",[(a,"D4-Fallback",1),(a,"D2",-1),("MLE","D4-Fallback",-1),("MLE","D2",1)])])
    for lab,terms in contrasts:
        for f in feat:
            pair.append(dict(contrast=lab,metric=f,**cond(data_,terms,f)))
    if stage!="history":
        pp=[p for p in pair if p["metric"]=="geometry" and p["contrast"] in ("K2:D4-Fallback-D2","PRA:D4-Fallback-D2") and p["n"]]
        holm(pp)
        results={}
        for a in ("K2","PRA"):
            rr={u["metric"]:u for u in pair if u["contrast"]==f"{a}:D4-Fallback-D2"}
            g=rr["geometry"];u=rr["unique_ratio"]
            good_geo=g["relative"]>=.1 and g["ci95"][0]>0 and g["holm"]<.05
            good_unique=u["ci95"][0]>=0
            good_q=all(rr[k]["noninferiority_lcb"]>=-.02 for k in QUALITY)
            certain_loss=any(rr[k]["ci95"][1]<-.02 for k in QUALITY)
            results[a]=dict(verdict="GO" if good_geo and good_unique and good_q else
               "CONDITIONAL GO" if good_geo and not certain_loss else "STOP",geometry=good_geo,unique=good_unique,quality=good_q,
               effects={k:rr[k] for k in ("geometry","unique_ratio",*QUALITY)})
        save(root/"D4_decision.json",results)
    emit(root/"D4_paired_effects.csv",pair)
    print(stage,len(data_),len(pair),flush=True)
if __name__=="__main__":separate(sys.argv[1])
