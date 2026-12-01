"""Exact-condition binary group variance audit."""
from collections import defaultdict,Counter
import numpy as np
from io34 import B,DATA,P27,P31,P32,rows,rng,read,dump,check_frozen

def condition_bank():
    bank=rows(P27/"data_manifest/A_train.csv")
    assert len(bank)==1847
    samples={}
    # Distinct true training-anchor properties with balanced systems.
    for r in bank:
        samples.setdefault((r["Energy"],r["Crystal_System"]),r)
    by=defaultdict(list)
    for r in samples.values():
        by[r["Crystal_System"]].append(r)
    lookup=rng("train_condition_rng")
    for v in by.values():
        lookup.shuffle(v)
    result=[]
    while any(by.values()):
        for key in sorted(by):
            if by[key]:
                r=by[key].pop()
                result.append(dict(target=float(r["Energy"]),system=r["Crystal_System"],condition_id=r["Group_ID"]))
    return result

def describe(pool):
    out=[]
    for size in (4,8,16):
        for key,r in sorted(pool.items()):
            identities={(q["weight_sha"],str(q["condition"]),q["target_system"],q["arm"]) for q in r}
            assert len(identities)==1
            for j in range(0,len(r)-size+1,size):
                g=r[j:j+size]
                v=np.asarray([float(x["reasonable"]) for x in g])
                mu=float(v.mean())
                var=float(v.var())
                out.append(dict(group=f"{key}:{j//size}",mode=g[0]["arm"],n=size,system=g[0]["target_system"],
                  target=g[0]["condition"],checkpoint=g[0]["weight_sha"],seed=g[0]["train_seed"],mean=mu,var=var,
                  mixed=0<mu<1,all_success=mu==1,all_failed=mu==0,
                  advantages=((v-mu)/(var**.5+B["reward_epsilon"])).tolist(),candidates=[q["sample_id"] for q in g],
                  staged_failures=dict(Counter(x["status"] for x in g if not x["reasonable"]))))
    return out

def compact(items):
    by=defaultdict(list)
    for g in items:
        by[g["mode"],g["n"]].append(g)
    return {f"{m}:{n}":dict(groups=len(x),mixed=sum(g["mixed"] for g in x),
       success=sum(g["all_success"] for g in x),failed=sum(g["all_failed"] for g in x),
       mixed_fraction=float(np.mean([g["mixed"] for g in x])),mean_variance=float(np.mean([g["var"] for g in x])),
       mean_reward=float(np.mean([g["mean"] for g in x]))) for (m,n),x in by.items()}

def history():
    p=P31/"data/p30_request_index.json"
    q=P32/"runs/pool/outcomes.json"
    check_frozen(P31,p)
    check_frozen(P32,q)
    pool=defaultdict(list)
    for r in read(p):
        if r["arm"] in ("C0","C2"):
            pool[str((r["cohort"],r["model_path"],r["condition_key"],r["arm"]))].append(r)
    for r in read(q):
        if r["split"]=="train":
            pool[f"P32:{r['condition_id']}"].append(r)
    info=describe(pool)
    dump(DATA/"historical_reward_groups.json",info)
    s=compact(info)
    dump(DATA/"historical_reward_summary.json",s)
    print("Historical reward",s,flush=True)

if __name__=="__main__":
    history()
