"""Score identical saved teacher-forced prefixes without an additional model call."""
from collections import Counter
from time import monotonic

from scipy.special import logsumexp

from common41 import *
from constraints import Grammar
from mask30 import Masks, Prefix
from plan_decode41 import Committed, Plan, apply

START=41033


def assess(archive, receipt, rows, candidates):
    with np.load(archive,allow_pickle=False) as buf:
        logits=buf["logits"][0]
        ids=buf["target_ids"]
        lengths=buf["lengths"]
    g=Grammar(load(VOCAB_PATH)["stoi"])
    masks=Masks(g)
    sizes={}
    for i,r in enumerate(receipt["rows"]):
        gid=r["group"]
        if gid not in rows: continue
        prefix=Prefix(g)
        state=Committed()
        ns=int(lengths[i])
        score={}
        roles=Counter()
        for pos,t in enumerate(ids[i,:ns]):
            token=g.itos[t]
            ok=masks.allowed_ids(prefix,415-pos)
            assert t in ok
            c=np.asarray(ok,dtype=int)
            a=logits[i,pos]
            base=float(a[t]-logsumexp(a[c].astype(float)))
            role=r["roles"][pos]
            roles[role]+=1
            for tag,plan in candidates[gid].items():
                if plan is None: continue
                change=apply(a,prefix,state,ok,plan)
                value=float(change[t]-logsumexp(change[c].astype(float))-base)
                d=score.setdefault(tag,Counter())
                d[role]+=value
                d["all"]+=value
            state=state.after(prefix,token)
            prefix.append(token)
        sizes[gid]=[dict(group=gid,arm=key,positions=ns,delta_logp_per_token=x["all"]/ns,
                         delta_eos_logp=x["EOS"],delta_node_logp=x["Node"]/max(1,roles["Node"]),
                         delta_edge_label_logp=x["periodic"]/max(1,roles["periodic"])) for key,x in score.items()]
    return sizes


def main():
    start=monotonic()
    frozen=next(s for s in load(P40/"data/teacher_probe_receipt.json") if s["kind"]=="raw")
    reference={r["group"]:r for r in read_csv(DATA/"oracle_predicted_permuted_plan.csv")}
    candidates={}
    for gid,r in reference.items():
        n,d=(float(r[k]) for k in ("oracle_binned_n","oracle_binned_density"))
        pred=Plan(float(r["predicted_n"]),float(r["predicted_density"]))
        perm=Plan(float(r["permuted_n"]),float(r["permuted_density"])) if r["permuted_group"] else None
        candidates[gid]={"oracle":Plan(n,d),"predicted":pred,"permuted":perm}
    full=[]
    for rec in frozen["batches"]:
        path=P40/rec["path"]
        assert sha(path)==rec["sha256"]
        full.extend(z for a in assess(path,rec,reference,candidates).values() for z in a)
    assert full
    stats={}
    for arm in ("oracle","predicted","permuted"):
        r=[v for v in full if v["arm"]==arm]
        random=np.random.default_rng(START)
        ix=random.integers(len(r),size=(10000,len(r)))
        estimates={}
        for k in ("delta_logp_per_token","delta_eos_logp","delta_node_logp","delta_edge_label_logp"):
            a=np.array([q[k] for q in r])
            estimates[k]={"point":float(a.mean()),"ci":np.quantile(a[ix].mean(1),[.025,.975]).tolist()}
        stats[arm]=dict(n=len(r),stats=estimates)
    write_csv(DATA/"archived_prefix_plan_diagnostic.csv",full)
    dump(DATA/"archived_prefix_plan_diagnostic.json",dict(estimates=stats,network_calls=0,new_generations=0,seconds=monotonic()-start))
    print(stats,flush=True)


if __name__=="__main__":
    main()
