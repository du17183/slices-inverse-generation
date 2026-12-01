"""Binary request-pair checks and equal-size structural diversity sensitivity."""
from collections import defaultdict
import numpy as np

from common60 import dump, load, seed
from analyze60 import CFG, load_arms, prefix
from geometry38 import metric


def boot_binary(l,r,groups):
    vals=defaultdict(list)
    for a,b in zip(l,r,strict=True):
        rid=a["request_id"]
        assert rid==b["request_id"]
        vals[groups[rid]].append(int(a["reasonable"])-int(b["reasonable"]))
    pools=np.asarray([np.mean(v) for v in vals.values()])
    rng=np.random.default_rng(seed("binary reasonable bootstrap"))
    draws=rng.choice(pools,(4000,len(pools)),replace=True).mean(1)
    return dict(delta_pp=100*float(pools.mean()),ci_pp=(100*np.quantile(draws,[.025,.975])).tolist(),
                groups=len(pools))


def cluster_panel(l,r,links,groups,name):
    by_group={}
    full_profiles={}
    for label,pool in (("left",l),("right",r)):
        classes={}
        group_classes=defaultdict(set)
        for row in pool:
            v=links.get(row["sample_id"])
            if v and v["structure_class"] and v["fp"] is not None:
                class_id=v["structure_class"]
                if class_id not in classes:
                    classes[class_id]=len(classes)
                group_classes[groups[row["request_id"]]].add(classes[class_id])
        seen={}
        for row in pool:
            v=links.get(row["sample_id"])
            if v and v["structure_class"] in classes and v["fp"] is not None:
                seen.setdefault(classes[v["structure_class"]],v["fp"])
        full_profiles[label]=[seen[k] for k in range(len(seen))]
        by_group[label]=group_classes
    d={k:metric(v)[0] for k,v in full_profiles.items()}
    ordered=sorted(set(groups.values()))
    rng=np.random.default_rng(seed("diversity grouped bootstrap",name))
    draw=[]
    size=[]
    for _ in range(1200):
        ix=set(rng.choice(ordered,len(ordered),replace=True))
        clusters={a:sorted(set().union(*(b[g] for g in ix if g in b))) for a,b in by_group.items()}
        n=min(map(len,clusters.values()))
        if n<2:
            continue
        v={}
        for label,s in clusters.items():
            ix=rng.choice(s,n,replace=False)
            v[label]=float(d[label][np.ix_(ix,ix)][np.triu_indices(n,1)].mean())
        draw.append(v["left"]-v["right"])
        size.append(n)
    return dict(interval=np.quantile(draw,[.025,.975]).tolist(),mean=float(np.mean(draw)),count=len(draw),
                equal_count_range=[min(size),max(size)],seed_groups=len(ordered))


def main():
    arms=load_arms()
    req={r["request_id"]:r["crystal_group"] for r in load("manifests/requests_main.json")}
    labels={r["sample_id"]:r for r in load("metrics/structure_identity.json")}
    scopes={}
    for k in ("B0","B1","B2","B4","B6"):
        scopes[k]=boot_binary(arms["B5"],arms[k],req)
    draw={}
    draw["B0_vs_C0_equal"]=cluster_panel(arms["B0"],arms["C0"],labels,req,"B0_C0")
    draw["B5_vs_B1_equal"]=cluster_panel(arms["B5"],arms["B1"],labels,req,"B5_B1_equal")
    clock=load("metrics/arm_costs.json")
    c=load("metrics/analysis.json")["maximum_common_budget"]
    cap=c["device_s"],c["cpu_s"]
    l=arms["B0"]+prefix(arms["B5"],clock["B5"],cap)[0]
    r=arms["B0"]+prefix(arms["B1"],clock["B1"],cap)[0]
    draw["B5_vs_B1_dual"]=cluster_panel(l,r,labels,req,"B5_B1_dual")
    dump("metrics/more_paired_checks.json",dict(reasonable=scopes,geometry=draw))


if __name__=="__main__":
    main()
