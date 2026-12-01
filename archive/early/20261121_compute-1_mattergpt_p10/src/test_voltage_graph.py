"""Positive, negative and bounded-reference CPU cases before the cohort run."""
import random
from itertools import combinations

from slices.core import SLICES
from periodic_graph_validator import parse_text
from sympy import Matrix

from shared import BASE, OUT, csv_rows, write_json
from voltage_graph import Graph, ZERO, add, equivalent, neg, sub

RNG=random.Random(910110)
BASIS=((1,0,0),(0,1,0),(0,0,1))


def act(g):
    n=len(g.symbols)
    p=list(range(n))
    RNG.shuffle(p)
    w=[list(x) for x in BASIS]
    for _ in range(3):
        i,j=RNG.sample(range(3),2)
        k=RNG.choice((-2,-1,1,2))
        w[i]=[x+k*y for x,y in zip(w[i],w[j],strict=True)]
    if RNG.randrange(2):
        w[1],w[2]=w[2],w[1]
    assert abs(Matrix(w).det())==1
    gauge=[tuple(RNG.randint(-3,3) for _ in range(3)) for _ in range(n)]
    edges=[]
    for i,j,v in g.edges:
        image=tuple(sum(x*y for x,y in zip(u,v,strict=True)) for u in w)
        t=add(image,sub(gauge[i],gauge[j]))
        edge=(p[i],p[j],t) if RNG.randrange(2) else (p[j],p[i],neg(t))
        edges.append(edge)
    RNG.shuffle(edges)
    labels=[None]*n
    for i,j in enumerate(p):
        labels[j]=g.symbols[i]
    return Graph.from_edges(labels,edges)


def graph(text):
    p=parse_text(" ".join(text.split()))
    return Graph.from_edges(p.symbols,p.edges)


def main():
    records=[]
    def check(name,a,b,expect="EQUAL"):
        for aa,bb,direction in ((a,b,"forward"),(b,a,"reverse")):
            result=equivalent(aa,bb)
            records.append({"case":name,"direction":direction,"expected":expect,
                            "actual":result.verdict,"node_maps":result.node_maps,
                            "anchor_trials":result.candidates})
            if result.verdict!=expect:
                write_json(OUT/"equivalence/correctness_failed.json",records)
                raise AssertionError((name,direction,result))
            if result.verdict=="EQUAL":
                assert aa.bucket==bb.bucket

    g=Graph.from_edges
    for rank in (0,1,2,3):
        for k in range(24):
            fixture=g(("Na","Na","Cl","O","O"),[(0,2,ZERO),(1,2,BASIS[0]),
                       (3,4,BASIS[2])]+[(k%2,2,(1,0,0))]*(rank>0)+
                       [(k%2,k%2,BASIS[r]) for r in range(rank)])
            check(f"synthetic_rank{rank}_{k:02}",fixture,act(fixture))
    m = g(("Na","Cl"),[(0,1,ZERO),(0,1,(2,0,0)),(0,0,(0,1,0)),(1,1,(0,0,1))])
    negatives=[
        ("element",m,g(("K","Cl"),m.edges)),
        ("labels_at_different_degrees",g(("Na","Cl","Na"),[(0,1,ZERO),(1,2,ZERO)]),
         g(("Cl","Na","Na"),[(0,1,ZERO),(1,2,ZERO)])),
        ("wrong_connectivity",m,g(m.symbols,[(0,0,ZERO),(1,1,(2,0,0)),(0,0,(0,1,0)),(1,1,(0,0,1))])),
        ("same_rank_different_index",m,g(m.symbols,[(0,1,ZERO),(0,1,(3,0,0)),(0,0,(0,1,0)),(1,1,(0,0,1))])),
        ("fractional_shear",g(("C",),[(0,0,x) for x in ((2,0,0),(0,2,0),(0,0,1))]),
         g(("C",),[(0,0,x) for x in ((2,0,0),(1,2,0),(0,0,1))])),
        ("disconnected_components_need_common_U",
         g(("Na","Cl"),[(0,0,(1,0,0)),(1,1,(0,1,0)),(1,1,(0,0,1))]),
         g(("Na","Cl"),[(0,0,(1,1,0)),(1,1,(0,2,0)),(1,1,(0,0,1))])),
        ("rank1_same_gcd_unequal_bundles",g(("Li",),[(0,0,(1,0,0)),(0,0,(3,0,0))]),
         g(("Li",),[(0,0,(1,0,0)),(0,0,(4,0,0))])),
    ]
    for name,a,b in negatives:
        check(name,a,b,"DIFFERENT")
    limit=equivalent(m,act(m),candidate_cap=0)
    assert limit.verdict=="UNKNOWN"
    # Independent analytic oracle for one-vertex rank-1 graph, not HNF or tree means.
    # U sends primitive direction to primitive direction, so scalar multisets must agree.
    scalar_sets=list(combinations(range(1,7),2))
    for a in scalar_sets:
        for b in scalar_sets:
            lhs=g(("Na",),[(0,0,(v,0,0)) for v in a])
            rhs=g(("Na",),[(0,0,(v,-2*v,v)) for v in b])
            check(f"bounded_rank1_{a}_{b}",lhs,rhs,"EQUAL" if a==b else "DIFFERENT")
    # Stratified historical raw texts are used just as fixtures, not for gate tuning.
    source=BASE/"results/baseline/decode_results.csv"
    old=[r for r in csv_rows(source) if r["decode_status"]=="FULL_STRUCTURE_RETURNED"]
    for row in old[::max(1,len(old)//12)][:12]:
        a=graph(row["SLICES"])
        for i in range(2):
            check(f"archive_{row['candidate_id']}_{i}",a,act(a))
    e1=SLICES.__new__(SLICES)
    a="Na Cl 0 1 ooo 1 0 +oo"
    b="Cl Na 0 1 +oo 1 0 ooo"
    assert e1.get_canonical_SLICES(a)==e1.get_canonical_SLICES(b)
    assert graph(a)==graph("Na Cl 0 1 ooo 1 0 +oo 1 0 +oo")
    assert graph("Na Na 0 1 +oo")==graph("Na Na 1 0 -oo")
    write_json(OUT/"equivalence/correctness_cases.json",records)
    result={"status":"PASS","directional_cases":len(records),"positive":sum(x["expected"]=="EQUAL" for x in records),
            "negative":sum(x["expected"]=="DIFFERENT" for x in records),"budget_unknown":limit.verdict,
            "case_max_anchor_trials":max(r["anchor_trials"] for r in records),
            "case_max_node_maps":max(r["node_maps"] for r in records)}
    write_json(OUT/"equivalence/correctness_summary.json",result)
    print(result,flush=True)


if __name__=="__main__":
    main()
