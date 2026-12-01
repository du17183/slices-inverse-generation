"""Exact diagnostic enumeration of a fixed-edge family and a scoped rank-3 orbit."""
from collections import Counter
from itertools import product
from math import factorial
import time

from common105 import *
from equivalent_view_validator import parse, syntax, TOKENS
from equivalence_validator import raw_fingerprint
from graph53 import Graph

def permutations_multiset(items):
    bins=Counter(items)
    n=len(items)
    def visit(prefix):
        if len(prefix)==n:
            yield tuple(prefix)
        else:
            for x in sorted(bins):
                if bins[x]:
                    bins[x]-=1
                    prefix.append(x)
                    yield from visit(prefix)
                    prefix.pop()
                    bins[x]+=1
    yield from visit([])

def header_fixed(original,g):
    return original.split()[:-3*len(g.edges)]

def period(t):
    return "".join({-1:"-",0:"o",1:"+"}[i] for i in t)

def show(header,edges):
    return " ".join([*header,*(x for u,v,*t in edges for x in (str(u),str(v),period(t)))])

def det(a,b,c):
    return (a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0])
             + a[2]*(b[0]*c[1]-b[1]*c[0]))

def real_short():
    # Minimum m then stable identifier, declared independently of P104 scoring.
    archive=rows(asset(104,"manifests/P104_equivalence_admission.csv"))
    candidates=[]
    seen=set()
    for a in archive:
        if a["admission_status"]!="ELIGIBLE_TRAIN" or a["structure_id"] in seen:continue
        seen.add(a["structure_id"])
        m=len(json.loads(a["edge_mapping"]))
        candidates.append((m,a["structure_id"],a["original_slices"],a["level3_result"]))
    m,g,text,e3=min(candidates)
    return g,text

def examples():
    begin=time.monotonic()
    gid,ori=real_short()
    g=parse(ori)
    assert g and len(g.edges)<=6
    header=header_fixed(ori,g)
    polys=Counter(g.edges)
    count=factorial(len(g.edges))
    for n in polys.values():
        count//=factorial(n)
    raw=[]
    for edges in permutations_multiset(g.edges):
        name=show(header,edges)
        h=parse(name)
        assert h and h.elements==g.elements and h.space_group==g.space_group
        assert h.edges==edges and Counter(h.edges)==polys
        raw.append(dict(scope="REAL_FIXED_EDGE_MULTISET",source_id=gid,body=name,
                        body_sha256=hash_text(name),graph_sha256=raw_fingerprint(h),
                        periodic_token_ids_verified=True,raw_parser=True,exact_orbit_witness="identity_node_chart_edge_permutation",
                        frozen_C2=syntax(name),E3="NOT_CHECKED"))
    assert len(raw)==count==len({x["body_sha256"] for x in raw})
    first_done=time.monotonic()

    # For ordered basis columns e1,e2,e3, a triple is a GL(3,Z) image iff its
    # exact integer determinant is ±1. Edge-order and sign choices are already
    # covered by the ordered signed triple, so each string is counted once.
    # A real archived one-site record supplies a valid v4 header, not geometry.
    old=next(q for q in rows(asset(104,"manifests/P104_equivalence_admission.csv"))
             if q["structure_id"]=="cif_0253" and q["split"]=="val")
    ref=parse(old["original_slices"])
    assert len(ref.elements)==1
    head=header_fixed(old["original_slices"],ref)
    units=((1,0,0),(0,1,0),(0,0,1))
    v0=(0,0,0)
    bounded=[x for x in product((-1,0,1),repeat=3) if x!=v0 and period(x) in TOKENS]
    assert len(bounded)==26
    raw2=[]
    total=0
    for a,b,c in product(bounded,repeat=3):
        if abs(det(a,b,c))!=1:
            continue
        total+=1
        s=show(head,[(0,0,*t) for t in (a,b,c)])
        g2=parse(s)
        assert g2 is not None and len(g2.elements)==1 and g2.space_group==ref.space_group
        assert tuple(e[2:] for e in g2.edges)==(a,b,c)
        raw2.append(dict(scope="TOY_SINGLE_NODE_RANK3_E2_FIXED_HEADER",source_id="TOY_AXIS_BASIS",
                   body=s,body_sha256=hash_text(s),graph_sha256=raw_fingerprint(g2),periodic_token_ids_verified=True,
                   raw_parser=True,exact_orbit_witness=dict(matrix_columns=(a,b,c),determinant=det(a,b,c)),
                   frozen_C2=syntax(s),E3="NOT_CHECKED"))
    assert len(raw2)==total==len({x["body_sha256"] for x in raw2})
    assert raw and raw2
    # Independent number check partitions candidates by multisets of undirected
    # axes. Determinant-one triples cannot contain duplicate unoriented columns.
    from itertools import combinations
    axes=[t for t in bounded if t<tuple(-x for x in t)]
    unoriented=sum(abs(det(*ts))==1 for ts in combinations(axes,3))
    assert total==unoriented*factorial(3)*8
    emit(D/"P105_exact_orbit_certificates.csv",raw+raw2)
    def scope(out):
        return dict(n=len(out),parser_pass=sum(bool(x["raw_parser"]) for x in out),
                    E2_certified=len(out),E3="NOT_CHECKED",C2_status=dict(Counter(x["frozen_C2"] for x in out)))
    save(D/"P105_exact_enumeration.json",dict(real_source=gid,real_edges=len(g.edges),real=scope(raw),toy=scope(raw2),
           toy_axes_classes=unoriented,raw_periodic_triples_examined=26**3,
           real_seconds=first_done-begin,toy_and_write_seconds=time.monotonic()-first_done))
    print("P105 exhaustive scopes PASS",gid,len(raw),total,flush=True)

if __name__=="__main__":
    examples()
