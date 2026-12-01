"""Reuse geometry certification. Independently verify representations and chart witnesses."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import random
import time

import numpy as np
from pymatgen.core import Element, Structure
from pymatgen.analysis.structure_matcher import StructureMatcher
from slices.core import SLICES

from common53 import DATA, ROOT, REPORT, csvrows, digest, dump, experiment, load, readlines, table, textsha, writer
from graph53 import Graph, align_slots, bag, canonical_chart, chart_transform, maps, parse, pullback_slots, record, reverse, transport

P20,P26,P27,P29=map(experiment,(20,26,27,29))
MAN=P26/"reports/P26_dataset_A_manifest.csv"
NATIVE=None

def initialize():
    global NATIVE
    NATIVE=SLICES(graph_method="econnn",relax_model="none")

def write(f,row):
    f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")

def native_cif(row):
    c=Structure.from_str(row["CIF"],fmt="cif")
    z,uv,n,sg=NATIVE.structure2crystal_graph_rep(c)
    g=Graph(tuple(str(Element.from_Z(int(x))) for x in z),tuple(
        (int(u),int(v),*map(int,q)) for (u,v),q in zip(uv,n,strict=True)),sg)
    return c,g

def minus(a,b):
    x=bag(a); y=bag(b)
    assert not (y-x)
    return sorted((x-y).items())

def check(group):
    row,item,encoded=group
    name=row["Group_ID"]
    canon=parse(NATIVE,item["canonical"]["slices"])
    p20=parse(NATIVE,encoded["encoder_reference"])
    assert row["CIF_SHA256"]==textsha(row["CIF"])==item["source_cif_sha"]
    res=dict(group=name,split=row["Split"],cif_sha=row["CIF_SHA256"],cif_n=None,cif_edges=None,
             cif_to_encoder="ERROR",cif_to_canonical="ERROR",encoder_to_canonical="UNTESTED",sg_agrees=None,cif_error="")
    try:
        c,g=native_cif(row)
        res.update(cif_n=len(g.elements),cif_edges=len(g.edges),
            cif_to_encoder="MATCH" if maps(g,p20,1) else "DIFFERENT_CHART_OR_TOPOLOGY",
            cif_to_canonical="MATCH" if maps(g,canon,1) else "DIFFERENT_CHART_OR_TOPOLOGY",
            sg_agrees=g.space_group==canon.space_group)
    except Exception as e:
        res["cif_error"]=f"{type(e).__name__}: {e}"
    res["encoder_to_canonical"]="MATCH" if maps(p20,canon,1) else "DIFFERENT_CHART_OR_TOPOLOGY"
    archive=[dict(group=name,split=row["Split"],view=item["canonical"]["id"],status="CANONICAL_PROBE",
        elements=canon.elements,edges=canon.edges,space_group=canon.space_group,body=item["canonical"]["slices"],
        material_system=row["Crystal_System"],eform=float(row["Formation_Energy_eV_per_atom"]),
        bandgap=float(row["Band_Gap_eV"]) if row["Band_Gap_eV"] else None)]
    stats=[]
    for view in item["alternate"]:
        alt=parse(NATIVE,view["slices"])
        can_to_alt=maps(canon,alt)
        status="UNIQUE" if len(can_to_alt)==1 else "AMBIGUOUS" if can_to_alt else "NO_SAME_CHART_WITNESS"
        rec=dict(group=name,split=row["Split"],view=view["id"],status=status,slices_sha=textsha(view["slices"]),
             nodes=len(alt.elements),edges=len(alt.edges),space_group_agrees=int(canon.space_group==alt.space_group),
             same_complete_bag=None,matched_events=0,progress_events=0,events_both_available=0,
             reversed_oriented_slots=None,reordered_slots=None,same_edge_multiplicity=None)
        more=dict(group=name,split=row["Split"],view=view["id"],status=status,body=view["slices"],
             elements=alt.elements,edges=alt.edges,space_group=alt.space_group,witnesses=can_to_alt)
        if status=="UNIQUE":
            node=can_to_alt[0]
            alt_to_can=np.argsort(node).tolist()
            mapped=transport(alt.edges,alt_to_can)
            assert bag(mapped)==bag(canon.edges)
            slots=align_slots(canon.edges,alt.edges,node)
            rec.update(same_complete_bag=1,same_edge_multiplicity=1,
                       reversed_oriented_slots=sum(s==-1 for _,s in slots),
                       reordered_slots=sum(i!=j for i,(j,_) in enumerate(slots)))
            align=[]
            for k in (2,8,16):
                if min(len(mapped),len(canon.edges))<k:
                    continue
                a,b=map(bag,(canon.edges[:k],mapped[:k]))
                progress=lambda s:(len(canon.elements),k,len({j for z in s for j in z[:2]}),sum(w for z,w in s.items() if z[2:]!=(0,0,0)))
                counts=progress(a)==progress(b)
                valid=a==b
                rec["events_both_available"]+=1
                rec["progress_events"]+=int(counts)
                rec["matched_events"]+=int(valid)
                future_a,future_b=map(lambda t:Counter(dict(t)),(minus(canon.edges,canon.edges[:k]),minus(mapped,mapped[:k])))
                joint=sum((future_a&future_b).values())/sum((future_a|future_b).values()) if future_a|future_b else 1.
                assert valid==(future_a==future_b) and (not valid or joint==1.)
                align.append(dict(k=k,same_progress=counts,same_committed=valid,remaining_exact=future_a==future_b,
                                  remaining_jaccard=joint))
            more.update(alt_to_canonical=alt_to_can,edge_slot_map=slots,events=align,canonical_relation_multiset=record(mapped))
        stats.append(rec)
        archive.append(more)
    return res,stats,archive

def fixtures(rows):
    rng=np.random.default_rng(530042)
    specific=sorted(rows,key=lambda r:textsha("fixture"+r["Group_ID"]))[:36]
    examples=[]
    matcher=StructureMatcher(ltol=.2,stol=.3,angle_tol=5)
    for row in specific:
        c=Structure.from_str(row["CIF"],fmt="cif")
        sg=NATIVE.structure2structure_graph(c)
        g=Graph(tuple(str(n.specie) for n in c),tuple((int(u),int(v),*map(int,n)) for u,v,n in sg.graph.edges(data="to_jimage")))
        if not g.edges:
            raise RuntimeError("fixture empty")
        A=c.lattice.matrix.T
        F=np.asarray(c.frac_coords)
        node=rng.permutation(len(g.elements))
        m=len(g.edges)
        labels=("node","edge_order","reverse_subset","reverse_all","basis","switch","combined")
        for kind in labels:
            use_node=node if kind in ("node","combined") else np.arange(len(g.elements))
            order=rng.permutation(m) if kind in ("edge_order","combined") else np.arange(m)
            flips=rng.integers(0,2,size=m) if kind in ("reverse_subset","combined") else np.full(m,kind=="reverse_all")
            U=np.array([[1,1,0],[0,1,1],[0,0,1]]) if kind in ("basis","combined") else np.eye(3,dtype=int)
            shifts=rng.integers(-2,3,size=F.shape) if kind in ("switch","combined") else np.zeros_like(F,dtype=int)
            if kind in ("basis","combined") and len(examples)%2:
                U=U[:,[1,0,2]]
            change,inv=chart_transform(g,use_node,U,shifts,order,flips)
            got=pullback_slots(change,use_node,order,flips)
            assert g.elements==got.elements and len(g.edges)==len(got.edges)
            assert canonical_chart(g)==canonical_chart(got),(row["Group_ID"],kind)
            At=A@U
            Ft=np.asarray([(inv@x)+k for x,k in zip(F,shifts,strict=True)])[np.argsort(use_node)]
            residual=0.
            for idx,e,j in zip(order,change.edges,flips,strict=True):
                a,b,*n=g.edges[idx]
                u,v,*t=e
                left=A@(F[b]-F[a]+n)
                right=At@(Ft[v]-Ft[u]+t)
                residual=max(residual,float(np.max(np.abs(left-(-right if j else right)))))
            assert residual<=1e-9
            # Distances and signed edge displacements are compared even if a fitter
            # cannot match a deliberately heavily wrapped CIF.
            ct=Structure(At.T,change.elements,Ft,to_unit_cell=True)
            x=np.argsort(use_node)
            dist=float(np.max(np.abs(c.distance_matrix-ct.distance_matrix[np.ix_(use_node,use_node)])))
            assert dist<=1e-9
            eq=bool(matcher.fit(c,ct) and matcher.fit(ct,c)) if kind=="combined" else None
            examples.append(dict(group=row["Group_ID"],case=kind,U=U.tolist(),node_map=use_node.tolist(),shift=shifts.tolist(),
                order=order.tolist(),flips=list(map(bool,flips)),max_displacement_error=residual,max_distance_error=dist,matcher=eq,
                changed_outside_ternary=sum(any(abs(x)>1 for x in e[2:]) for e in change.edges)))
    initial=Graph(("Na",),((0,0,1,0,0),(0,0,0,1,0),(0,0,0,0,1)))
    neg=Graph(("Na",),((0,0,2,0,0),(0,0,0,1,0),(0,0,0,0,1)))
    assert canonical_chart(initial)!=canonical_chart(neg)
    a=parse(NATIVE,"Na Cl 0 1 +oo 0 1 ooo")
    b=parse(NATIVE,"Na Cl 1 0 -oo 0 1 ooo")
    q=parse(NATIVE,"Na Cl 1 0 +oo 0 1 ooo")
    assert bag(a.edges)==bag(b.edges)!=bag(q.edges)
    dump(DATA/"chart_fixtures.json",dict(cases=examples,nonunimodular_negative="PASS",strategy4_edge_sign_negative="PASS"))

def main():
    t=time.monotonic()
    p29=load(P29/"data/view_lock.json")
    for q,h in p29["artifact_sha"].items():
        assert digest(P29/"data"/q)==h
    p20_seal={f:h for h,f in (l.split("  ",1) for l in (P20/"SHA256SUMS").read_text().splitlines())}
    used=[P29/"data"/q for q in ("view_lock.json",*p29["artifact_sha"],"all_geometry_pair_flags.csv")]
    used+=[MAN,P27/"data_manifest/A_train.csv",P27/"data_manifest/A_val.csv"]
    for p in (P20/"data/encoding.jsonl",P20/"data/reconstruction_pilot.jsonl.gz",P20/"data/reconstruction_remaining.jsonl.gz"):
        rel=str(p.relative_to(P20))
        dd={key.removeprefix("./").removeprefix(str(P20)+"/"):val for key,val in p20_seal.items()}
        assert digest(p)==dd[rel],rel
        used.append(p)
    p26_seal={f:h for h,f in (l.split("  ",1) for l in (P26/"SHA256SUMS").read_text().splitlines())}
    for p,h in p26_seal.items():
        if p.endswith("P26_dataset_A_manifest.csv"):
            assert digest(MAN)==h
    src_all=csvrows(MAN)
    src={r["Group_ID"]:r for r in src_all if r["Split"] in ("train","val")}
    enc={r["group"]:r for r in readlines(P20/"data/encoding.jsonl")}
    assert len(src)==len(enc)==2141 and src.keys()==enc.keys()
    historical={}
    for scope in ("pilot","remaining"):
        for r in readlines(P20/"data"/f"reconstruction_{scope}.jsonl.gz"):
            historical[r["group"]]=r
    assert historical.keys()==enc.keys()
    raw=csvrows(P29/"data/view_reconciliation.csv")
    manifest={(r["group"],int(r["view_id"])):r for r in raw}
    all_original=[]
    for g,r in historical.items():
        source={v["view_id"]:v for v in r["views"]}
        for ev in enc[g]["views"]:
            ident=(g,ev["view_id"])
            hv=source[ident[1]]
            rr=manifest[ident]
            assert ev["slices"]==rr["view_slices"] and rr["historical_reconstruction_status"]==hv["status"]
            all_original.append(dict(group=g,view=ident[1],split=rr["split"],historic_status=hv["status"],
              historic_source_match=hv["match_source"],p29_bidirectional_source_match=rr["bidirectional_source_match"],
              p29_same_group_geometry=rr["same_group_geometry_certified"],p29_exclusion=rr["exclusion"],
              text_sha=textsha(ev["slices"])))
    table(DATA/"historical_view_manifest.csv",all_original)
    references=[]
    for split,name in (("train","train_views.json"),("val","validation_views.json")):
        eligible=load(P29/"data"/name)
        expected={r["Group_ID"] for r in csvrows(P27/"data_manifest"/f"A_{split}.csv")}
        assert {r["group"] for r in eligible}==expected
        for r in eligible:
            g=r["group"]
            for s in r["alternate"]:
                q=manifest[g,s["id"]]
                assert q["bidirectional_source_match"]=="MATCH" and q["same_group_geometry_certified"]=="True"
            references.append((src[g],r,enc[g]))
    assert all(not r["alternate"] for s,r,e in references if s["Group_ID"] in {"cif_0308","cif_1081","cif_1478"})
    view=[]; cif=[]; counts=Counter()
    with writer(DATA/"graphs_and_witnesses.jsonl.gz") as out, ProcessPoolExecutor(max_workers=8,initializer=initialize) as pool:
        for i,(c,vs,archive) in enumerate(pool.map(check,references,chunksize=6),1):
            cif.append(c);view.extend(vs)
            counts[c["split"]]+=1
            for row in archive:
                write(out,row)
            if i%350==0:
                print("checked crystal groups",i,flush=True)
    table(REPORT/"P53_equivalence_statistics.csv",view)
    table(DATA/"cif_input_manifest.csv",cif)
    initialize()
    fixtures([r for r,_,_ in references])
    dump(DATA/"input_sha256.json",{str(p.relative_to(ROOT)):digest(p) for p in used})
    got=Counter((x["split"],x["status"]) for x in view)
    stats=dict(corpus=dict(counts),by_view=[dict(split=s,status=k,n=v) for (s,k),v in sorted(got.items())],
      aligned_views=sum(x["matched_events"]>0 for x in view),strict_events=sum(x["matched_events"] for x in view),
      progress_events=sum(x["progress_events"] for x in view),available_events=sum(x["events_both_available"] for x in view),
      cif_status=dict(Counter(c["cif_to_canonical"] for c in cif)),cif_encoder_status=dict(Counter(c["cif_to_encoder"] for c in cif)),
      encoder_canonical_status=dict(Counter(c["encoder_to_canonical"] for c in cif)),seconds=time.monotonic()-t)
    dump(DATA/"graph_audit.json",stats)
    print(stats,flush=True)

if __name__=="__main__":
    main()
