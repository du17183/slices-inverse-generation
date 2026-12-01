"""Independent certificate recheck and finite-lift positive controls."""
from collections import Counter
import csv
import json

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from periodic_graph_validator import edge_key
from periodic_relation import relation,check_witness
from objective import Calibration,nominal
import recover as p21_recover
from p21_common import degree,graph_from_edges,direct_graph,neighbors,manifest,slot_keys,vectors
from p22_data import OUT,calibration,geometry,read,rows,save,sha
from certify import detect,validate


def check_toys():
    s=Structure(np.eye(3)*12,["C","C","C"],[[.1,.1,.1],[.2,.1,.1],[.3,.1,.1]])
    edges=[(0,1,(0,0,0),.6,1.25),(1,2,(0,0,0),.6,1.25),(0,2,(0,0,0),3.,4.)]
    conflicts=detect(s,edges,.70)
    assert any(c["kind"]=="LIFT_TRIANGLE" for c in conflicts)
    for c in conflicts:
        validate(c,s,edges,.70)
    winding=[(0,1,(0,0,0),.6,1.25),(0,1,(1,0,0),.6,1.25)]
    conflicts=detect(s,winding,.70)
    assert any(c["kind"]=="LIFT_PERIODIC_CLOSURE" for c in conflicts)
    for c in conflicts:
        validate(c,s,winding,.70)


def original_diagnostic(cid):
    s=geometry(cid,"original")
    a=SpacegroupAnalyzer(s,symprec=.01,angle_tolerance=5)
    b=SpacegroupAnalyzer(s,symprec=.05,angle_tolerance=5)
    g=direct_graph(s)
    cal=Calibration(*p21_recover.COMMON,omit=cid)
    o=list(slot_keys(g))
    bands=cal.estimate(g.symbols,degree(g),o)
    r=nominal(g.symbols)
    ds=np.linalg.norm(vectors(o,s.frac_coords,s.lattice.matrix),axis=1)
    collision=[]
    for (i,j,img),dist in neighbors(s,max(.5,2*max(r)*cal.collision_ratio)).items():
        cutoff=max(.5,cal.collision_ratio*(r[i]+r[j]))
        if dist<cutoff-.02:
            collision.append(dict(i=i,j=j,img=img,distance_A=dist,required_A=cutoff-.02,
                                  species=[g.symbols[i],g.symbols[j]]))
    return dict(id=cid,econ_native=True,space_group_001=int(a.get_space_group_number()),
         space_group_005=int(b.get_space_group_number()),reconstructed_crystal_system=a.get_crystal_system(),
         target_system=manifest()[cid+"-original"]["target_system"],volume_per_atom=s.volume/len(s),
         min_contact_A=min(neighbors(s,10.).values()),collision=collision,
         bounds_violations=[dict(edge=e,distance_A=d,bound_A=b[:2]) for e,d,b in zip(o,ds,bands,strict=True)
                            if not b[0]-.02<=d<=b[1]+.02])


def main():
    check_toys()
    calibration()
    p=rows(OUT/"feasibility_status.csv")
    assert len(p)==140
    audited=0
    witnesses=0
    for q in p:
        if q["status"]=="BOUNDED_CONFLICT":
            d=read(OUT/q["proof_path"])
            edges=[(i,j,tuple(n),lo,hi) for i,j,n,lo,hi in d["edge_order"]]
            s=Structure.from_dict(d["anchor"])
            for c in d["proofs"]:
                i,j,n=c["pair"]
                c["pair"]=(i,j,tuple(n))
                c["path"]=[(k,u,v,tuple(t)) for k,u,v,t in c["path"]] if "path" in c else []
                validate(c,s,edges,d["collision_ratio"])
                audited+=1
        elif q["status"]=="FOUND":
            e=read(OUT/q["witness"])
            source=graph_from_edges(e["species"],e["source_graph"])
            pred=graph_from_edges(e["species"],e["extracted_graph"])
            witness=e["paired_certificate"]
            assert check_witness(source,pred,witness["mapping"],witness["basis"],witness["gauge"])
            cif=OUT/q["cif"]
            assert sha(cif)==q["cif_sha"]
            assert relation(source,direct_graph(Structure.from_file(cif)),budget=3500,seconds=2.)[0]=="EQUIVALENT"
            witnesses+=1
    unresolved=[original_diagnostic(q["id"]) for q in p if q["domain"]=="REAL_CIF_POSITIVE" and q["status"]=="UNKNOWN"]
    save(OUT/"positive_control_unknown_diagnostics.json",unresolved)
    assert audited==sum(read(OUT/"B_summary.json")["proofs"].values())
    assert witnesses==sum(q["status"]=="FOUND" for q in p)
    a=read(OUT/"A_summary.json")
    with (OUT/"local_neighbor_candidates.csv").open("rb") as f:
        lines=0
        while b:=f.read(1024*1024):
            lines+=b.count(b"\n")
    assert lines==a["all_rows"]+1
    c=read(OUT/"pilot_C_results.json")
    if read(OUT/"C_gate.json")["pass"]:
        c+=read(OUT/"scale_C_results.json")
    assert len(c)==len({(q["candidate_id"],q["arm"]) for q in c})
    for q in c:
        assert q["status"]=="OK"
        assert sha(OUT/q["structure_path"])==q["structure_sha"] and sha(OUT/q["cif"])==q["cif_sha"]
        if q["arm"] in ("N2","N3","N4","N5"):
            assert len(q["optimizer_rounds"])==6 and q["evals"]<=240 and q["nit"]<=150
    result=dict(checked_conflicts=audited,reencoded_found_cifs=witnesses,n_finite_lift_regression=2,
                archive_cases=len(p),candidate_rows=a["all_rows"],C_endpoints=len(c),
                positive_unknowns=unresolved)
    save(OUT/"verification.json",result)
    print(result)


def post_c():
    original={(q["id"],q["domain"]):q for q in rows(OUT/"feasibility_status.csv")}
    post=rows(OUT/"feasibility_status_post_C.csv")
    assert len(post)==len(original)
    changed=[]
    for q in post:
        base=original[q["id"],q["domain"]]
        if q["status"]==base["status"]:
            continue
        assert base["status"]=="UNKNOWN" and q["status"]=="FOUND"
        p=OUT/q["cif"]
        assert sha(p)==q["cif_sha"]
        e=read(OUT/q["witness"])
        g=graph_from_edges(e["species"],e["source_graph"])
        pred=graph_from_edges(e["species"],e["extracted_graph"])
        w=e["paired_certificate"]
        assert check_witness(g,pred,w["mapping"],w["basis"],w["gauge"])
        assert relation(g,direct_graph(Structure.from_file(p)))[0]=="EQUIVALENT"
        microscope=Structure.from_dict(e["structure"])
        assert abs(microscope.volume-Structure.from_file(p).volume)<=1e-6
        changed.append(q["id"])
    assert len(changed)==read(OUT/"C_summary.json")["after_C_more_found"]
    repeated=0
    path_count=0
    for path in (OUT/"conflict_certificates").glob("*.json"):
        for c in read(path)["proofs"]:
            if "path" not in c:
                continue
            path_count+=1
            offset=(0,0,0)
            visited={(c["path_start"],offset)}
            for _,u,v,n in c["path"]:
                offset=tuple(x+y for x,y in zip(offset,n,strict=True))
                state=(v,offset)
                repeated+=int(state in visited)
                visited.add(state)
    assert repeated==0
    print(dict(readback_C_added=changed,paths_with_simple_lift=path_count))

if __name__=="__main__":
    import sys
    if "--post-c" in sys.argv[1:]:
        post_c()
    else:
        main()
