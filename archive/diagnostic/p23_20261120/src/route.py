"""Recompute the C4 dispatch at S0 and time the same bounded native continuation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import time
import warnings

import numpy as np
from pymatgen.core import Structure

import calibrate_certificates as cal
from certify import detect,validate,witness
from native_updates import proposal
from objective import Energy,read_terms
from p21_common import direct_graph,gkeys
from p22_data import arm_data,calibration,cohort
from p23_common import OUT,P20,manifest,read,rows,sha,verified,save,store,jdump
from periodic_relation import relation


def recursive_tuple(v):
    return tuple(recursive_tuple(x) for x in v) if isinstance(v,list) else v


def rebuild_model():
    p=OUT/"calibrated_intervals.csv"
    lock=read(OUT/"calibration_model_identity.json")
    assert sha(p)==lock["interval_sha"]
    found={}
    for q in rows(p):
        if q["strategy"]=="C4":
            k=q["level"],recursive_tuple(json.loads(q["key"]))
            found[k]=(float(q["lower_ratio"]),float(q["upper_ratio"]),q["level"],int(q["cifs"]),int(q["edges"]))
    cal.MODELS["C4"]=found,lock["collision_ratio"]


def matched_fit(s,g,es,terms,bands,ratio):
    obj=Energy(s.species,es,terms,bands,ratio)
    x0=s.frac_coords
    x=x0
    started=time.perf_counter()
    vals=[]
    for _ in range(6):
        x,q=proposal(x,x0,s.lattice.matrix,g,obj,None,None,"U0")
        vals.append(q)
    return Structure(s.lattice,s.species,x),time.perf_counter()-started,sum(q["evals"] for q in vals)


def exact(s,g):
    return relation(g,direct_graph(s))[0]=="EQUIVALENT"


def one(cid):
    s,_,g,es,bundle,_,_=arm_data(cid)
    terms=read_terms(bundle) if bundle else None
    label=manifest()[cid+"-S0"]
    st=time.perf_counter()
    bands,ratio=cal.get_bands("C4",g,es)
    assert all(x is not None for x in bands)
    w=witness(s,s,g,es,bands,ratio,label["target_system"])
    proofs=[]
    if not w:
        edge=[(*e,b[0],b[1]) for e,b in zip(es,bands,strict=True)]
        proofs=detect(s,edge,ratio)
        # Include validation overhead in measured certificate CPU gate.
        for p in proofs:
            validate(p,s,edge,ratio)
    dispatch="FOUND" if w else "BOUNDED_CONFLICT" if proofs else "UNKNOWN"
    cert_wall=time.perf_counter()-st
    finish,solver_wall,n_calls=matched_fit(s,g,es,terms,bands,ratio)
    ft=time.perf_counter()
    final=witness(finish,s,g,es,bands,ratio,label["target_system"])
    fit_graph=bool(final) or exact(finish,g)
    eval_wall=time.perf_counter()-ft
    if dispatch=="BOUNDED_CONFLICT" and final:
        raise ValueError("certificate refuted by routed same-domain solver")
    kept=dispatch=="FOUND"
    go=dispatch=="UNKNOWN"
    v1=kept or (go and bool(final))
    v1_graph=kept or (go and fit_graph)
    return dict(id=cid,subset=label["subset"],status_initial=dispatch,local_proofs=len(proofs),
        certificate_s=cert_wall,solver_s=solver_wall,terminal_validation_s=eval_wall,
        V0_fixed_solver_calls=n_calls,V1_solver_calls=n_calls if go else 0,V0_fixed_solver_runs=1,V1_solver_runs=int(go),
        V0_fixed_actual_s=solver_wall+eval_wall,V1_actual_s=cert_wall+((solver_wall+eval_wall) if go else 0.),
        V0_fixed_witness=bool(final),V1_witness=bool(v1),V0_fixed_graph=bool(fit_graph),V1_graph=bool(v1_graph),
        V0_witness_inside_conflict=False,V1_decision_correct_domain=True,
        endpoint_fixed_json=finish.as_dict())


def main():
    warnings.filterwarnings("ignore")
    assert read(OUT/"A_summary.json")["heldout_gate"]
    rebuild_model()
    calibration()
    ids,_,_,_=cohort()
    archived=rows(verified(P20,"results/p20/periodic_edge_mapping.csv"))
    old_graph={r["candidate_id"]:r["graph_relation"] for r in archived
               if r["stage"]=="S1" and r["comparison"] in ("SOURCE_TO_FIXED_STAGE","ALL")}
    assert len(old_graph)==120
    with ProcessPoolExecutor(max_workers=8) as pool:
        data=list(pool.map(one,ids,chunksize=2))
    fixed=OUT/"routing_geometries"
    fixed.mkdir()
    for q in data:
        p=fixed/(q["id"]+"_V0-fixed.json")
        save(p,q.pop("endpoint_fixed_json"))
        q.update(V0_archived_SLI2Cry_S1_graph=old_graph[q["id"]],V0_fixed_geometry=str(p.relative_to(OUT)),
                 V0_fixed_geometry_sha=sha(p),V0_archived_wall="UNAVAILABLE_MATCHED_DEFINITION")
    for cid,g in old_graph.items():
        if cid not in ids:
            q=manifest()[cid+"-S0"]
            data.append(dict(id=cid,subset=q["subset"],status_initial="DEGENERATE",
                 V0_archived_SLI2Cry_S1_graph=g,V0_archived_wall="UNAVAILABLE_MATCHED_DEFINITION",
                 V1_solver_runs=0,V1_solver_calls=0,V1_action="SEPARATE_TECHNICAL_CASE"))
    assert len(data)==120
    store(OUT/"routing_efficiency.csv",data)
    ok=[q for q in data if q["status_initial"]!="DEGENERATE"]
    stat={k:sum(q[k] for q in ok) for k in ("V0_fixed_actual_s","V1_actual_s","certificate_s","V0_fixed_solver_calls",
        "V1_solver_calls","V0_fixed_solver_runs","V1_solver_runs","V0_fixed_witness","V1_witness","V0_fixed_graph","V1_graph")}
    stat.update(n=120,eligible=len(ok),states=Counter(q["status_initial"] for q in data),
                history_archived_S1_graph_matches=sum(q["V0_archived_SLI2Cry_S1_graph"]=="EQUIVALENT" for q in data),
                route_scope="FIXED_C4_DOMAIN_OFFLINE_COMPUTE",cost_unit="SUM_OF_CPU_WORKER_WALL_TIMES",
                net_saving=stat["V1_actual_s"]<stat["V0_fixed_actual_s"] and stat["V1_witness"]>=stat["V0_fixed_witness"])
    save(OUT/"C_summary.json",stat)
    print(jdump(stat))


if __name__=="__main__":
    main()
