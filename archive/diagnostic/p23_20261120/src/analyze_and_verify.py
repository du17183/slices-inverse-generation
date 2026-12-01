"""Finalize and verify the independent-qualitative and paired CPU experiments."""
from collections import Counter,defaultdict
from itertools import combinations
import json
import math

import numpy as np
from pymatgen.core import Structure

from certify import validate
from p21_common import direct_graph,graph_from_edges
from p23_common import P20,OUT,manifest,read,rows,save,sha,store,verified,jdump
from periodic_relation import relation

ARMS=("U0","U1","U2","U3","U4")


def flatten(records):
    return [{k:jdump(v) if isinstance(v,(list,dict,tuple)) else v for k,v in q.items()} for q in records]


def verify_independent():
    samples=rows(OUT/"calibration_dataset.csv")
    counts=Counter(x["subset"] for x in samples)
    assert counts=={"calibration":112,"validation":28,"heldout":20}
    for key in ("element_set","isolation_bucket","source_sha","id"):
        assert len({x[key] for x in samples})==len(samples)
    locks=read(OUT/"calibration_model_identity.json")
    assert set(locks["source_ids"])=={x["id"] for x in samples if x["subset"]=="calibration"}
    assert locks["interval_sha"]==sha(OUT/"calibrated_intervals.csv")
    for q in samples:
        assert sha(OUT/q["source_CIF"])==q["source_sha"]
        assert sha(OUT/q["encoding_asset"])==q["site_geometry_sha"]
    total=0
    for path in sorted((OUT/"positive_witnesses").glob("*.json")):
        q=read(path)
        g=graph_from_edges(q["species"],q["source_graph"])
        assert relation(g,direct_graph(Structure.from_file(path.with_suffix(".cif"))),
                        budget=3500,seconds=2.)[0]=="EQUIVALENT"
        total+=1
    bound=0
    for path in sorted((OUT/"conflict_certificates").glob("*.json")):
        q=read(path)
        s=Structure.from_dict(q["anchor"])
        edges=[(i,j,tuple(n),lo,hi) for i,j,n,lo,hi in q["edge_order"]]
        for c in q["proofs"]:
            i,j,n=c["pair"]
            c["pair"]=(i,j,tuple(n))
            if c.get("path"):
                c["path"]=[(k,u,v,tuple(t)) for k,u,v,t in c["path"]]
            validate(c,s,edges,q["collision_ratio"])
            bound+=1
    strata=[]
    for scope,file in (("validation","certificate_validation.csv"),("heldout","heldout_test.csv")):
        data=rows(OUT/file)
        geo={q["id"]:q for q in samples if q["subset"]==scope}
        for a in ("C0","C1","C2","C3","C4"):
            composite=defaultdict(list)
            for q in data:
                if q["strategy"]!=a:
                    continue
                for elem,count in json.loads(geo[q["id"]]["composition"]):
                    composite["element",elem].append(q)
                composite["system",geo[q["id"]]["crystal_system"]].append(q)
            for (kind,label),rr in composite.items():
                c=Counter(q["status"] for q in rr)
                strata.append(dict(split=scope,what=kind,label=label,strategy=a,n=len(rr),
                     **{x:c.get(x,0) for x in ("FOUND","UNKNOWN","BOUNDED_CONFLICT","DEGENERATE")}))
    store(OUT/"positive_validation_strata.csv",strata)
    return {"independent_CIF":counts,"reencoded_C4_witnesses":total,"rechecked_conflicts":bound}


def verify_B():
    data=read(OUT/"B_updates.json")
    rows_=rows(OUT/"threshold_update_trace.csv")
    assert len(data)==200 and len(rows_)==1200
    key=lambda q:(q["id"],q["start"],q["arm"])
    d={key(q):q for q in data}
    assert len(d)==200 and Counter(key(r) for r in rows_)=={k:6 for k in d}
    by_key=defaultdict(list)
    for q in rows_:
        assert int(q["evals"])==8 and int(q["native_calls"])==1
        by_key[key(q)].append(q)
        if q["status"]=="ACCEPT_NATIVE_PARETO":
            assert q["lost_targets"]=="0" and int(q["false_delta"])<=0 and q["geometry_gate_reason"]==""
            assert float(q["delta_E_gate"])<=.05 and float(q["delta_F_gate"])<=.25
    for q in data:
        assert q["status"]=="OK" and q["actual_goal_calls"]==48 and q["native_calls"]==7
        assert sha(OUT/q["endpoint"])==q["endpoint_sha"] and sha(OUT/q["cif"])==q["cif_sha"]
        s=Structure.from_dict(read(OUT/q["endpoint"]))
        assert np.isfinite(s.frac_coords).all() and q["min_distance_A"] is not None and s.volume>0
    keep=[]
    graph=[]
    quality=[]
    specs_graph=("id","start","arm","subset","relation","recall","precision","F1","periodic_rank",
          "periodic_index","components","covered_sites","original_graph_edge_coverage","recovered_target_n",
          "false_n","shared_nonedge_universe","nonedge_rate","certificate")
    specs_geom=("id","start","arm","subset","sg","crystal_system","target_crystal","compatible_control_sg",
        "min_distance_A","contact_count","severe","volume_A3","lattice_relative_diff","final_quality_pass",
        "physical_status","OAML_status","OAMS_MaxF_eV_A","OAML_energy_eV_atom","maxF_delta_initial","energy_delta_initial",
        "endpoint","endpoint_sha","cif","cif_sha","budget_fit_proposals_converged")
    specs=("id","start","arm","subset","accepted","rejected","native_calls","proposed_rounds","actual_goal_calls",
           "actual_geom_iterations","wall_s","preflight_seconds","n_mlip_candidate_calls",
           "termination","passed_native_recon","final_quality_pass")
    for q in data:
        graph.append({k:q.get(k) for k in specs_graph})
        quality.append({k:q.get(k) for k in specs_geom})
        keep.append({**{k:q.get(k) for k in specs},
                     "reason_counts":jdump(Counter(r["status"] for r in by_key[key(q)]))})
    store(OUT/"update_acceptance.csv",flatten(keep))
    store(OUT/"graph_recovery.csv",flatten(graph))
    store(OUT/"geometry_quality.csv",flatten(quality))
    summary={}
    for start in ("R3","original","S0"):
        summary[start]={}
        for arm in ARMS:
            subset=[x for x in data if x["start"]==start and x["arm"]==arm]
            scopes=[r for r in rows_ if r["start"]==start and r["arm"]==arm]
            summary[start][arm]=dict(n=len(subset),full=sum(x["relation"]=="EQUIVALENT" for x in subset),
               checks=sum(x["native_calls"] for x in subset),goal_evaluations=sum(x["actual_goal_calls"] for x in subset),
               geometry_iterations=sum(x["actual_geom_iterations"] for x in subset),
               controls_sg=sum(x.get("compatible_control_sg") is True for x in subset),
               quality_pass=sum(x["final_quality_pass"] for x in subset),native_accepted=sum(x["accepted"] for x in subset)
               if arm in ("U3","U4") else None,
               candidate_mlip_calls=sum(x["n_mlip_candidate_calls"] for x in subset),
               physical_status=Counter(x["physical_status"] for x in subset),
               trace_reasons=Counter(x["status"] for x in scopes),
               **{k:float(np.mean([x[k] for x in subset])) for k in (
                   "nonedge_rate","min_distance_A","recall","precision","F1","wall_s")})
    assert all(summary[start][a]["full"]==0 for start in ("R3","S0") for a in ARMS)
    assert all(summary["original"][a]["full"]==20 for a in ("U3","U4"))
    assert sum(q["actual_goal_calls"] for q in data)==9600
    save(OUT/"B_summary.json",summary)
    return dict(geometry_endpoints=len(data),candidate_traces=len(rows_),native_check_count=1400,goal_evaluations=9600)


def verify_C():
    result=read(OUT/"C_summary.json")
    all_=rows(OUT/"routing_efficiency.csv")
    assert len(all_)==120 and len({r["id"] for r in all_})==120
    clusters=defaultdict(list)
    confounded=[]
    for q in all_:
        if q["status_initial"]=="DEGENERATE":
            continue
        assert sha(OUT/q["V0_fixed_geometry"])==q["V0_fixed_geometry_sha"]
        cl=manifest()[q["id"]+"-S0"]["cluster"]
        a,b=float(q["V0_fixed_actual_s"]),float(q["V1_actual_s"])
        clusters[cl].append((a,b))
        if q["status_initial"]=="BOUNDED_CONFLICT":
            assert q["V0_witness_inside_conflict"]=="False"
            if q["V0_fixed_graph"]=="True":
                confounded.append(q["id"])
    table=np.array([np.sum(v,axis=0) for v in clusters.values()])
    rng=np.random.default_rng(230260)
    boot=[]
    for _ in range(10):
        values=table[rng.integers(len(table),size=(1000,len(table)))].sum(axis=1)
        boot.extend(1-values[:,1]/values[:,0])
    lower,upper=np.quantile(boot,[.025,.975])
    summary=dict(observed_relative_timing_gain=1-result["V1_actual_s"]/result["V0_fixed_actual_s"],
                 cluster_count=len(clusters),sample_bootstrap_95=[lower,upper],rng=230260,resamples=10000,
                 domain_false_stops_against_V0_fixed=0,graph_only_recoveries_skipped=confounded,
                 statistical_scope="CASE_RESAMPLING_OF_SINGLE_TIMED_RUN_NOT_HOST_REPEATABILITY")
    save(OUT/"routing_timing_diagnostics.json",summary)
    return summary


def main():
    a=verify_independent()
    b=verify_B()
    c=verify_C()
    v=dict(A=a,B=b,C=c)
    save(OUT/"delivery_verification.json",v)
    print(jdump(v))


if __name__=="__main__":
    main()
