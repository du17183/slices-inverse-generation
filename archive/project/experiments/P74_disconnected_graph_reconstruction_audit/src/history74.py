"""Recover all 145 cases, their source-derived matrices and matched controls."""
from collections import Counter
from pathlib import Path
import re
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from slices.core import SLICES
from common74 import *
from graph53 import basis_rank, forest_cycles
from matrix74 import analyse, data


def original_inputs():
    rows={r["sample_id"]:r for r in read(P73/"failure_funnel/request_records.json") if r["arm"]=="C2"}
    gen={r["sample_id"]:r for r in stream(P73/"manifests/C0_C2_original_generation.jsonl.gz") if r["arm"]=="C2"}
    outcomes={r["sample_id"]:r for r in stream(P73/"manifests/C0_C2_original_outcomes.jsonl.gz") if r["arm"]=="C2"}
    assert len(rows)==len(gen)==len(outcomes)==1500
    return rows,gen,outcomes


def assets():
    input_paths=[CORE,NET,P53/"src/graph53.py",ROOT/"p15_20261122/src/constraints.py",
                 E/"P30_constrained_curriculum/src/mask30.py",
                 E/"P43_structured_sequence_research/reports/P43_event_representation_audit.md",
                 E/"P54_incremental_periodic_relation/src/prefix54.py", E/"P55_constraint_triggered_mtp/src/masks55.py",
                 E/"P57_grammar_addressed_ssm_memory/tests/contracts.py",
                 E/"P70_structural_diversity_root_cause/SHA256SUMS",
                 P71/"SHA256SUMS",P72/"SHA256SUMS",P73/"SHA256SUMS",
                 P71/"manifests/input_lock.json",P73/"failure_funnel/request_records.json",
                 P73/"failure_funnel/native_checker_rejects.csv",P73/"failure_funnel/failure_logs.jsonl.gz",
                 P73/"feasibility_verifier/per_failed_request.json",
                 P73/"manifests/C0_C2_original_generation.jsonl.gz",
                 P73/"manifests/C0_C2_original_outcomes.jsonl.gz",
                 P73/"prefix_replay/C2_states.jsonl.gz", ROOT/"scripts/evaluate.py"]
    write("source_audit/source_identities.json",[ident(x) for x in input_paths])


def feature(parser,r):
    raw,es,el,_=data(parser,r["slices"])
    return dict(nodes=len(el),edges=len(es),element_set=set(el),
                axis=np.count_nonzero(es[:,2:],axis=0),rank=basis_rank(forest_cycles(len(el),es)))


def assign_controls(parser, hist, rows, gen, outcomes):
    controls=sorted(k for k,r in rows.items() if r["first_failure"]=="PASS" and r["graph_components"]==1)
    f1={r["sample_id"]:dict(nodes=r["nodes"],edges=r["edges"],element_set=set(r["elements"]),
                           axis=np.array(r["axis_support"]),rank=r["pooled_voltage_rank"]) for r in hist}
    f0={k:feature(parser,outcomes[k]) for k in controls}
    def score(u,v):
        jo=len(u["element_set"]&v["element_set"])/len(u["element_set"]|v["element_set"])
        return (4*abs(u["nodes"]-v["nodes"])+2*abs(u["edges"]-v["edges"])/10
                +2*(1-jo)+sum(abs(u["axis"]-v["axis"]))/30+15*(u["rank"]!=v["rank"]))
    cost=np.asarray([[score(f1[r["sample_id"]],f0[b]) for b in controls] for r in hist])
    is_,js=linear_sum_assignment(cost)
    assert len(is_)==145 and len(set(js))==145
    paired=[]
    for i,j in zip(is_,js):
        r=hist[i]
        a,b=r["sample_id"],controls[j]
        s=gen[b]
        receipt,mat=analyse(parser,outcomes[b]["slices"],s["rng_seed"]+s["candidate_id"])
        cf=Path(rows[b]["cif"])
        assert sha(cf)==rows[b]["cif_sha"] and receipt["matrix_components"]==1
        assert receipt["native"]["dot_failure"] is None
        dst=f"matrices/controls/{b.split(':')[1]}.npz"
        np.savez_compressed(H/dst,**mat)
        paired.append(dict(case=a,control=b,match_cost=float(cost[i,j]),
                    case_nodes=r["nodes"],control_nodes=receipt["nodes"],case_edges=r["edges"],
                    control_edges=receipt["edges"],case_rank=r["pooled_voltage_rank"],
                    control_rank=receipt["pooled_voltage_rank"],same_task=rows[a]["task"]==rows[b]["task"],
                    composition_jaccard=len(f1[a]["element_set"]&f0[b]["element_set"])/len(f1[a]["element_set"]|f0[b]["element_set"]),
                    case_axis=r["axis_support"],control_axis=f0[b]["axis"].tolist(),
                    case_cell_volume_A3=NA,
                    control_cell_volume_A3=outcomes[b]["volume_per_atom_A3"]*receipt["nodes"],
                    control_cif=str(cf),control_cif_sha=sha(cf),control_arc_rank=receipt["exact_arc_rank"],
                    control_anchor_nullity=receipt["anchor0_scalar_nullity"],
                    control_lift_components=receipt["lift_components"],control_matrices=dst,
                    control_receipt=receipt))
    csvout("reconstruction/connected_controls.csv",[ {k:v for k,v in r.items() if k!="control_receipt"} for r in paired])
    write("reconstruction/connected_controls.json",paired)
    return paired


def analyse_row(parser,sid,r,g,o):
    seed=g["rng_seed"]+g["candidate_id"]
    begin=time.perf_counter()
    out,mat=analyse(parser,o["slices"],seed)
    assert out["quotient_components"]==out["matrix_components"]==r["graph_components"]
    assert out["rank_deficit_vs_connected"]==out["quotient_components"]-1
    assert out["native"]["lattice_return"]==1
    assert "linearly independent cocycle basis" in out["native"]["warnings"]
    log=Path(r["worker_log"])
    logtext=log.read_text()
    assert "linearly independent cocycle basis" in logtext
    dims=re.search(r"shapes \((\d+),(\d+)\) and \((\d+),(\d+)\)",r["error"])
    group="MATRIX_EXCEPTION" if dims else "UPSTREAM_OTHER"
    history_shape=list(map(int,dims.groups())) if dims else None
    recomputed=[*out["native"]["left"],*out["native"]["right"]]
    if dims:assert history_shape==recomputed and out["native"]["dot_failure"]
    else:assert "math domain error" in logtext and "cannot unpack non-iterable NoneType" in r["error"]
    dest=f"matrices/disconnected/{g['request_id']}.npz"
    out.update(sample_id=sid,request_id=g["request_id"], group=g["request_group"], historical_group=group,
               original_slices=o["slices"],raw_token_ids=g["token_ids"],first_eos=g["first_eos"],
               original_generation=ident(Path(g["source"])),original_outcome=ident(Path(o["source"])),
               original_graph_accepted=o["native_graph_ok"],original_cif=NA,history_shape=history_shape,
               original_exception=r["error"],worker_log=ident(log),worker_log_text=logtext,matrices=dest,
               axis_support=np.count_nonzero(mat["voltage"],axis=0).tolist(), seconds=time.perf_counter()-begin)
    return out,mat


def main():
    host()
    started=time.perf_counter()
    rows,gen,outcomes=original_inputs()
    keys=sorted(sid for sid,r in rows.items() if r["S4"]=="PASS" and r["graph_components"]>1)
    assert len(keys)==145
    p=SLICES(relax_model="none")
    for k in [keys[0],next(k for k in keys if "cannot unpack" in rows[k]["error"])]:
        receipt,_=analyse_row(p,k,rows[k],gen[k],outcomes[k])
        print("benchmark",k,receipt["seconds"],receipt["native"]["left"],receipt["native"]["right"],flush=True)
    hist=[]
    for sub in ("disconnected","controls"):(H/"matrices"/sub).mkdir(exist_ok=True)
    for i,sid in enumerate(keys,1):
        receipt,mat=analyse_row(p,sid,rows[sid],gen[sid],outcomes[sid])
        np.savez_compressed(H/receipt["matrices"],**mat)
        hist.append(receipt)
        if i%30==0:print("matrix",i,"/145",round(time.perf_counter()-started,2),flush=True)
    write("periodic_graph/disconnected_145.json",hist)
    cols=["sample_id","request_id","historical_group","nodes","raw_edges","edges","elements","quotient_components",
          "matrix_components","lift_components","pooled_voltage_rank","exact_incidence_rank","exact_arc_rank",
          "rank_deficit_vs_connected","scalar_nullity","anchor0_scalar_nullity","cartesian_relative_dof",
          "original_exception","history_shape","matrices"]
    csvout("connectivity/disconnected_145.csv",[{x:r[x] for x in cols} for r in hist])
    write("nullspace/summaries_145.json",[{k:r[k] for k in ["sample_id","reference_nodes","rank_deficit_vs_connected",
          "scalar_nullity","anchor0_scalar_nullity","cartesian_relative_dof","spectra","endpoint_arc_residual","matrices"]} for r in hist])
    ctrl=assign_controls(p,hist,rows,gen,outcomes)
    assets()
    info=dict(cases=len(hist),historical_exceptions=Counter(r["historical_group"] for r in hist),
              lift=Counter(str(r["lift_components"]) for r in hist),
              quotient=Counter(str(r["quotient_components"]) for r in hist),
              component_ranks=Counter(v["rank"] for r in hist for v in r["voltage_groups"]),
              count_all_components_rank3=sum(all(v["rank"]==3 for v in r["voltage_groups"]) for r in hist),
              count_all_components_index1=sum(all(v["lift_components"]==1 for v in r["voltage_groups"]) for r in hist),
              controls=len(ctrl),mean_match_node_difference=np.mean([abs(r["case_nodes"]-r["control_nodes"]) for r in ctrl]),
              mean_match_edge_difference=np.mean([abs(r["case_edges"]-r["control_edges"]) for r in ctrl]),
              median_match_element_jaccard=np.median([r["composition_jaccard"] for r in ctrl]),
              controls_equal_rank=sum(r["case_rank"]==r["control_rank"] for r in ctrl),
              duration=time.perf_counter()-started)
    write("statistics/matrix_summary.json",info)
    print(info,flush=True)


if __name__=="__main__":main()
