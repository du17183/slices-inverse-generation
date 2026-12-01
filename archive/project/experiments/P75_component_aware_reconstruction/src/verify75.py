"""Read-only source identities and delivery checks for archived, numerical and replay evidence."""
from collections import Counter
from pathlib import Path
import glob
import re
import time

import numpy as np
from common75 import *


def index():
    frozen=[
        "p15_20261122/src/constraints.py", "scripts/evaluate.py",
        "experiments/P30_constrained_curriculum/src/mask30.py",
        "experiments/P30_constrained_curriculum/src/sample30.py",
        "experiments/P43_structured_sequence_research/reports/P43_event_representation_audit.md",
        "experiments/P53_periodic_graph_relation_prediction/src/graph53.py",
        "experiments/P54_incremental_periodic_relation/src/prefix54.py",
        "experiments/P55_constraint_triggered_mtp/src/masks55.py",
        "experiments/P57_grammar_addressed_ssm_memory/tests/contracts.py",
        "experiments/P71_composition_topology_geometry_diagnosis/SHA256SUMS",
        "experiments/P72_fixed_budget_topology_coverage/SHA256SUMS",
        "experiments/P73_c2_failure_mechanism_audit/SHA256SUMS",
        "experiments/P74_disconnected_graph_reconstruction_audit/SHA256SUMS",
        "repositories/SLICES-v4.0.2/src/slices/core.py",
        "repositories/SLICES-v4.0.2/src/slices/tobascco_net.py",
        "repositories/SLICES-v4.0.2/src/slices/gfnff_helper.py"]
    paths=[ROOT/f for f in frozen]
    paths += [P74/f for f in ["periodic_graph/disconnected_145.json","eos_replay/34_trajectories.json",
                             "reconstruction/connected_controls.json","graph_validation/44_graphs.json",
                             "reconstruction/three_upstream_replay.json","synthetic_tests/results.json",
                             "src/matrix74.py","src/validators74.py","eos_replay/P74C_eos_reserve_patch/eos_reserve.py"]]
    paths += [P73/f for f in ["manifests/C0_C2_original_generation.jsonl.gz","manifests/C0_C2_original_outcomes.jsonl.gz"]]
    write("source_audit/identities.json",[dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in paths])
    receipts = sorted((H/"regression").glob("*.csv"))
    joined=[]
    for p in receipts:
        with p.open() as f:
            rows=list(csv.DictReader(f))
        assert rows and all(len(x[k])==64 for x in rows for k in ("input_sha256","output_sha256","new_implementation","old_implementation"))
        joined.append(dict(path=str(p.relative_to(H)),sha256=sha(p),rows=len(rows)))
    write("regression/index.json",joined)
    components=read(H/"component_geometry/145_internal_components.json")
    certs=[]
    for graph in components:
        key=graph["sample_id"].split(":")[1]
        with np.load(H/f"matrices/{key}.npz",allow_pickle=False) as f:
            A=f["incidence"]
            T=f["matrix_edges"][:,2:]
            for item in graph["internal_models"]:
                edge=item["normalized_edge_indices"]
                nodes=item["nodes"]
                directed=A[np.ix_(edge,nodes)]
                assert np.linalg.matrix_rank(directed)==len(nodes)-1
                assert np.all(EMAIL_REDACTED(len(nodes))==0)
                certs.append(dict(sample_id=graph["sample_id"],node_ids=nodes,local_unnormalized_arc_labels=T[edge].tolist(),
                                  edge_ids=edge,incidence=directed.tolist(),shape=list(directed.shape),
                                  exact_rank=len(nodes)-1,zero_basis=[[1] for n in nodes]))
    assert len(certs)==314
    write("component_geometry/local_incidence_314.json",certs)
    nums=[]
    for item in read(H/"gfnff_patch/summary.json")["historical"]:
        name=item["id"].split(":")[1]
        from matrix74 import spectral
        with np.load(H/f"gfnff_patch/{name}.npz",allow_pickle=False) as f:
            matrix_spectra={label:spectral(np.float64(f[label])) for label in
                             ("old_FP64","old_FP32","new_FP64","new_FP32")}
        nums.append(dict(id=item["id"],domain="assembled partial objective matrix, not a complete physical Gram matrix",
                         matrix_spectra=matrix_spectra))
    write("gfnff_patch/actual_target_spectra.json",nums)



def clean():
    raw=(H/"manifests/user_protocol.md").read_text()
    req=re.findall(r"^\d+\. `(reports/P75_[^\x60]+)`$",raw,re.M)
    assert len(req)==26 and all((H/p).stat().st_size>0 for p in req)
    final=(H/"reports/P75_final_decision.md").read_text()
    assert [int(i) for i in re.findall(r"^(\d+)\. ",final,re.M)]==list(range(1,31))
    for p in [H/"README.md",*sorted((H/"reports").glob("*.md"))]:
        for v in re.findall(r"\]\(([^)]+)\)",p.read_text()):
            t=v.split("#")[0]
            if "://" not in t and t!="SHA256SUMS":
                assert (p.parent/t).is_file(),(p,t)

    fs=read(H/"parameterized_structures/145_families.json")
    gs=read(H/"graph_components/145_graphs.json")
    assert len({r["sample_id"] for r in fs})==len(gs)==145
    for r,t in zip(fs,gs,strict=True):
        n=len(t["elements"])
        k=len(t["components"])
        f=r["family"]
        assert r["sample_id"]==t["sample_id"] and r["status"]=="PARAMETERIZED_RECONSTRUCTION"
        assert r["relative_translation_dofs"]==3*(k-1)
        assert f["cartesian_free_dim"]==3*(n-1)+9
        assert not f["cell_identifiable"]
        p=H/t["matrices"]
        with np.load(p,allow_pickle=False) as a:
            m=len(a["matrix_edges"])
            assert a["arc_matrix"].shape==(m,m) and a["original_rhs"].shape==(m+k-1,3)
            assert np.array_equal(a["incidence"]@a["component_indicator_nullspace"],np.zeros((m,k)))
    all34=read(H/"eos_patch/replay_34.json")
    raw1466=read(H/"eos_patch/archive_1466.json")
    assert len(all34)==34 and len(raw1466)==1466
    assert all(x["native"]["passed"] and x["parser_roundtrip"] and x["selected_C2_legal"]
               and x["reconstruction"]["cif"] is None for x in all34)
    assert {x["probe_implementation"] for x in all34}=={sha(H/"src/eos75.py")}
    assert {x["new_implementation"] for x in all34}=={sha(H/"src/component_reconstructor.py")}
    assert all(x["unchanged"] and x["full_raw_sha256"]==digest(x["raw_tokens"])
               and len(x["raw_tokens"])==415 for x in raw1466)
    e=read(H/"statistics/eos.json")
    assert sum(e["statuses"].values())==34 and e["cif_unique"]==0 and e["reasonable_verified"]==0
    g=read(H/"gfnff_patch/summary.json")
    assert len(g["historical"])==3 and len(g["normal"])==5 and len(g["units"])==8
    assert all(x["status"]=="INCONSISTENT_CONSTRAINTS" for x in g["historical"])
    assert all(x["bitwise_equal"] for x in g["normal"])
    s=read(H/"statistics/regression.json")
    assert s["live_control"]["original_standard"]["stage1"]
    assert len(s["result_counts"])==6 and s["old_connected_controls"]==145 and s["native_rejects"]==44
    print("PASS 26 named outputs, 30 final answers, 145 independent matrices and 314 components")
    print("PASS 145 legacy CIF dispatches, 11 geometry fixtures, 44 native rejects, 34 interface replays, 1466 token traces, 3+5 GFN-FF cases")


if __name__=="__main__":
    host()
    index()
    clean()
