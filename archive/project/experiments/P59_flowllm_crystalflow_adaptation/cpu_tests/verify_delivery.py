"""Reconcile frozen receipts and publish the P59 evidence tables."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import re
import statistics

ROOT=Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT/name).read_text())


def sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda:src.read(1024*1024),b""):
            digest.update(block)
    return digest.hexdigest()


def table(path,fields,rows):
    with (ROOT/path).open("w",newline="",encoding="utf-8") as target:
        writer=csv.writer(target)
        writer.writerow(fields)
        writer.writerows(rows)


def audit_pairs():
    rows=read("data_audit/stage2_results_v2.json")
    original=read("data_audit/stage2_results.json")
    cohort=read("data_audit/cohort.json")
    keys=[x["Group_ID"] for x in rows]
    assert len(keys)==len(set(keys))==61
    assert keys==[x["Group_ID"] for x in original]
    incoming={x["Group_ID"]:x for x in cohort["selection"]}
    assert set(incoming)==set(keys) and not any(x["Split"]=="test" for x in rows)
    for x in rows:
        entry=incoming[x["Group_ID"]]
        assert all(x[k]==entry[k] for k in ("CIF_SHA256","Composition","Split","Crystal_System","node_count"))
    histogram=Counter(x["state"] for x in rows)
    assert histogram==Counter(STRICT_PAIR=39,STAGE2_TOPOLOGY_CHANGED=19,REF_MAPPING_NOT_CERTIFIED=2,STAGE2_FAIL=1)
    recovered=[a["Group_ID"] for a,b in zip(rows,original) if a!=b]
    assert len(recovered)==2
    assert set(read("data_audit/stage2_readout_recovery_v2.json"))==set(recovered)
    strict=[x for x in rows if x["strict_pair"]]
    assert Counter(x["Split"] for x in rows)=={"train":42,"val":19}
    assert Counter(x["Split"] for x in strict)=={"train":28,"val":11}
    assert sum(x["stage2_ok"] for x in rows)==60
    assert sum(x["atom_mapping_complete"] for x in rows)==59
    assert sum(x["atom_mapping_complete"] and x["reference_node_permutation_count"]>1 for x in rows)==50
    assert sum(x["atom_mapping_complete"] and x["positive_basis_map_count"]>1 for x in rows)==52
    assert sum(bool(x.get("initial_topology_fixed_basis")) for x in rows)==41
    assert sum(bool(x.get("stage2_structural_match")) for x in rows)==50
    assert [x["Group_ID"] for x in strict if not x["path_reextracted_graph_at_all_five"]]==["cif_1879"]
    artifact=read("geometry_pairs/cif_1879/five_point_path.json")
    assert [p["periodic_topology_exact"] for p in artifact]==[True,False,False,False,True]
    assert [p["t"] for p in artifact]==[0,.25,.5,.75,1]
    strata=[]
    census=cohort["strata"]
    mapping={x["Group_ID"]:x for x in rows}
    systems=sorted({system for _,system,_,_ in census})
    for split in ("train","val"):
        for system in systems:
            for lo,hi in ((1,6),(7,12),(13,20)):
                group=[x for x in rows if x["Split"]==split and x["Crystal_System"]==system and lo<=x["node_count"]<=hi]
                totals=sum(c for s,g,n,c in census if s==split and g==system and lo<=n<=hi)
                strata.append((split,system,f"{lo}-{hi}",totals,len(group),sum(x["stage2_ok"] for x in group),
                               sum(x["atom_mapping_complete"] for x in group),sum(x["strict_pair"] for x in group)))
    table("data_audit/pair_strata.csv",("split","crystal_system","node_bin","population","audited",
         "stage2","reference_map","strict_pair"),strata)
    table("data_audit/pair_coverage_rows.csv",("group_id","source_id","formula","split","crystal_system","nodes",
           "stage2","reference_map","strict_pair","five_point_topology","status","case_folder"),
          [(x["Group_ID"],x["Source_Material_IDs"],x["Composition"],x["Split"],x["Crystal_System"],x["node_count"],
           x["stage2_ok"],x["atom_mapping_complete"],x["strict_pair"],x.get("path_reextracted_graph_at_all_five"),x["state"],
           ("geometry_pairs/recovery_readout_v2/" if x["Group_ID"] in recovered else "geometry_pairs/")+x["Group_ID"])
           for x in mapping.values()])
    return histogram,recovered


def audit_files():
    for name in ("PREREG_SHA256","COHORT_SHA256"):
        for line in (ROOT/"configs"/name).read_text().splitlines():
            h,p=line.split()
            assert sha(ROOT/p)==h,(name,p)
    with (ROOT/"data_audit/historical_inputs.csv").open(newline="") as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        asset=ROOT.parents[2]/r["path"]
        assert asset.stat().st_size==int(r["bytes"]) and sha(asset)==r["sha256"],str(asset)
    return Counter(r["historic_match"] for r in rows)


def verify_official():
    results=[]
    state=read("data_audit/official_math.json")
    assert state["status"]=="PASS"
    assert state["torus_ode_max_error"]<1e-9
    assert state["crystalflow_gram_roundtrip_error"]<1e-9
    for name,geometry in (("crystalflow_cpu_allowlist_v2","NaCl"),("crystalflow_cpu_author_validation","mp-505752")):
        state=read(f"data_audit/{name}.json")
        assert state["status"]=="PARTIALLY REPRODUCED" and state["strict_load"] and state["model_forward_count"]==100
        assert state["positive_volume_A3"]>0 and state["minimum_pair_distance_A"]>0
        assert sha(ROOT/f"geometry_pairs/CrystalFlow_official_CSP_{geometry}.cif")==state["cif_sha256"]
        if geometry!="NaCl":
            assert state["matches_author_reference"] is False
        results.append((geometry,state["cpu_sampling_s"]))
    st3=read("data_audit/stage3_results.json")
    assert len(st3)==7 and all(r["stage3_ok"] and r["bfgs_converged"] and r["structural_match"] for r in st3)
    assert sum(r["preserved_stage2_graph"] for r in st3)==6
    return results, statistics.median(r["seconds"] for r in st3)


def write_summary(b0_median):
    rows=[
        ("P26 CIF byte identity","VERIFIED",2379,2379,"metadata and file hashes","data_audit/cohort.json"),
        ("Native SLI2Cry Stage 2","COMPLETE WITH FAILURE",60,61,"true CPU Stage 2","data_audit/stage2_results_v2.json"),
        ("Reference voltage map","COMPLETE WITH CAPS",59,61,"reference certified","data_audit/stage2_results_v2.json"),
        ("Strict paired geometry","INSUFFICIENT",39,61,"train 28/42 and validation 11/19","data_audit/pair_strata.csv"),
        ("Stage 2 known-basis exact topology","MEASURED",41,60,"frozen node IDs and basis","data_audit/stage2_results_v2.json"),
        ("Stage 2 StructureMatcher","MEASURED",50,60,"bidirectional approximate geometry match","data_audit/stage2_results_v2.json"),
        ("Strict pair five-point topology","COUNTEREXAMPLE",38,39,"cif_1879 fails all three intermediate checks","geometry_pairs/cif_1879/five_point_path.json"),
        ("B0 native Stage 3","MEASURED",7,7,f"BFGS+bidirectional match; median {b0_median:.3f} CPU s","data_audit/stage3_results.json"),
        ("B0 preserved Stage 2 graph","MEASURED",6,7,"exact with fixed map and basis","data_audit/stage3_results.json"),
        ("First-party FlowMM","CODE VERIFIED",1,1,"official torus and solver definitions; full model blocked","data_audit/official_math.json"),
        ("FlowLLM end-to-end","BLOCKED",0,0,"unavailable verified checkpoint combination","reports/P59_flowllm_reproduction.md"),
        ("CrystalFlow author CSP","PARTIALLY REPRODUCED",2,2,"100 forwards per endpoint; reference row misses StructureMatcher","reports/P59_crystalflow_reproduction.md"),
        ("CPU math and interface","PASS",12,12,"numerical tests; no learned refinement model","logs/cpu_compat_and_math_retry.log"),
        ("GPU hours","CPU ONLY",0,0,"no CUDA context and no GPU workload","reports/P59_decision.md"),
        ("P60","STOP",0,0,"frozen topology/data/novelty gates","reports/P59_P60_execution_plan.md"),
    ]
    table("reports/P59_experiment_summary.csv",("stage","status","passed_or_used","denominator","interpretation","evidence_path"),rows)


if __name__=="__main__":
    statuses,recovered=audit_pairs()
    history=audit_files()
    official,b0=verify_official()
    write_summary(b0)
    expected=set(re.findall(r"reports/P59_[\w]+\.(?:md|csv)",(ROOT/"configs/user_protocol.md").read_text()))
    assert len(expected)==31
    assert expected=={p.relative_to(ROOT).as_posix() for p in (ROOT/"reports").iterdir()}
    result=dict(reports_expected=31,reports_found=len(expected),pair_status_counts=statuses,
                recovered_readouts=recovered,source_bytes_rechecked=history,official_CSP=official,b0_median_cpu_s=b0)
    (ROOT/"logs/integrity.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
