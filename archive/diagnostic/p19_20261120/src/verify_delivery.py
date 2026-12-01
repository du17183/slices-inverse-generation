"""Validate complete decisions and prove retained raw identities and periodic certificates."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path

from p19_common import OUT,ROOT,graph_of,gkeys,sha,save
from periodic_relation import IDENTITY,check_witness
from periodic_graph_validator import parse_text
from perturb_assets import aligned_graph
from analyze_perturbation import estimate


def read(name):
    return json.loads((OUT/(name+".json")).read_text())


def rows(name):
    with (OUT/(name+".csv")).open() as f:
        return list(csv.DictReader(f))


def main():
    data={}
    with gzip.open(OUT/"orbit_dataset.jsonl.gz","rt") as f:
        for r in map(json.loads,f):
            data[r["structure_id"]]=r
    assert len(data)==2379 and sum(x["status"]=="PASS" for x in data.values())==2379
    assert sum(x["complete_view"] for x in data.values())==2378
    match=read("orbit_mapping_examples")
    bare=read("orbit_witness_log")
    witnessed=0
    for colored,key in ((True,"site_colored"),(False,"bare")):
        for row in bare[key]:
            if row["status"]=="EQUIVALENT":
                a,b=(graph_of(data[row[v]],colored) for v in ("a","b"))
                w=row["witness"]
                assert check_witness(a,b,w["mapping"],w["basis"],w["gauge"])
                witnessed+=1
    assets=read("perturbation_manifest")
    assert len(assets)==304 and len({r["unit"] for r in assets})==304
    for r in assets:
        assert sha(r["asset"])==r["structure_sha"]
        info=r.get("source_graph_gauge")
        if info is not None:
            a,b=parse_text(r["text"]),aligned_graph(r)
            w=[[-k for k in q] for q in info["offsets"]]
            assert info["status"]=="PROVEN" and check_witness(a,b,list(range(len(w))),IDENTITY,w)
            assert info["max_edge_residual"]<2e-6
    first_dir=OUT/"B_attempt_001_unaligned"
    final_status=read("B_stage_receipt")
    if first_dir.is_dir():
        first={(r["unit"],r["structure_sha"]) for r in json.loads((first_dir/"perturbation_manifest.json").read_text())}
        assert first=={(r["unit"],r["structure_sha"]) for r in assets}
        first_status=json.loads((first_dir/"B_stage_receipt.json").read_text())
        assert first_status["planned"]==final_status["planned"]
        assert first_status["completed"]==final_status["completed"]
    raw_count=expected_count=0
    for row in assets:
        path=OUT/"perturb_units"/(row["unit"]+".jsonl.gz")
        if not path.is_file():
            failed=OUT/"perturb_units"/(row["unit"]+".failure.json")
            assert json.loads(failed.read_text())["status"]=="FAIL_BASE"
            expected_count+=100
            continue
        with gzip.open(path,"rt") as f:
            h=json.loads(f.readline())
            assert h["identity"]["unit"]==row["unit"]
            assert h["metrics_include_target_mapping"]==(row["stage"]!="S2")
            statuses=[]
            for rec in map(json.loads,f):
                mask=int(rec["valid_reps"])
                assert len(rec["failures"])==20-mask.bit_count()
                for _,_,bit in rec["edges"]:
                    assert int(bit).bit_length()<=220
                raw_count+=mask.bit_count()
                expected_count+=20
                statuses.append(rec["scale_index"])
            assert statuses==list(range(6 if row.get("symmetry_ops") else 5))
    assert raw_count==final_status["completed"] and expected_count==final_status["planned"]
    assert final_status["native_parity"]==198
    for r in rows("edge_confidence_robustness"):
        if r["stage"]=="S2":
            assert not r["auroc"]
    main=[r for r in rows("edge_confidence_robustness") if r["stage"]=="S0" and r["subset"]=="generated" and
          r["mode"]=="iid_joint" and r["scale_A"]=="0.01" and r["auprc"]]
    prevalence=[(r["cluster"],int(r["n_positive"])/int(r["n_edges"])) for r in main]
    ap_diff=[(r["cluster"],float(r["auprc"])-p) for r,(_,p) in zip(main,prevalence,strict=True)]
    outcomes=read("perturbation_analysis_summary")
    assert not outcomes["admitted"] and not read("orbit_identifiability_summary")["admitted"]
    diagnostic=dict(prevalence=estimate(prevalence),ap_minus_prevalence=estimate(ap_diff),part_of_registration=False)
    file=OUT/"supplementary_calibration_diagnostic.json"
    if file.is_file():
        assert json.loads(file.read_text())==diagnostic
    else:
        save(file,diagnostic)
    assert all((ROOT/"logs"/f"{key}_exit.txt").read_text().strip()=="0" for key in ("A_dataset","A_compare","B"))
    print(f"PASS {len(data)} CIF identities, {witnessed} graph certificates, {len(assets)} stage units, "
          f"{raw_count}/{expected_count} perturbations, preserved invalid rows and final no-go.")


if __name__=="__main__":
    main()
