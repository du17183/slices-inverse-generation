"""Release gate for P97 output completeness, pairing, resources and provenance."""
from collections import Counter
import csv
import re
from pathlib import Path

from common97 import *

REPORTS=("condition_input_admission","training_label_support","protocol","generation_results",
         "multitarget_control_analysis","condition_swap_results","structure_property_tradeoff","proxy_disagreement",
         "inference_and_evaluation_cost","three_seed_analysis","final_decision")
TABLES=dict(experiment_summary=48,per_target_results=16,per_seed_results=12,condition_response=24,
            condition_swap=168,structure_results=48,proxy_results=144,training_label_support=4,
            pairwise_target_overlap=144,paired_contrasts=180)


def csvr(path):
    csv.field_size_limit(8_000_000)
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def main():
    for name in ("formal_requests","inputs","gpu_runner_v2","condition_swap_roster","user_protocol"):
        verify(M/(name+".sha256"))
    verify(P[96]/"SHA256SUMS",P[96])
    assert read(M/"admission.json")["status"]=="PASS"
    assert read(M/"gpu_generation_summary.json")["exit_codes"]==[0,0]
    assert read(M/"gpu_generation_summary_failed_001.json")["exit_codes"]==[1,1]
    stages=("reconstruction_done","ALIGNN_done","P0_done","matching_done","condition_swap_done")
    for n in stages:
        assert read(M/(n+".json"))["status"]=="PASS"
    all_rows=csvr(T/"P97_request_index.csv")
    assert len(all_rows)==9600 and len({r["sample_id"] for r in all_rows})==9600
    groups=Counter((r["seed"],r["arm"],r["target"]) for r in all_rows)
    assert len(groups)==48 and set(groups.values())=={200}
    paired={}
    cases=set()
    for r in all_rows:
        p=(r["seed"],r["target"],r["index"])
        identity=(r["rng"],r["system"],r["request_id"])
        assert paired.setdefault(p,identity)==identity
        if p not in cases:
            cases.add(p)
        if r["status"]!="UNIQUE_CIF":
            assert not r["ALIGNN"] and not r["P0"] and not r["cif"]
        else:
            assert len(r["cif_sha256"])==len(r["structure_sha256"])==64
    assert len(cases)==2400
    for seed in SEEDS:
        references=[read(M/f"requests_{seed}_T{i+1}.json") for i in range(4)]
        for r in zip(*references,strict=True):
            assert len({(x["rng"], x["target_system"], x["paired_request"]) for x in r})==1
    for name,u in TABLES.items():
        assert len(csvr(R/f"P97_{name}.csv"))==u,name
    for name in REPORTS:
        x=R/f"P97_{name}.md"
        body=x.read_text()
        for link in re.findall(r"\]\(([^()]+)\)",body):
            location=re.sub(r":\d+$","",link)
            assert (x.parent/location).exists(),(x,location)
    answers=(R/"P97_final_decision.md").read_text()
    assert re.findall(r"^(\d+)\. ",answers,re.M)==list(map(str,range(1,21)))
    cost=read(M/"resource_ledger.json")
    assert 0<cost["gpu_hours"]<=4 and cost["training_runs"]==cost["DFT_runs"]==0
    for lane in cost["leases"]:
        assert lane["uuid"]==CARDS[lane["card"]] and lane["host"]=="compute-2"
        assert "query_error" not in lane["after"] and str(lane["pid"]) not in {
            s.split(",")[1].strip() for s in lane["after"].get("compute_apps","").splitlines() if "," in s}
    dump(M/"verification.json",dict(status="PASS",requests=9600,paired_design_cells=48,science_reports=len(REPORTS),seed_pairs=len(paired),
         frozen_p96_manifest_sha=sha(P[96]/"SHA256SUMS"),all_gpu_leases_accounted=True))
    print("P97 release verification PASS",flush=True)


if __name__=="__main__":
    main()
