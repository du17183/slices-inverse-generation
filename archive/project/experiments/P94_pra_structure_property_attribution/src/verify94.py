"""Verify the joined ledger and finish the P94 input and artifact manifests."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

from integrity import ARMS, EXP, HOME, SEEDS, SOURCES, dump, index, tracked, write_csv

MD=("data_integrity_audit","generation_funnel_analysis","structural_diversity_attribution",
    "pointer_mechanism_analysis","property_control_attribution","factorial_effects_reanalysis",
    "compute_cost_attribution","next_algorithm_recommendation","final_decision")
CSV_NAMES=("recomputed_per_request_results","structure_stratification","pointer_distance_results",
           "proxy_disagreement","failure_attribution")


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def report(name):
    return HOME/"reports"/f"P94_{name}.md"


def manifest_source():
    index()
    ledger={}
    for path in sorted((HOME/"manifests").glob("P94_*_inputs.csv")):
        for item in rows(path):
            k=item["path"]
            prior=ledger.setdefault(k,item)
            assert prior==item,(k,prior,item)
    sources=(
        EXP/"P65_evaluation_reliability_audit/src/p65.py",
        EXP/"P43_structured_sequence_research/scripts/event43.py",
        EXP/"P18_graph_attention_cpu/src/prefix_graph.py",
        EXP/"P30_constrained_curriculum/src/mask30.py",
        EXP/"baseline_eform_seed42/vocab.json",
        EXP.parent/"p15_20261122/src/constraints.py",
    )
    for p in sources:
        content=tracked(p)
        ledger.setdefault(str(p.resolve()),dict(path=str(p.resolve()),sha256=hashlib.sha256(content).hexdigest(),
                          frozen_parent_sha256="",parent_seal_verified=False))
    current_d=ledger[str(SOURCES[93]/"SHA256SUMS")]["sha256"]
    assert current_d=="bcad1dd2fc7c101933b06bf95dd8389f838546c11808e41ed81919e6fd6484f4"
    for seed in SEEDS:
        ident=json.loads(tracked(SOURCES[93]/"runs"/str(seed)/"manifests/input_identity.json"))
        original=EXP/"P81_supervised_data_scaling/manifests/D20000_rows.json"
        assert ledger[str(original)]["sha256"]==ident["D20000_sha256"]
    write_csv(HOME/"manifests/input_sha256.csv",[ledger[k] for k in sorted(ledger)])
    return len(ledger),sum(str(z["parent_seal_verified"])=="True" for z in ledger.values())


def check_links(paths):
    n=0
    for p in paths:
        for link in re.findall(r"\[[^\]]+\]\(([^)]+)\)",p.read_text()):
            if "://" in link: continue
            target=re.sub(r":\d+$","",link)
            assert (p.parent/target).exists(),(p,link)
            n+=1
    return n


def main():
    files=[report(k) for k in MD]
    assert all(p.stat().st_size>500 for p in files)
    tables={k:rows(HOME/"reports"/f"P94_{k}.csv") for k in CSV_NAMES}
    primary=tables["recomputed_per_request_results"]
    failure=tables["failure_attribution"]
    assert len(primary)==len(failure)==8100==len({r["id"] for r in primary})
    assert {r["id"] for r in primary}=={r["sample_id"] for r in failure}
    counts=Counter(r["edition"] for r in primary)
    assert counts=={"92":2100,"93":6000}
    assert len({(r["edition"],r["seed"],r["arm"],r["request"]) for r in primary})==8100
    assert all(r["reference_DFT_status"]=="NO_SAME_GENERATED_ENDPOINT_LABEL_IN_FROZEN_LEDGER" for r in primary)
    assert sum(r["status"]=="WATCHDOG_TIMEOUT" for r in primary if r["edition"]=="93")==1
    assert len(tables["pointer_distance_results"])==615 and len(tables["structure_stratification"])==429
    geo=json.loads((HOME/"manifests/structure_certificates.json").read_text())
    assert set(geo)=={"92/9201",*(f"93/{s}" for s in SEEDS)}
    assert len(re.findall(r"^\d+\. 【",report("final_decision").read_text(),flags=re.M))==20
    i,j=manifest_source()
    result_path=HOME/"manifests/verification.json"
    receipt=dict(status="PASS",generated_or_scored_online=False,gpu_hours=0,requests_by_experiment=dict(counts),
                 reports=len(MD),data_csv=len(CSV_NAMES),verified_inputs=i,frozen_parent_matches=j,
                 disposition="STOP",p95_admissions=0,formal_P93_watchdog_retained=1)
    dump(result_path,receipt)
    # Link integrity includes the archive paths created during this step.
    manifest=HOME/"SHA256SUMS"
    entries=[HOME/"README.md",*(p for folder in ("manifests","src","reports","logs") for p in (HOME/folder).rglob("*")
            if p.is_file() and p.suffix!=".partial" and "__pycache__" not in p.parts)]
    temp=manifest.with_suffix(".partial")
    with temp.open("w") as f:
        for p in sorted(entries):
            h=hashlib.sha256(p.read_bytes()).hexdigest()
            f.write(f"{h}  {p.relative_to(HOME)}\n")
    temp.replace(manifest)
    print("VERIFIED",receipt,"markdown links",check_links([*files,HOME/"README.md"]))
    print("SEALED",len(entries),"artifacts",hashlib.sha256(manifest.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
