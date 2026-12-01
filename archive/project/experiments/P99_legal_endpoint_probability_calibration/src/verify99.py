"""Verify P99 coverage, non-identifiability example, and artifact contracts."""
import ast
import csv
import gzip
import hashlib
import json
import math
import re
from pathlib import Path
from report99 import rows

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"reports"

admission=json.loads((ROOT/"manifests/admission.json").read_text())
assert admission["contractual_level"]=="LEVEL C" and admission["status"]=="BLOCKED_INSUFFICIENT_HISTORICAL_LOGITS"
assert not admission["stage2_calibration_run"] and not admission["stage3_alpha_selection_run"]
ledger=json.loads((ROOT/"manifests/runtime.json").read_text())
assert ledger["host"]=="compute-2" and all(ledger[k]==0 for k in
    ("gpu_hours","model_loads","model_forwards","synthesis","calibration_experiments"))
assert len([r for r in rows("offline_artifact_inventory") if r["kind"]=="endpoint_archive"])==15
assert len([r for r in rows("offline_artifact_inventory") if r["kind"]=="condition_swap_summary"])==12
slot_count=0
with gzip.open(ROOT/"manifests/endpoint_identity_mapping.csv.gz","rt",newline="") as f:
    for r in csv.DictReader(f):
        slot_count+=1
        legal=set(map(int,r["legal_endpoint_slots"].split(";")))
        seen=set(map(int,r["causal_declared_slots"].split(";")))
        node=int(r["target_node_ID"])
        assert legal==seen and seen<=set(range(20)) and node in legal
        assert r["target_in_C2"]=="1" and int(r["target_declaration_position"])<=int(r["token_position"])
assert slot_count==157078

all_rows=rows("legal_mass_results")
v=[r for r in all_rows if r["seed"]=="pooled" and r["stratum_type"]=="role" and r["stratum"]=="V"]
u=[r for r in all_rows if r["seed"]=="pooled" and r["stratum_type"]=="role" and r["stratum"]=="U"]
assert len(u)==len(v)==4
assert all(r["n_positions"]==r["n_M_identified"]=="15788" for r in v)
assert all(r["n_positions"]=="15788" and r["n_M_identified"]=="9074" and r["n_only_bounds"]=="6714" for r in u)
for arm,mean in (("MLE",99.247),("K2",98.688),("PRA-MLE",99.417),("PRA-K2",98.949)):
    r=next(x for x in v if x["arm"]==arm)
    assert round(float(r["M_mean"])*100,3)==mean,(arm,r["M_mean"])
for r in rows("endpoint_ranking_results"):
    if r["cohort"]=="P93" and r["stratum_type"]=="role" and r["arm"].startswith("PRA"):
        assert float(r["pointer_cond_true_nll_matched"])>float(r["vocab_cond_true_nll_matched"])
assert all(r["heldout_status"]==r["tuning_status"]=="NOT_RUN" and
           all(r[k]=="NOT AVAILABLE" for k in ("fixed_mass_top1","fixed_mass_topk","fixed_mass_MRR","fixed_mass_NLL"))
           for r in rows("alpha_sensitivity"))

def mix(p,b,g):
    return [(1-g)*x+g*y for x,y in zip(p,b,strict=True)]

# Analytic non-identifiability example, not an evaluation on historical alpha values.
p,q,b=[.4,.37,.23],[.4,.25,.35],[.2,.6,.2]
base_a,base_b=mix(p,b,.05),mix(q,b,.05)
assert math.isclose(base_a[0],base_b[0]) and base_a[0]==max(base_a) and base_b[0]==max(base_b)
cal_a,cal_b=mix(p,b,.25),mix(q,b,.25)
assert math.isclose(cal_a[0],cal_b[0]) and cal_a[0]<max(cal_a) and cal_b[0]==max(cal_b)
assert all(math.isclose(sum(s),1) for s in (base_a,base_b,cal_a,cal_b))
assert len(list(REPORT.glob("P99_*.md")))==13
assert len(list(REPORT.glob("P99_*.csv")))==11
assert len(re.findall(r"^\d+\. \*\*", (REPORT/"P99_final_decision.md").read_text(), flags=re.M))==20
for alternate,main in (("probability_by_distance","distance_stratification"),("probability_by_candidate_count","candidate_count_stratification")):
    assert (REPORT/f"P99_{alternate}.csv").read_bytes()==(REPORT/f"P99_{main}.csv").read_bytes()
for path in (ROOT/"src").glob("*.py"):
    ast.parse(path.read_text())
for path in [ROOT/"README.md",*REPORT.glob("*.md")]:
    for link in re.findall(r"\]\(([^)]*)\)",path.read_text()):
        if link.startswith("https://") or link=="SHA256SUMS":
            continue
        assert (path.parent/link.split(":")[0]).exists(),(path,link)
for line in (ROOT/"manifests/protocol.sha256").read_text().splitlines():
    h,name=line.split()
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h
print("PASS: compute-2 CPU audit, 15 endpoint archives, 12 P97 summary receipts, 157078 per-arm endpoint mappings, 13 reports, 11 CSVs and 20 answers")
print("PASS: identified supports and group counts, frozen protocol hashes, mathematical counterexample, no alpha selection or held-out calibration")
