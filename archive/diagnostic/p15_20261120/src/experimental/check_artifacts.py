"""Seal and reconcile both archived and P1.5 experimental identities."""
import csv
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parents[2]
result=HERE/"results/p15"
archive=HERE.parent
original_hash = {}
for line in (archive/"FILES_SHA256SUMS").read_text().splitlines():
    sha,name=line.split("  ",1)
    original_hash[name]=sha
inputs=("results/baseline/generated_candidates.jsonl",
        "results/baseline/graph_audit/generation_diagnostics.json",
        "results/baseline/graph_audit/native_gate_equivalence.csv",
        "results/baseline/decode_all/decode_progress.jsonl",
        "results/baseline/reference_controls/manifest.json",
        "results/baseline/formal_train/model/eform_bandgap.pt")
for n in inputs:
    sha=hashlib.sha256()
    with (archive/n).open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):
            sha.update(block)
    assert sha.hexdigest()==original_hash[n], n
with (result/"checker_reconciliation.csv").open() as f:
    records=list(csv.DictReader(f))
assert len(records)==1000 and len({r["candidate_id"] for r in records})==1000
assert sum(r["official_graph_valid"]=="True" for r in records)==376
assert sum(r["audited_graph_valid"]=="True" for r in records)==374
with (result/"checker_unit_tests.csv").open() as f:
    controls=list(csv.DictReader(f))
assert len(controls)==20 and all(r["audited_graph_valid"]=="True" for r in controls)
split=json.loads((HERE/"configs/split_manifest_v2.json").read_text())
assigned={}
for g in split["groups"]:
    for i in g["group_members"]:
        assert i not in assigned
        assigned[i]=g["split"]
assert len(assigned)==2383 and len(split["groups"])==2379 and len(split["vocab"])==183
assert all(assigned[i]==assigned[j] for i,j in split["matching_structure_pairs"])
print("PASS archived hashes, 1000 row reconciliation, CIF controls and no known structural group crosses the split")
