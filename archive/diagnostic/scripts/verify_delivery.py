"""Check row and identity completeness, independently of model evaluation."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

p=Path(__file__).resolve().parents[1]
b=p/"results/baseline"
raw=json.loads((b/"generated_candidates.json").read_text())
raw_line=[json.loads(line) for line in (b/"generated_candidates.jsonl").read_text().splitlines()]
assert raw==raw_line
ids=[r["candidate_id"] for r in raw]
assert len(ids)==len(set(ids))==1000
assert set(Counter(r["seed"] for r in raw).values())=={20}
assert len({r["seed"] for r in raw})==50
assert set(Counter((r["target_eform"],r["target_bandgap"]) for r in raw).values())=={200}
with (b/"generated_candidates.csv").open() as file:
    assert ids==[r["candidate_id"] for r in csv.DictReader(file)]
pilot=set(json.loads((b/"graph_audit/pilot_manifest.json").read_text()))
pilot_outputs=[json.loads(line) for line in (b/"decode_pilot/decode_progress.jsonl").read_text().splitlines()]
assert len(pilot)==100 and pilot=={r["candidate_id"] for r in pilot_outputs}
rs=[json.loads(line) for line in (b/"decode_all/decode_progress.jsonl").read_text().splitlines()]
idx={r["candidate_id"]:r for r in rs}
assert len(rs)==len(idx)==1000 and idx.keys()==set(ids)
for row in pilot_outputs:
    assert idx[row["candidate_id"]]==row
for r in rs:
    if r["decode_status"]=="FULL_STRUCTURE_RETURNED":
        assert len(r["structures"])==3 and all(Path(path).stat().st_size for path in r["structures"])
    if r["decode_status"]=="FAILED":
        assert r["failure_stage"] and r["traceback"]
with (b/"decode_results.csv").open() as file:
    assert [r["candidate_id"] for r in csv.DictReader(file)]==ids
with (b/"graph_audit/native_gate_equivalence.csv").open() as file:
    equivalent={r["candidate_id"]:r for r in csv.DictReader(file)}
    assert equivalent.keys()==set(ids) and all(r["differ"]=="False" for r in equivalent.values())
bandgap = [json.loads(line) for line in (b/"bandgap_proxy/predictions.jsonl").read_text().splitlines()]
assert len(bandgap) == 1032
gen = {r["candidate_id"]:r for r in bandgap if r["scope"] == "generated_endpoint"}
assert gen.keys() == idx.keys()
for cid, row in gen.items():
    assert (row["status"] == "PASS") == (idx[cid]["decode_status"] == "FULL_STRUCTURE_RETURNED")
weights=b/"formal_train/model/eform_bandgap.pt"
digest = hashlib.sha256()
with weights.open("rb") as model:
    for block in iter(lambda: model.read(2**20), b""):
        digest.update(block)
assert digest.hexdigest() == "b531efb0f3299df92dca3eab3334b8a5d5f65046b58a588de33b97cd6d476599"
print(json.dumps({"status":"PASS","raw_candidates":len(ids),"pilot":len(pilot),
                  "decodes":dict(Counter(r["decode_status"] for r in rs)),
                  "pilot_reuse_exact":True,"bandgap_rows":len(bandgap),"native_gate_mismatches":0,
                  "checkpoint_identity_verified":True,"actual_cif_paths_verified":sum(len(r.get("structures",[])) for r in rs)},indent=2))
