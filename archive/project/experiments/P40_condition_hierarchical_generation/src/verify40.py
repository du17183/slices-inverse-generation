"""CPU-only archive and identity verification; no model execution."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

here = Path(__file__).resolve().parents[1]
root = here.parents[1]
data = here / "data"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load(path):
    return json.loads(path.read_text())


for name in ("prereg_SHA256", "analysis_thresholds.sha256"):
    for line in (here / "config" / name).read_text().splitlines():
        digest, file = line.split(None, 1)
        assert sha(here / file.strip()) == digest, file

frozen = load(data / "frozen_inputs.json")
inputs = {**frozen["shas"], **{v["path"]: v["sha256"] for v in frozen["checkpoints"].values()}}
for file, digest in inputs.items():
    assert sha(root / file) == digest, file
commit = subprocess.check_output(["git", "-C", str(root / "repositories/SLICES-v4.0.2"), "rev-parse", "HEAD"],
                                 text=True).strip()
assert commit == "94ef8e079b69c37138159805e3c701b8df87a5d7"

teacher = load(data / "teacher_probe_receipt.json")
probe_count = 0
teacher_ids = []
for m in teacher:
    assert m["forward_calls"] == 64
    seen = set()
    for group in m["batches"]:
        path = here / group["path"]
        assert sha(path) == group["sha256"]
        probe_count += 1
        with np.load(path, allow_pickle=False) as archive:
            z, h = archive["logits"], archive["hidden"]
            lengths, target = archive["lengths"], archive["target_ids"]
            condition = archive["property_input"]
            assert z.shape[:2] == (8, 8) and z.shape[-1] == 183
            assert h.shape == (8, 8, 20, 13, 512)
            assert z.dtype == h.dtype == np.float32
            assert np.isfinite(h).all()
            assert np.array_equal(h[:, :, 9:18], np.broadcast_to(h[:1, :, 9:18], h[:, :, 9:18].shape))
            assert np.array_equal(condition[3], np.zeros(8))
            ids = [r["group"] for r in group["rows"]]
            mapping = [r["shuffled_group"] for r in group["rows"]]
            assert set(ids) == set(mapping) and all(a != b for a,b in zip(ids,mapping,strict=True))
            assert not seen.intersection(ids)
            seen.update(ids)
            assert np.allclose(condition[2], [condition[0,ids.index(g)] for g in mapping], atol=0, rtol=0)
            for i, (length, row) in enumerate(zip(lengths,group["rows"],strict=True)):
                assert length == row["seq_len"] == len(row["roles"])
                assert np.isfinite(z[:,i,:length]).all()
                assert np.all((0 <= target[i,:length]) & (target[i,:length] < 183))
    assert len(seen) == 64
    teacher_ids.append(seen)
assert teacher_ids[0] == teacher_ids[1] and probe_count == 16

req = load(data / "request_design.json")
assert len(req) == len({r["seed"] for r in req}) == 128
g = load(data / "generation_gpu_receipt.json")
stages = load(data / "reconstruction_receipt.json")["stages"]
assert not g["training"] and g["training_seed"]==42 and len(g["arms"]) == len(stages) == 12
outcome_ids = set()
n_reasonable = 0
for a,s in zip(g["arms"],stages,strict=True):
    raw_path = here / a["path"]
    assert sha(raw_path) == a["sha256"]
    raw, out = load(raw_path), load(here / s["outcome"])
    assert a["label"] == s["label"] and a["mode"] == s["mode"] and len(raw) == len(out) == 128
    lookup = {r["sample_id"]:r for r in out}
    for spec, row in zip(req,raw,strict=True):
        assert all(row[k] == spec[k] for k in ("index","request_id","seed","random_block","target_system"))
        assert row["target_label"] == a["label"] and row["mode"] == a["mode"]
        assert row["condition"]["formation_energy_per_atom"] == a["condition"]
        sample = row["sample_id"]
        assert sample not in outcome_ids
        outcome_ids.add(sample)
        x = lookup[sample]
        assert row["token_ids"] == x["token_ids"] and row["slices"] == x["slices"]
        if x["reasonable"]:
            n_reasonable += 1
            path = here / x["evidence_dir"] / x["structure_json"]
            assert path.is_file() and path.with_suffix(".cif").is_file(), sample
            assert np.isfinite(x["eform_proxy"])
with (data/"all_request_outcomes.csv").open() as stream:
    all_out = list(csv.DictReader(stream))
assert len(outcome_ids) == len(all_out) == 1536
assert outcome_ids == {r["sample_id"] for r in all_out}
assert n_reasonable == sum(r["reasonable"]=="True" for r in all_out) == 797
assert len(list((here/"reports").glob("P40_*"))) == 13
with (data/"ranked_candidates.csv").open() as stream:
    assert len(list(csv.DictReader(stream))) == 20
with (data/"literature_sources.tsv").open() as stream:
    assert len(list(csv.DictReader(stream,delimiter="\t"))) == 17
assert not load(data/"generation_response.json")["primary_structure_control"]
assert not load(data/"gpu_held.json")["exit"]
summary = {"immutable_inputs_reverified":len(inputs),"frozen_config_sha_checks":3,
           "teacher_npz_files":probe_count,"teacher_network_forwards":128,"validation_groups_per_checkpoint":64,
           "generated_network_forwards":sum(b["physical_forwards"] for a in g["arms"] for b in a["batches"]),
           "paired_requests_per_cell":128,"generated_requests":len(all_out),"reasonable_structures":n_reasonable,
           "reports":13,"literature_entries":17,"ranked_candidates":20,"status":"PASS"}
(data/"archive_verification.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary))
