"""Validate frozen inputs, exposure identities, and every saved end point."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import json
import subprocess

from io29 import DATA, HERE, PLAN, P26, P27, SEED, digest, dump, read, rows
from readout28 import decode_completion

RUN = HERE / "runs" / str(SEED)


def assert_locked(path, source):
    subprocess.run(["sha256sum", "--quiet", "-c", str(source)], cwd=path, check=True)


def jsonlines(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def main():
    for name in ("gpu_inputs", "pilot", "endpoint_analysis"):
        assert_locked(HERE, Path(f"config/{name}.sha256"))
    for path in (P26, P27):
        assert_locked(path, Path("SHA256SUMS"))
    for path, sha in read(DATA / "view_lock.json")["artifact_sha"].items():
        assert digest(DATA / path) == sha
    for t in read(DATA / "cpu_contract.json")["historical_weights"]:
        assert digest(HERE.parent.parent / t["path"]) == t["sha"]

    train, val = read(DATA / "train_views.json"), read(DATA / "validation_views.json")
    train_ids = {r["group"] for r in train}
    valid_ids = {r["group"] for r in val}
    source = rows(P26 / "reports/P26_dataset_A_manifest.csv")
    assert {r["Group_ID"] for r in source if r["Split"] == "val"} == valid_ids
    assert train_ids <= {r["Group_ID"] for r in source if r["Split"] == "train"}
    assert train_ids.isdisjoint(valid_ids)
    permitted = {r["group"]: {v["id"]:v["slices"] for v in (r["canonical"], *r["alternate"])}
                 for r in train}
    receipt = {}
    batch_profiles = {}
    for arm in ("A0", "A1", "A2", "A3", "G0", "G1"):
        f = RUN / arm
        info = read(f / "train.json")
        exposure = jsonlines(f / "view_exposure.jsonl")
        updates = jsonlines(f / "updates.jsonl")
        counts = Counter((r["epoch"], r["group"]) for r in exposure)
        assert len(counts) == len(train) * PLAN["train_epochs"] and set(counts.values()) == {1}
        tokens = 0
        null_examples = 0
        null_tokens = 0
        per_update = Counter()
        for r in exposure:
            amount = len(permitted[r["group"]][r["view"]].split()) + 1
            tokens += amount
            null_examples += int(r["null"])
            null_tokens += amount * int(r["null"])
            per_update[r["update"]] += amount
        assert all(u["real_targets"] == per_update[u["update"]] for u in updates)
        batch_profiles[arm] = [(u["epoch"], u["update"], u["batch_n"], u["real_targets"]) for u in updates]
        assert digest(f / "model.pt") == info["weight_sha"]
        if info["p_drop"]:
            assert digest(f / "null.pt") == info["null_sha"]
        assert len(exposure) == info["exposure_examples"] and tokens == info["true_tokens"]
        assert null_examples == info["drop_rows"] and null_tokens == info["drop_tokens"]
        receipt[arm] = dict(exposures=len(exposure), tokens=tokens, updates=len(updates),
                            dropped=null_examples, weight_sha=info["weight_sha"])
    assert all(batch_profiles[a] == batch_profiles[b] for a,b in combinations(batch_profiles,2))

    stages = {}
    for stage in ("serialization","cfg"):
        raw = read(RUN / f"{stage}_raw_samples.json")
        out = read(RUN / "eval" / stage / "outcomes.json")
        by_key = {r["sample_id"]: r for r in out}
        assert len(raw) == len(out) == len(by_key)
        available = 0
        for r in raw:
            row = by_key[r["sample_id"]]
            assert (r["token_ids"], r["rng_seed"], r["checkpoint_sha"]) == (
                row["token_ids"], row["rng_seed"], row["checkpoint_sha"])
            body, end, status = decode_completion(row["token_ids"])
            assert (r["slices"], r["first_eos"], r["readout_status"]) == (body or "",end,status)
            if row["full_reconstruction"]:
                endpoint = Path(row["evidence_dir"]) / row["structure_json"]
                assert endpoint.is_file() and endpoint.with_suffix(".cif").is_file()
                available += 1
        counts = Counter(r["status"] for r in out)
        stages[stage] = dict(n=len(raw), complete_endpoints=available, outcomes=dict(counts))
    assert sum(s["n"] for s in stages.values()) == 480
    assert (HERE / "logs/gpu_exit.txt").read_text().strip() == "0"
    assert not (HERE / "logs/gpu_end_processes.csv").read_text().strip()
    dump(DATA / "postrun_integrity.json", dict(frozen_inputs_valid=True, same_batch_profiles=True,
         gpu_context_released=True, training=receipt, generation=stages))
    print("P29 integrity PASS",stages,flush=True)


if __name__ == "__main__":
    main()
