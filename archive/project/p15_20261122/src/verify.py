"""Reconcile the P15 archives without running any evaluation or sampling."""
import csv
import json
from pathlib import Path

from audit import read_jsonl


root = Path(__file__).resolve().parents[1]
config = json.loads((root / "configs/pilot.json").read_text())
ledger = read_jsonl(root / "data/P15_sample_ledger.jsonl")
assert len(ledger) == len({row["sample_id"] for row in ledger}) == 900
assert sum(row["first_graph_reject_line"] == 511 for row in ledger) == 396

historical = sorted((root / "runs").glob("baseline_*/historical_probabilities.jsonl"))
assert len(historical) == 9
for archive in historical:
    records = read_jsonl(archive)
    assert len(records) == len({row["candidate_id"] for row in records}) == 100
    accuracy = json.loads((archive.parent / "heldout_token_accuracy.json").read_text())
    assert accuracy["<"][1] == 238

replay_size = 0
pilot_size = 0
for block in config["blocks"]:
    run = block["run"]
    folder = root / "runs" / run
    replay = read_jsonl(folder / "replay.jsonl")
    assert len(replay) == config["replay"][run]
    assert all(row["identity"] and len(row["actual_ids"]) == config["horizon"] for row in replay)
    replay_size += len(replay)
    e0 = read_jsonl(folder / "E0.jsonl")
    for arm in config["arms"]:
        generated = read_jsonl(folder / f"{arm}.jsonl")
        output = folder / arm / "evaluation"
        reconstruction = json.loads((output / "outcomes.json").read_text())
        properties = read_jsonl(output / "proxy_results.jsonl")
        assert len(generated) == len(reconstruction) == len(properties) == config["batch"]
        for base, row, recon, prop in zip(e0, generated, reconstruction, properties):
            assert base["candidate_id"] == row["candidate_id"] == recon["candidate_id"] == prop["candidate_id"]
            assert base["condition"] == row["condition"] == prop["condition"]
            assert base["target_system"] == row["target_system"]
            assert row["rng_seed"] == block["rng"] and row["arm"] == arm
            assert row["token_ids"] == recon["token_ids"] and len(row["token_ids"]) == config["horizon"]
            if recon["reasonable"]:
                structure = output / recon["structure_json"]
                assert prop["eligible"] or not prop["hit"]
                assert structure.is_file() and structure.with_suffix(".cif").is_file()
            else:
                assert not prop["hit"]
        pilot_size += len(generated)

with (root / "reports/P15_experiment_summary.csv").open() as f:
    summary = list(csv.DictReader(f))
assert len(summary) == 32
assert sum(int(r["n"]) for r in summary if r["checkpoint"] == "POOLED_FIXED_BLOCKS") == 480
for resource in ("gpu3", "gpu4"):
    assert (root / f"logs/{resource}_status.txt").read_text().strip() == "0"
    for phase in ("before", "after"):
        assert len((root / f"logs/{resource}_processes_{phase}.csv").read_text().splitlines()) == 1
print(json.dumps(dict(historical_requests=len(ledger), uncovered=396, teacher_forced_paths=len(historical) * 100,
                      heldout_structures_per_checkpoint=238, exact_replay=replay_size,
                      pilot_requests=pilot_size, report_csv_rows=len(summary), gpu_jobs=2)))
