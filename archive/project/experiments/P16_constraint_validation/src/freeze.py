"""Prepare the paired design before any P16 sampling."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P14 = ROOT.parent.parent
P15 = P14 / "p15_20261122"
TASKS = ("eform", "bandgap", "joint")
ARMS = ("C0", "C1", "N1", "N2", "C2", "C3")


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    sources = sorted((P14 / "experiments").glob("baseline_*"))
    historical = {r["rng_seed"] for path in sources for r in read_lines(path / "samples.jsonl")}
    historical.update(b["rng"] for b in json.loads((P15 / "configs/pilot.json").read_text())["blocks"])
    plan = dict(arms=ARMS, source="94ef8e079b69c37138159805e3c701b8df87a5d7", horizon=415,
                t=0.9, k=50, p=0.9, bootstrap=20000, statistics_rng=261122989,
                thresholds=dict(task_reversal_pp=-5, composition_ratio=0.90, crystal_system_js_max=0.10,
                                normalized_unique_throughput_ratio=1.10, replay_match_min=0.90,
                                geometry_disagreements_max=0),
                assets=[], blocks=[])
    locked = set()
    for relative in ("configs/development.json", "data/splits/split_manifest_v2.json", "data/splits/train.csv",
                     "data/splits/val.csv", "data/splits/test.csv", "data/metadata/structure_groups.csv",
                     "scripts/evaluate.py", "scripts/property_proxy.py", "checkpoints/hts_model_state_only.pt",
                     "data/raw/cifs_filtered.json", "p15_20261122/src/constraints.py", "p15_20261122/src/infer.py"):
        locked.add(P14 / relative)
    locked.update((P14 / "runtime/cache/slices_nequip").glob("*.pth"))
    for task_index, task in enumerate(TASKS):
        offset = 0
        for seed_index, train_seed in enumerate((42,43,44)):
            run = f"baseline_{task}_seed{train_seed}"
            folder = P14 / "experiments" / run
            provenance = json.loads((folder / "provenance.json").read_text())
            for f in ("baseline.pt", "config.yaml", "vocab.json", "provenance.json", "samples.jsonl"):
                locked.add(folder / f)
            assert sha(folder / "baseline.pt") == provenance["weight_sha256"]
            assert provenance["source_commit"] == plan["source"]
            old = read_lines(folder / "samples.jsonl")
            for batch_index in range(3):
                count = 11 + (seed_index == task_index and batch_index == 2)
                rng = 2611221000 + task_index*100 + seed_index*10 + batch_index
                assert rng not in historical
                historical.add(rng)
                plan["blocks"].append(dict(id=f"{task}_{train_seed}_{batch_index}", task=task, train_seed=train_seed,
                                           gpu=3+(len(plan["blocks"])%2), run=run, rng=rng,
                                           template_offset=offset, count=count,
                                           requests=[dict(candidate_id=i, condition=r["condition"], target_system=r["target_system"])
                                                     for i,r in enumerate(old[offset:offset+count], start=offset)]))
                offset += count
        assert offset == 100
    for path in sorted(locked):
        plan["assets"].append([str(path.relative_to(P14)), sha(path)])
    with (ROOT/"configs/design.json").open("x") as f:
        json.dump(plan,f,indent=2,ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
