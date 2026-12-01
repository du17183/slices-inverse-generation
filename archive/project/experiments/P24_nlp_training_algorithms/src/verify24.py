"""Reconcile P24 identities, denominators, and reports before freezing."""
from collections import Counter
import csv
import json

from common24 import HERE, ROOT, digest, read


def main():
    plan=read(HERE/"configs/design.json")
    assert read(HERE/"data/cpu_test_result.json")["passed"]
    assert [digest(ROOT/f"data/splits/{split}.csv") for split in ("train","val","test")]==[
        read(HERE/"data/alex_expansion_audit.json")["split_sha256"][split] for split in ("train","val","test")]
    artifacts=read(HERE/"data/per_request.json")
    requests=len(plan["arms"])*2*plan["sample_count"]
    assert len(artifacts)==len({row["sample_id"] for row in artifacts})==requests
    counts=Counter((row["arm"],row["decoder"]) for row in artifacts)
    assert len(counts)==8 and set(counts.values())=={100}
    assert read(HERE/"data/property_receipt.json")["batches"]==40
    assert read(HERE/"data/generation_cache_contract.json")["enabled"]
    initial=read(HERE/"data/cpu_checkpoint_identity.json")[str(plan["seed"])]["sha256"]
    for arm in plan["arms"]:
        folder=HERE/"runs"/str(plan["seed"])/arm
        report=read(folder/"training.json")
        assert report["initial_weight"]["sha256"]==initial
        assert digest(folder/"model.pt")==report["weight_sha256"]
        assert report["steps"]==150
    match=read(HERE/"data/matched_budget_results.json")["equal_real_tokens"]["levels"]
    assert len({m["supervised"] for m in match.values()})==1
    assert len(list((HERE/"reports").glob("P24_*")))==10
    with (HERE/"reports/P24_experiment_summary.csv").open() as h:
        assert len(list(csv.DictReader(h)))>150
    assert len(read(HERE/"data/teacher_forced_comparison.json")["contrasts"])==3
    print("PASS: frozen split and initialization identities, four saved checkpoints, 800 paired requests, exact real-supervision budget and ten deliverables")


if __name__=="__main__":
    main()
