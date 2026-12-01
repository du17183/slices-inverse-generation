"""Verify P25 deliverables and frozen-scope denominators."""
from collections import Counter
import csv

from common25 import CFG,HERE,ROOT,read,digest,jsonl


def main():
    reports=HERE/"reports"
    assert len(list(reports.glob("P25_*")))==10
    assert read(HERE/"data/cpu_contract.json")["passed"]
    hist={f:checksum for checksum,f in (line.split() for line in (ROOT/"configs/inputs.sha256").read_text().splitlines())}
    for part in ("train","val","test"):
        path=f"data/splits/{part}.csv"
        assert digest(ROOT/path)==hist[path]
    less=read(HERE/"data/less_results.json")
    assert len(less["costs"])==3 and not less["passed"]
    for seed in (42,43,44):
        raw=read(HERE/"data"/f"less_seed{seed}.json")
        independent=read(HERE/"data/negative_independent_check.json")[str(seed)]
        assert independent["c2"]["high_n"]==independent["c2"]["high_excluded"]==1024
        assert len(raw["exposures"])==5
        for f in raw["exposures"]:
            query,confirmation,candidate=map(set,(f["score_query"],f["intervention_query"],f["candidates"]))
            assert not query & confirmation and not query & candidate and not confirmation & candidate
            assert len(query|confirmation|candidate)==1903
    assert all(v["false_gold_positives"]==0 for v in [read(HERE/"data/negatives_full_42.json")])
    train=read(HERE/"data/ul_results.json")["training"]
    assert {d["cumulative"]["real"] for d in train.values()}=={276889}
    assert {d["steps"] for d in train.values()}=={160}
    assert len({d["initial"]["sha256"] for d in train.values()})==1
    for k,d in train.items():
        weights=HERE/"runs"/str(CFG["seed"])/k/"model.pt"
        assert digest(weights)==d["weight_sha"]
    samples=read(HERE/"data/per_request.json")
    assert len({r["sample_id"] for r in samples})==len(samples)==800
    assert set(Counter((r["arm"],r["decoder"]) for r in samples).values())=={100}
    assert read(HERE/"data/property_receipt.json")["batches"]==40
    assert len(read(HERE/"data/ul_local_ablation.json")["rows"])==13
    assert len(jsonl(HERE/"data/negative_rollout_endpoints/all_outcomes.jsonl"))==192
    with (reports/"P25_experiment_summary.csv").open() as handle:
        assert len(list(csv.DictReader(handle)))>600
    print("PASS: 10 deliverables, three stable identities and folds, full training exposure, 800 paired requests, CPU ablation and four output SHA")


if __name__=="__main__":
    main()
