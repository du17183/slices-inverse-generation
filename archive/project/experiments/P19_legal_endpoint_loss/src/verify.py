"""Read-only consistency verification for the P19 experiment package."""
from collections import Counter
import csv
import gzip
import json
import re

import numpy as np

from p19_common import HERE,ROOT,PLAN,read,sha


def load(name):
    return read(HERE/"data"/f"{name}.json")


def check_design():
    for line in (HERE/"configs/design.sha256").read_text().splitlines():
        digest,name=line.split()
        assert sha(HERE/name)==digest,name
    panels=read(HERE/"configs/panels.json")
    counts={key:len(groups) for key,groups in panels.items()}
    assert counts==dict(train1=256,train2=256,tune=80,confirm1=79,confirm2=79)
    assert len(set().union(*[set(groups) for groups in panels.values()]))==sum(counts.values())
    return panels


def check_metadata():
    audit=load("set_audit")
    assert audit["groups"]==2141 and audit["rows"]==175912 and not audit["errors"]
    counts=Counter()
    groups=set()
    with gzip.open(HERE/"data/full_endpoint_metadata.jsonl.gz","rt") as source:
        for line in source:
            row=json.loads(line)
            assert row["mask_bits"]&(1<<row["gold_node"])
            assert row["mask_bits"].bit_count()==row["n_legal"]<=row["nodes"]
            assert row["role"] in (1,2) and row["split"] in ("train","val")
            groups.add(row["group"])
            counts[row["split"],row["role"]]+=1
    assert counts=={(r["split"],r["role"]):r["n"] for r in audit["denominators"]}
    assert len(groups)==audit["groups"]
    causality=load("set_causality")
    assert causality["groups"]==160 and causality["violations"]==0
    gradients=load("gradient_tests")
    assert gradients["finite_difference_error"]<1e-8 and gradients["masked_grad_max"]==0
    assert gradients["zero_weight_exact"] and gradients["extreme_logits_finite"]
    print("PASS: complete gold-mask replay, suffix checks, numerical tests")


def check_cache(panels):
    cache=load("cache_manifest")
    assert cache["strict_load"] and not cache["tied"] and not cache["bias"]
    assert cache["groups"]==750 and len(cache["files"])==20 and cache["max_logit_error"]==0
    assert sha(ROOT/cache["source"])==cache["sha"]
    observed=Counter()
    for shard in cache["files"]:
        path=HERE/shard["path"]
        assert path.stat().st_size==shard["bytes"] and sha(path)==shard["sha"],path
        with np.load(path,allow_pickle=False) as payload:
            for group in payload["groups"]:
                assert group in panels[shard["partition"]]
                observed[str(group)]+=1
    assert len(observed)==750 and set(observed.values())=={1}
    print("PASS: checkpoint and all 20 cached shards, 750 unique groups")


def check_heads(panels):
    selection=load("tuning_selection")
    assert selection["checked_before_confirm"]
    assert [selection["picked"][arm]["weight"] for arm in ("L1","L2")]==[.25,2]
    split_counts=Counter()
    for panel in (1,2):
        trained=load(f"panel{panel}_training")
        order=load(f"panel{panel}_training_order")
        assert trained["steps"]==PLAN["steps"]==len(trained["full_log"])
        assert trained["batch"]==PLAN["batch"] and len(trained["arms"])==9
        assert order["groups"]==panels[f"train{panel}"] and len(order["batches"])==PLAN["steps"]
        assert all(len(row)==PLAN["batch"] and all(0<=i<256 for i in row) for row in order["batches"])
        for step in trained["full_log"]:
            assert np.isfinite(step["total"]).all() and np.isfinite(step["gradient_norm"]).all()
        head=np.load(HERE/"data"/f"panel{panel}_trained_heads.npy",allow_pickle=False)
        assert head.shape==(9,183,512) and head.dtype==np.float32 and np.isfinite(head).all()
        for split in ("tune",f"confirm{panel}"):
            path=HERE/"data"/f"panel{panel}_{split}_predictions.npz"
            if split!="tune":
                assert path.stat().st_mtime_ns>=(HERE/"data/tuning_selection.json").stat().st_mtime_ns
            with np.load(path,allow_pickle=False) as out:
                assert set(out["group"])==set(panels[split])
                assert out["rank"].shape==(10,len(out["group"]))
                assert out["full_415_ce"].shape==(10,len(panels[split]))
                assert (out["rank"]>=1).all() and (out["rank"]<=out["nlegal"][None]).all()
                assert np.max(np.abs(out["vocab_ce"]-out["subset_ce"]+np.log(out["mass"])))<3e-5
                if split!="tune":
                    split_counts["all"]+=len(out["group"])
                    split_counts["nontrivial"]+=int((out["nlegal"]>=2).sum())
    assert split_counts=={"all":12300,"nontrivial":12288}
    print("PASS: 18 heads, paired training order, selection receipt and all prediction arrays")


def check_deliverables():
    entry=load("decision")
    assert entry["status"]=="STOP" and not entry["generation_tested"]
    assert not entry["full_network_authorized"]
    assert {key for key,val in entry["checks"].items() if not val}=={
        "legal_CE_vs_L0","top1_vs_L1","replicated_sign",
    }
    names=(
        "legal_set_definition","loss_derivation","cpu_gradient_analysis","frozen_backbone_pilot",
        "endpoint_ranking_results","probability_mass_analysis","decision",
    )
    reports=[HERE/"reports"/f"P19_{name}.md" for name in names]
    reports.append(HERE/"README.md")
    for report in reports:
        content=report.read_text()
        assert len(content)>500,report
        for raw in re.findall(r"\[[^\]]+\]\(([^)]+)\)",content):
            if raw=="SHA256SUMS" and not (HERE/raw).exists():
                continue  # SHA256SUMS is written after this check.
            assert (report.parent/raw.split("#")[0]).exists(),(report,raw)
    with (HERE/"reports/P19_experiment_summary.csv").open() as file:
        assert sum(1 for _ in csv.DictReader(file))==700
    assert (HERE/"logs/historical_before.log").read_bytes()==(HERE/"logs/historical_after.log").read_bytes()
    assert (HERE/"logs/historical_after_errors.log").stat().st_size==0
    print("PASS: all eight deliverables, report links, STOP decision and historical integrity")


if __name__=="__main__":
    plan=check_design()
    check_metadata()
    check_cache(plan)
    check_heads(plan)
    check_deliverables()
