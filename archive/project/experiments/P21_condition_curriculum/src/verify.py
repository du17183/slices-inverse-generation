"""Validate P21 outputs and cross-check frozen scores with the P19 CPU cache."""
from collections import Counter
import csv
from pathlib import Path
import re

import numpy as np
from scipy.special import logsumexp

from common import DESIGN,HERE,ROOT,load,lines,records,sha,write


def check_inference(groups):
    arms=0
    for task in ("eform","bandgap","joint"):
        for seed in DESIGN["seeds"]:
            row=load(HERE/f"data/frozen_{task}_{seed}.json")
            assert len(row["groups"])==(2141 if task=="joint" else 238)
            expected={g for g,r in groups.items() if task=="joint" or r["split"]=="val"}
            assert expected=={r["group"] for r in row["groups"]}
            identity=row["identity"]
            assert sha(ROOT/identity["model"])==identity["sha256"]
            assert sha(ROOT/identity["source_config"])==identity["source_config_sha256"]
            arms+=1
    assert arms==9
    c=load(HERE/"data/condition_response.json")
    for task,excluded in (("eform",4),("bandgap",2)):
        assert c[task]["unsupported"]==excluded
    print("PASS: nine identities, intended train/val groups and supported condition counts")


def check_original_p19(groups):
    old=ROOT/"experiments/P19_legal_endpoint_loss"
    lookup={r["group"]:r for r in load(HERE/"data/frozen_joint_42.json")["groups"]}
    observed=set()
    maximum=0.
    files=load(old/"data/cache_manifest.json")["files"]
    for file in (f for f in files if f["shard"]==0):
        path=old/file["path"]
        assert sha(path)==file["sha"]
        with np.load(path,allow_pickle=False) as data:
            ids,logits,targets=(data[n] for n in ("groups","logits","gold"))
            for i,group in enumerate(ids):
                length=len(groups[str(group)]["words"])+1
                z=logits[i,:length]
                gold=targets[i,:length]
                actual=(logsumexp(z,axis=-1)-z[np.arange(length),gold]).mean()
                maximum=max(maximum,abs(float(actual)-lookup[str(group)]["nll"]))
                observed.add(str(group))
    assert len(observed)>170 and maximum<3.e-5
    write("data/p19_scores_crosscheck.json",dict(groups=len(observed),max_abs_difference=maximum,
                                                model="P17 joint seed42 M1"))
    print(f"PASS: {len(observed)} P19 cache rows reproduce their P21 NLL up to {maximum:.3g}")


def check_history_and_schedule(groups):
    data=list(lines(HERE/"data/history_features.jsonl"))
    assert len(data)==3180 and sum(r["arm"]=="C0" for r in data)==1260
    alias=sum(bool(r["aliases"]) for r in data)
    assert alias==900
    assert len({(r["group"],r["position"],r["arm"]) for r in data})==len(data)
    assert all(int(t)<row["final_length"] for row in data for t in row["observations"])
    schedule=load(HERE/"data/curriculum_plan_dry_run.json")
    expected=Counter(g for g,r in groups.items() if r["split"]=="train")
    for one in schedule.values():
        for i,batches in enumerate(one["fixed_batches"]):
            for orders in one["orders"].values():
                assert sorted(orders[i])==list(range(len(batches)))
                assert Counter(g for pos in orders[i] for g in batches[pos])==expected
    a=load(HERE/"data/interval_contract.json")
    assert a["zero_width_max_abs_difference"]==0.
    with (HERE/"data/interval_candidates_train.csv").open() as fd:
        for r in csv.DictReader(fd):
            assert groups[r["group"]]["split"]=="train"
            v=float(r["label"])
            assert float(r["window_low"])-1.e-9<=v<=float(r["window_high"])+1.e-9
    print("PASS: unique history requests, causal observation cutoff, equal-exposure schedules, valid intervals")


def check_reports():
    expected=(
      "condition_baseline_audit","condition_response","continuous_encoding_analysis","interval_encoding_design",
      "graph_difficulty_features","length_control_analysis","curriculum_design","decision",
    )
    docs=[HERE/f"reports/P21_{name}.md" for name in expected]
    docs.append(HERE/"README.md")
    for path in docs:
        content=path.read_text()
        assert len(content)>500
        for link in re.findall(r"\[[^\]]+\]\(([^)]+)\)",content):
            if "://" in link or link=="SHA256SUMS":
                continue
            assert (path.parent/link.split("#")[0]).exists(),(path,link)
    with (HERE/"reports/P21_experiment_summary.csv").open() as fd:
        assert sum(1 for _ in csv.DictReader(fd))==736
    for f in (HERE/"configs/design.sha256",HERE/"logs/historical_lists.sha256"):
        for line in f.read_text().splitlines():
            digest,filename=line.split()
            assert sha(HERE/filename)==digest,(f,filename)
    assert (HERE/"logs/historical_integrity_errors.log").stat().st_size==0
    assert len((HERE/"logs/historical_integrity.log").read_text().splitlines())==7
    print("PASS: nine deliverables, links, historical hashes and design identities")


if __name__=="__main__":
    groups=records()
    check_inference(groups)
    check_original_p19(groups)
    check_history_and_schedule(groups)
    check_reports()
