"""Verify corpus, prediction, report links, and historical identities."""
import csv
import gzip
import json
from pathlib import Path
import re

from common import HERE,ROOT,DESIGN,digest,load,read_lines,records

REPORT_NAMES=(
    "dataset_scale_audit","slices_equivalence_analysis","augmentation_statistics",
    "contrastive_method_review","frozen_representation_probe","algorithm_candidates","decision",
)


def guarded_groups():
    base=records()
    proposals=read_lines("data/encoding.jsonl")
    assert len(proposals)==len(base)==2141
    assert set(base)=={r["group"] for r in proposals}
    candidates={}
    for row in proposals:
        group=row["group"]
        assert row["split"]==base[group]["split"]
        assert sum(v["official"] for v in row["views"])==DESIGN["official_random_view_target"]
        assert len({v["slices"] for v in row["views"]})==len(row["views"])
        assert all(v["window415"] and v["fixed_vocab"] and v["graph_ok"] and v["witness"]
                   for v in row["views"] if v["official"])
        candidates[group]=row
    results={}
    for n,scope in ((128,"pilot"),(2013,"remaining")):
        with gzip.open(HERE/f"data/reconstruction_{scope}.jsonl.gz","rt") as data:
            items=[json.loads(line) for line in data]
        assert len(items)==n
        for item in items:
            group=item["group"]
            assert group not in results
            assert item["split"]==base[group]["split"]
            assert {x["view_id"] for x in candidates[group]["views"]}=={x["view_id"] for x in item["views"]}
            results[group]=item
    assert set(results)==set(base)
    print("PASS: all 2,141 original CIF records and five official candidates per crystal accounted for")
    return candidates,results


def check_pairs(candidates,results):
    manifest=load(HERE/"data/pair_manifest.json")
    counts=load(HERE/"data/view_statistics.json")
    assert set(manifest)=={"val","train"}
    used=set()
    for split,pairs in manifest.items():
        assert len(pairs)==counts[split]["coverage"]["2"]
        for pair in pairs:
            group=pair["group"]
            assert group not in used
            used.add(group)
            assert pair["split"]==split==candidates[group]["split"]
            assert pair["views"][0]!=pair["views"][1]
            view_ids=set(pair["views"])
            vset={v["view_id"] for v in candidates[group]["views"] if v["official"]}
            assert view_ids<=vset
            assert view_ids<={v["view_id"] for v in results[group]["views"]
                             if v["match_source"] and v["status"]=="CERTIFIED_SOURCE_MATCH" and v["stages"]==3}
            positive={tuple(sorted((a,b))) for a,b,match in results[group]["pairs"] if match}
            assert tuple(sorted(view_ids)) in positive
    prediction=load(HERE/"data/probes.json")
    assert prediction["mean"]["n_train"]==len(manifest["train"])
    assert prediction["mean"]["n_val"]==len(manifest["val"])
    assert len(prediction["mean"]["stats"]["C3_joint"])==len(DESIGN["probe_seeds"])
    print("PASS: independent train/val positives, complete structural receipts, three probe seeds")


def check_outputs():
    for path in (HERE/"configs/design.sha256",HERE/"logs/historical_lists.sha256"):
        for line in path.read_text().splitlines():
            value,local=line.split()
            assert digest(HERE/local)==value,local
    assets=load(HERE/"data/alex_and_mp_assets.json")
    for item in assets["assets"]:
        local=ROOT/item["path"]
        assert local.stat().st_size==item["bytes"] and digest(local)==item["sha"],local
    embeds=load(HERE/"data/embedding_manifest.json")
    assert embeds["views"]==sum(p["views"] for p in embeds["files"])==10705
    assert embeds["batch_vs_single_max_abs"]<=5e-5
    assert embeds["strict_load"] and digest(ROOT/embeds["checkpoint_path"])==embeds["checkpoint_sha256"]
    assert all(digest(HERE/row["path"])==row["sha256"] for row in embeds["files"])
    output=[HERE/f"reports/P20_{name}.md" for name in REPORT_NAMES]
    output.append(HERE/"README.md")
    for report in output:
        content=report.read_text()
        assert len(content)>500,report
        for name in re.findall(r"\[[^\]]+\]\(([^)]+)\)",content):
            if "://" in name or name=="SHA256SUMS":
                continue
            actual=report.parent/name.split("#")[0]
            assert actual.exists(),(report,actual)
    with (HERE/"reports/P20_experiment_summary.csv").open() as report:
        rows=list(csv.DictReader(report))
    assert len(rows)>200
    assert (HERE/"logs/historical_integrity_errors.log").stat().st_size==0
    assert len((HERE/"logs/historical_integrity.log").read_text().splitlines())==6
    print("PASS: all eight deliverables, local links, frozen input and cache hashes")


if __name__=="__main__":
    chosen=guarded_groups()
    check_pairs(*chosen)
    check_outputs()
