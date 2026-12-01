"""Check counts, key identities, evidence, and frozen assets after P16."""
import csv
import json
from pathlib import Path

from freeze import ARMS, P14, ROOT, read_lines, sha


def csv_rows(name):
    with (ROOT/name).open() as f:
        return list(csv.DictReader(f))


def check():
    plan=json.loads((ROOT/"configs/design.json").read_text())
    for path, expected in plan["assets"]:
        assert sha(P14/path)==expected,path
    print(f"Verified {len(plan['assets'])} versioned model, source, and evaluator assets",flush=True)
    data=csv_rows("data/P16逐样本结果.csv")
    assert len(data)==len({r["sample_id"] for r in data})==1800
    assert len(plan["blocks"])==len({b["rng"] for b in plan["blocks"]})==27
    for task in ("eform","bandgap","joint"):
        for arm in ARMS:
            rows=[r for r in data if r["task"]==task and r["arm"]==arm]
            assert len(rows)==100
            for seed in ("42","43","44"):
                ref=[r for r in rows if r["train_seed"]==seed]
                assert len(ref) in (33,34) and len({r["rng_seed"] for r in ref})==3
    records = {r["sample_id"]:r for r in data}
    for block in plan["blocks"]:
        for arm in ARMS:
            folder = ROOT/"runs"/block["id"]
            ars = read_lines(folder/f"{arm}.jsonl")
            assert len(ars)==block["count"] and all(r["arm"]==arm for r in ars)
            for r in ars:
                assert len(r["token_ids"])==415 and records[r["sample_id"]]["rng_seed"]==str(block["rng"])
    assert len(csv_rows("reports/P16_experiment_summary.csv"))==258
    assert len(csv_rows("data/P16_paired_bootstrap.csv"))==576
    assert len(list((ROOT/"reports").glob("P16_*")))==7
    assert (ROOT/"logs/gpu_campaign_exit.txt").read_text().strip()=="0 0"
    assert (ROOT/"logs/cpu_campaign_exit.txt").read_text().strip()=="0 0"
    for gpu in (3,4):
        assert "NATIVE_EQUIVALENCE" in (ROOT/f"logs/gpu{gpu}.log").read_text()
        assert (ROOT/f"logs/gpu{gpu}_status.txt").read_text().strip()=="0"
        status=(ROOT/f"logs/gpu{gpu}_processes_after.csv").read_text().splitlines()
        assert len(status)==1
    c=json.loads((ROOT/"data/cross_attention_cpu.json").read_text())
    assert c["strict_load"] and c["real_off_max_error"]==0. and c["real_prefix_max_error"]<=1e-5
    print("PASS: 1800 unique requests, 162 ordered raw/evaluation pairs, 258 aggregates, 576 bootstrap rows, seven requested reports, native parity, GPU release and Cross-Attention interface",flush=True)


if __name__=="__main__":
    check()
