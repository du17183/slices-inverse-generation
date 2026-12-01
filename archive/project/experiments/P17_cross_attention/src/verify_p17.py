"""Verify requested artifacts, paired IDs, and model counts."""
import csv
from collections import defaultdict
from core import HERE, ROOT, TASKS, read, sha


def load_csv(file):
    with (HERE/file).open() as f:
        return list(csv.DictReader(f))


def verify():
    r=read(HERE/"data/final_results.json")
    rows=load_csv("data/P17_per_request.csv")
    assert len(rows)==len({x["sample_id"] for x in rows})==7800
    assert len(r["aggregate"])==104 and len(r["training"])==30
    assert len(list((HERE/"reports").glob("P17_*")))==10
    tr=defaultdict(dict)
    for x in r["training"]:
        tr[x["task"],x["train_seed"]][x["model"]]=x
    assert len(tr)==9
    for (task,seed),arms in tr.items():
        assert set(arms)==({"M1","M2","M3","M4"} if task=="joint" else {"M1","M2","M3"})
        assert all(x["steps"]==500 for x in arms.values())
        folder=HERE/"runs"/task/str(seed)
        assert len({sha(folder/a/"train_permutations.json") for a in arms})==1
        if task=="joint":
            assert arms["M4"]["n_params"]==arms["M3"]["n_params"]
    assert len(list((HERE/"runs").glob("*/*/*/generation/*/evaluation/proxy.jsonl")))==390
    assert read(HERE/"data/benchmark_comparison.json")["n"]==156
    assert (HERE/"logs/formal_exit.txt").read_text().strip()=="0 0"
    assert (HERE/"logs/cpu_exit.txt").read_text().strip()=="0 0"
    for gpu in (3,4):
        entry=HERE/f"logs/formal_gpu{gpu}_status.txt"
        if entry.is_file():
            assert entry.read_text().strip()=="0"
            log=HERE/f"logs/formal_gpu{gpu}_processes_after.csv"
            assert len(log.read_text().splitlines())>=1
    print("PASS: 30 training replicas (500 updates each), 7,800 unique sampled IDs, 390 complete evaluated batches and ten reports.",flush=True)


if __name__=="__main__":
    verify()
