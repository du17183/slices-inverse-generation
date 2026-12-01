from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
p=root/"results/p16"

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

a=read(p/"lattice_basis_tests.csv")
assert len(a)==36 and all(r["pass"]=="True" for r in a)
b=read(p/"budget_ablation.csv")
assert Counter({r["arm"]:int(r["n"]) for r in b})=={"Base":1000,"EOS":1000,"Reserve":1000,"Extended":1000}
b_out=read(p/"B_eval/request_outcomes.csv")
assert len(b_out)==len({r["candidate_id"] for r in b_out})==4000
source={(r["arm"],r["pair_id"]):r for r in b_out}
for i in range(1000):
    b0,e=(source[k,str(i)] for k in ("Base","EOS"))
    assert all(b0[key]==e[key] for key in ("SLICES","status","decode_id","decode_status"))
train=read(p/"multiseed_training.csv")
assert len(train)==3 and len({r["checkpoint_sha256"] for r in train})==3
for r in train:
    assert r["epochs"]=="20"
    t=p/f'C_train/seed_{r["train_seed"]}/clean.pt'
    h=hashlib.sha256()
    with t.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    assert h.hexdigest()==r["checkpoint_sha256"]
c=read(p/"C_eval/request_outcomes.csv")
assert len(c)==len({r["candidate_id"] for r in c})==1200
assert all(n==200 for n in Counter((r["train_seed"],r["arm"]) for r in c).values())
assert len({r["sampling_seed"] for r in c})==30
d=list(map(json.loads,(p/"D_progress.jsonl").read_text().splitlines()))
assert len(d)==44
for r in d:
    assert (p/"D_snapshots"/f'{r["candidate_id"]}.json').is_file()
for r in ("geometry_stage_metrics","topology_stage_metrics","crystal_system_sensitivity"):
    assert (p/(r+".csv")).stat().st_size
for q in ("B_cpu","C_gpu","C_cpu","D"):
    assert (root/"logs"/(q+"_exit.txt")).read_text().strip()=="0"
print("PASS: 36 A tests, 4,000 B requests, 1,200 C requests and 44 D receipts",
      sum(r.get("complete_S0_S3",False) for r in d),"D complete")
