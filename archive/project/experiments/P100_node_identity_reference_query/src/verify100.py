import ast
import gzip
import re
import socket
from pathlib import Path
from common100 import *
import numpy as np

assert socket.gethostname()=="compute-2"
assert all(sha(HOME/name)==h for h,name in (r.split() for r in (M/"protocol.sha256").read_text().splitlines()))
assert len(list(R.glob("P100_*.md")))==11 and len(list(R.glob("P100_*.csv")))==8
assert len(re.findall(r"^\d+\. \*\*", (R/"P100_final_decision.md").read_text(),flags=re.M))==20
split=read(M/"split_receipt.json")
assert split["counts"]=={"train":384,"dev":206,"test":200}
assert {r["unique_rows"] for r in split["tapes"]}=={20000}
reg=rows(R/"P100_probability_manifest.csv")
assert len(reg)==27 and all(sha(HOME/r["output"])==r["output_sha256"] for r in reg)
assert {int(r["endpoints"]) for r in reg if r["split"]=="test"}=={16042}
assert {r["checkpoint_sha256"] for r in reg}=={x["sha256"] for x in read(M/"cases.json")}
assert len({r["token_sha"] for r in reg})==1 and reg[0]["token_sha"]==sha(M/"vocabulary.json")
lock=read(M/"heldout_lock.json")
assert sha(M/"heldout_lock.json")== (M/"heldout_lock.sha256").read_text().split()[0]
assert not lock["test_used_for_selection"] and not read(M/"combined_gate.json")["admitted"]
assert len(lock["variants"])==9
for seed in SEEDS:
    fits=[read(D/f"head_{seed}_{variant}.json") for variant in lock["variants"]]
    assert len({f["train_order_sha256"] for f in fits})==1
    assert all(f["steps"]==320 and sha(HOME/f["checkpoint"])==f["checkpoint_sha256"] for f in fits)
    assert all(read(D/f"test_{seed}_{f['variant']}.json")["checkpoint_sha256"]==f["checkpoint_sha256"] for f in fits)
assert read(M/"heldout_decision.json")["verdict"]=="GO"
look=rows(R/"P100_seed_level_results.csv")
nim=[r for r in look if (r["variant"],r["comparator"],r["readout"])==("NIAM","NIAM_Control","pointer")]
assert round(100*float(next(r for r in nim if r["metric"]=="top1")["mean"]),4)==.2140
assert all(float(next(r for r in nim if r["metric"]=="nll")[f"s{s}"])<0 for s in SEEDS)
assert all(r["selected_alpha"]==.25 for r in lock["models"].values())
cost=read(M/"resource_ledger.json")
assert 0<cost["total_gpu_h"]<2.5 and {r["card"] for r in cost["leases"]}=={0,6}
assert all(cost[k]==0 for k in ("full_generation","reconstruction","ALIGNN","P0","DFT","backbone_update"))
assert sum(r["returncode"]!=0 for r in cost["leases"])==2
assert read(M/"C2_mask_receipt.json")[2]["positions"]==16042
with gzip.open(M/"node_manifest.csv.gz","rt") as f:
    assert sum(1 for x in f)==1+29920+17332+16042
for p in [HOME/"README.md",*R.glob("*.md")]:
    for link in re.findall(r"\]\(([^)]*)\)",p.read_text()):
        if link.startswith("https://") or link=="SHA256SUMS":
            continue
        assert (p.parent/link.split(":")[0]).exists(),(p,link)
for p in (HOME/"src").glob("*.py"):
    ast.parse(p.read_text())
print("PASS: 12 frozen checkpoints, 27 captured sets, C2 replay, 27 pointer fits and tests, seed effects, host/GPU budgets, 11 reports and 8 CSVs")
