"""Summarize independently initialized MatterGPT models."""
import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]/"results/p16"
rows=[]
for seed in (43,44,45):
    p=root/f"C_train/seed_{seed}"
    r=json.loads((p/"summary.json").read_text())
    receipt=json.loads((p/"execution.json").read_text())
    assert r["epochs"]==20 and receipt["seed"]==seed
    best=min(range(r["epochs"]),key=lambda n:r["val_CE"][n])
    row=dict(train_seed=seed,best_epoch=best+1,best_train_CE=r["train_CE"][best],best_val_CE=r["best_val_CE"],
             test_CE=r["test_CE"],epochs=r["epochs"],time_seconds=r["train_wall_seconds"],
             parameters=receipt["model_parameters"],pid=receipt["PID"],
             peak_allocated_MiB=r["gpu_peak_allocated"]/2**20,peak_reserved_MiB=r["gpu_peak_reserved"]/2**20,
             checkpoint_sha256=(p/"checkpoint.sha256").read_text().split()[0])
    rows.append(row)
assert len({r["checkpoint_sha256"] for r in rows})==3
with (root/"multiseed_training.csv").open("x",newline="") as f:
    w=csv.DictWriter(f,list(rows[0]))
    w.writeheader()
    w.writerows(rows)
