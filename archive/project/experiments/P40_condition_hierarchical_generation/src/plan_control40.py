"""Exploratory same-family controls for the predeclared plan analysis."""
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

root = Path(__file__).resolve().parents[1]
with (root / "data/data_features.csv").open() as stream:
    rows = list(csv.DictReader(stream))
train = [r for r in rows if r["split"] == "train"]
val = [r for r in rows if r["split"] != "train"]
assert (len(train), len(val)) == (1847, 238)
systems = tuple(sorted({r["system"] for r in train}))
assert len(systems) == 7
def features(dataset, use_energy):
    return np.array([[float(r["energy"]) if use_energy else 0., *[float(r["system"] == s) for s in systems]]
                     for r in dataset])

rng = np.random.default_rng(40181)
take = rng.integers(len(val), size=(10000, len(val)))
out = {}
for label in ("n_bin", "edge_bin"):
    y = np.array([int(r[label]) for r in train])
    z = np.array([int(r[label]) for r in val])
    raw = [LogisticRegression(C=1., max_iter=1500, random_state=40).fit(features(train, energy), y)
           .predict_proba(features(val, energy)) for energy in (False, True)]
    loss = [-np.log(p[np.arange(len(z)), z]) for p in raw]
    diff = loss[1] - loss[0]
    out[label] = {"n": len(z), "baseline_nll": float(loss[0].mean()), "conditional_nll": float(loss[1].mean()),
                  "delta": float(diff.mean()), "ci": np.quantile(diff[take].mean(1), [.025, .975]).tolist(),
                  "brier": [float(((p - np.eye(4)[z])**2).sum(1).mean()) for p in raw]}
(root / "data/same_family_plan_control.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out))
