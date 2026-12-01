"""Frozen path and result I/O helpers for CPU-only P42."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
EXP = ROOT / "experiments"
DATA = HERE / "data"
P26 = EXP / "P26_dataset_reconstruction"
P27 = EXP / "P27_pretrain_transfer"
P28 = EXP / "P28_fudge_mbr"
P40 = EXP / "P40_condition_hierarchical_generation"
P41 = EXP / "P41_coarse_to_fine_generation"
P38 = EXP / "P38_token_level_diversity_attribution"
SEED = 42017


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def ssha(s):
    return hashlib.sha256(s.encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def dump(path, value):
    p = Path(path)
    t = p.with_suffix(".partial")
    t.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    t.replace(p)


def csvrows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def table(path, rows, columns=None):
    path=Path(path)
    temp=path.with_suffix(".partial")
    if columns is None:
        columns=list(dict.fromkeys(k for row in rows for k in row))
    with temp.open("w",newline="") as h:
        w=csv.DictWriter(h,fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def finite(value):
    return float(value) if np.isfinite(value) else None
