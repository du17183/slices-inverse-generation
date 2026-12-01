"""P41's file, graph-event, and grouping contracts."""
from collections import Counter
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
P40 = EXP / "P40_condition_hierarchical_generation"
P30A = EXP / "P30_constrained_decoding"
P30B = EXP / "P30_constrained_curriculum"
VOCAB_PATH = EXP / "baseline_eform_seed42/vocab.json"
SIGNS = {"o": 0, "+": 1, "-": -1}
SYMS = ("triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic")


def sha(path):
    with Path(path).open("rb") as stream:
        d = hashlib.sha256()
        for buffer in iter(lambda: stream.read(1 << 20), b""):
            d.update(buffer)
        return d.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, rows):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def canonical_edge(u, v, delta):
    t = tuple(int(k) for k in delta)
    return min((int(u), int(v), t), (int(v), int(u), tuple(-k for k in t)))


def graph_counts(symbols, edges):
    translated = [tuple(SIGNS[x] for x in t) if isinstance(t,str) else tuple(t) for _,_,t in edges]
    pairs = [(int(u),int(v),t) for (u,v,_),t in zip(edges,translated,strict=True)]
    keys = {canonical_edge(*p) for p in pairs}
    n,e = len(symbols),len(pairs)
    assert all(0 <= end < n for u,v,_ in pairs for end in (u,v))
    cov = {end for u,v,_ in pairs for end in (u,v)}
    parallel = Counter((x,y) for x,y,_ in keys)
    return dict(n=n,edge_raw=e,edge_unique=len(keys),edge_native_unique=len({(u,v,t) if u<=v else (v,u,tuple(-k for k in t)) for u,v,t in pairs}),
                edge_periodic_raw=sum(any(t) for _,_,t in pairs),edge_periodic_unique=sum(any(t) for _,_,t in keys),
                raw_self_loops=sum(u==v for u,v,_ in pairs),zero_self_loops=sum(u==v and not any(t) for u,v,t in pairs),
                periodic_parallel_pairs=sum(m>1 for m in parallel.values()),covered=len(cov),
                density=e/n if n else None)


def buckets(n,density):
    return int(np.searchsorted([6,11,16],n)),int(np.searchsorted([3.,4.,5.],density))
