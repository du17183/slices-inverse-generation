"""Paths, hashes and periodic graph primitives for P1.9."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from periodic_graph_validator import Graph, edge_key

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT.parent
P15=PARENT/"p15_20261120"
P16=PARENT/"p16_20261120"
P17=PARENT/"p17_20261120"
P18=PARENT/"p18_20261120"
OUT=ROOT/"results/p19"
CIFS=PARENT/"upstream/MatterGPT/0_dataset/cifs_filtered.json"
SPLIT=P15/"configs/split_manifest_v2.json"


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        while b:=f.read(1024*1024):
            h.update(b)
    return h.hexdigest()


def jsonable(x):
    if isinstance(x,(np.ndarray,np.generic)):
        return x.tolist()
    if isinstance(x,Path):
        return str(x)
    raise TypeError(type(x))


def jdump(data):
    return json.dumps(data,default=jsonable,allow_nan=False,separators=(",",":"))


def save(path,record):
    with path.open("x") as f:
        f.write(jdump(record)+"\n")


def store(path,rows):
    with path.open("x",newline="") as f:
        writer=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def gkeys(graph):
    return {edge_key(a,b,tuple(n)) for a,b,n in graph.edges}


def graph_of(row,colored=True):
    return Graph(row["symbols"] if colored else ["X"]*len(row["symbols"]),
                 [(i,j,tuple(n)) for i,j,n in row["edges"]])
