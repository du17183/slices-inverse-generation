"""P1.8 paths, immutable records and geometric/paired diagnostics."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from adjacency import graph
from geometry_common import TOLERANCES, detect
from periodic_graph_equivalence import equivalent
from periodic_graph_validator import edge_key
from physical_diagnostics import physical

ROOT=Path(__file__).resolve().parents[1]
PARENT=ROOT.parent
P16=PARENT/"p16_20261120"
P17=PARENT/"p17_20261120"
P15=PARENT/"p15_20261120"
OUT=ROOT/"results/p18"
TRAIN_GRID=(.10,.15,.20,.25,.30)
HELD_GRID=(.125,.175,.225,.275)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest() if hasattr(hashlib,"file_digest") else stream_digest(file)


def stream_digest(file):
    h=hashlib.sha256()
    while block:=file.read(1024*1024):
        h.update(block)
    return h.hexdigest()


def jsonable(x):
    if isinstance(x,(np.generic,np.ndarray)):
        return x.tolist()
    if isinstance(x,Path):
        return str(x)
    raise TypeError(type(x))


def put(path,data):
    with path.open("x") as file:
        json.dump(data,file,default=jsonable,allow_nan=False)


def store_csv(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x",newline="") as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load_manifest():
    return json.loads((OUT/"geometry_manifest.json").read_text())


def keys(g):
    return {edge_key(*e) for e in g.edges}


def topo(s,expected,classes=None):
    rows=[]
    for k,grid in (("reference",TRAIN_GRID),("held",HELD_GRID)):
        for tol in grid:
            g=graph(s,tol)
            present=keys(g)
            relation="EQUIVALENT" if g.symbols==expected.symbols and present==keys(expected) else equivalent(expected,g)
            row={"grid":k,"tol":tol,"relation":relation}
            if classes:
                for name in ("stable","critical","absent"):
                    tagged=classes[name]
                    row[name+"_retained"]=len(tagged&present)/len(tagged) if tagged else None
                    row[name+"_n"]=len(tagged)
            rows.append(row)
    return rows


def summary(s,expected,system,with_topology=False,classes=None):
    out=physical(s,large=True)
    for tol in TOLERANCES:
        d=detect(s,tol)
        key=f"{tol:.2f}"
        out[f"system_{key}"]=d["system"]
        out[f"space_group_{key}"]=d["group"]
        out[f"sym_status_{key}"]=d["status"]
        out[f"hit_{key}"]=None if d["system"] is None else d["system"]==system
        out[f"sg_hit_{key}"]=None if d["group"] is None else d["group"]==expected.space_group
    if with_topology:
        out.update(topology_summary(s,expected,classes))
    return out


def topology_summary(s,expected,classes=None):
    out={}
    try:
        ts=topo(s,expected,classes)
        for group in ("reference","held"):
            subset=[r for r in ts if r["grid"]==group]
            out["equiv_"+group]=sum(r["relation"]=="EQUIVALENT" for r in subset)/len(subset)
            out["unknown_"+group]=sum(r["relation"].startswith("INCONCLUSIVE") for r in subset)
        out["topology_rows"]=ts
        out["topology_status"]="PASS"
    except Exception as exc:
        out.update(topology_status="FAIL",topology_error=f"{type(exc).__name__}: {exc}")
    return out


def simple_summary(s,expected,system):
    from physical_diagnostics import geometry_guard
    out=geometry_guard(s)
    for tol in TOLERANCES:
        d=detect(s,tol)
        key=f"{tol:.2f}"
        out[f"system_{key}"]=d["system"]
        out[f"space_group_{key}"]=d["group"]
        out[f"sym_status_{key}"]=d["status"]
        out[f"hit_{key}"]=None if d["system"] is None else d["system"]==system
        out[f"sg_hit_{key}"]=None if d["group"] is None else d["group"]==expected.space_group
    return out


def compare_guard(ref,branch):
    state={"severe_added": bool(branch.get("severe_geometry") and not ref.get("severe_geometry")),
           "comparable":ref.get("physical_status")==branch.get("physical_status")=="PASS"}
    if state["comparable"]:
        mf=ref["OAMS_MaxF_eV_A"]
        de=branch["OAMS_energy_eV_atom"]-ref["OAMS_energy_eV_atom"]
        df=branch["OAMS_MaxF_eV_A"]-mf
        state.update(force_delta=df,energy_delta=de,force_guard_breach=df>max(.5,.2*mf),energy_guard_breach=de>.05)
    return state

def pilot_order(rows):
    losses={"M0-0006","M0-0146","M1-0069","M1-0104"}
    ordered=sorted(rows,key=lambda r:(r["candidate_id"] not in losses,
        hashlib.sha256(("P18-pilot:"+r["candidate_id"]).encode()).hexdigest()))
    return ordered[:12],ordered[12:]
