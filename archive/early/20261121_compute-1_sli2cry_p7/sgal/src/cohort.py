"""Select calibration, validation and hard cases without reading P7 outcomes."""
from collections import defaultdict, deque
import hashlib
import numpy as np

from pymatgen.core import Composition
from p7_common import ROOT,P6,P0,jsonl,read_json,write_json
from periodic_graph_validator import parse_text
import slices.core as core


def stable_id(ident):
    return hashlib.sha256(("P7-fixed-split-20261121:"+ident).encode()).hexdigest()


def main():
    picked=read_json(P6/"profiling/input_manifest.json")
    old={r["id"]:r for r in jsonl(P0/"amfr/profiling/full_stage12.jsonl")}
    actual={r["id"]:r for r in jsonl(P0/"amfr/profiling/cohort.jsonl")}
    test48=[r for r in picked if r["prototype"]]
    key=lambda formula: Composition(formula).reduced_composition.alphabetical_formula
    ban={key(r["formula"]) for r in test48}
    vals=[]
    lj={int(z):float(r) for z,r,_ in core.LJ_PARAMS_LIST}
    for row in picked:
        d=old[row["id"]]
        group=key(row["formula"])
        if group in ban or d["status"]!="HANDOFF" or d["timings"].get("lbfgs_nit") is None:
            continue
        p=d["stage1"]
        lat=np.asarray(p["lattice"]["matrix"])
        coords=np.asarray([s["abc"] for s in p["sites"]])
        graph=parse_text(actual[row["id"]]["SLICES"])
        edges={(min(i,j),max(i,j)) for i,j,_ in graph.edges}
        from pymatgen.core.periodic_table import Element
        zz=[Element(e).Z for e in graph.symbols]
        margins=[abs(np.linalg.norm((coords[i]-coords[j])@lat)-lj[zz[i]]) for i in range(len(coords))
                 for j in range(i+1,len(coords)) if (i,j) not in edges]
        vals.append({k:row[k] for k in ("id","n","split","system","seed","formula","sequence_sha256")}|
                    {"chemistry_group":group,"degree":row["max_degree"],"cond":float(np.linalg.cond(lat)),
                     "objective":d["timings"]["objective_final"],"nit":d["timings"]["lbfgs_nit"],
                     "stage1_cutoff_risk_proxy_A":min(margins,default=999.)})
    hard=[]
    metrics=("degree","cond","objective","nit","stage1_cutoff_risk_proxy_A")
    queue={m:deque(sorted(vals,key=lambda s:((1 if m==metrics[-1] else -1)*s[m],stable_id(s["id"])))) for m in metrics}
    for _ in range(8):
        for m in metrics:
            while queue[m][0]["chemistry_group"] in ban:
                queue[m].popleft()
            row=queue[m].popleft()
            ban.add(row["chemistry_group"])
            hard.append(row|{"hard_stratum":m})
    pools={}
    for lo in (1,6,11,16):
        pools[lo]=deque(sorted((r for r in vals if lo<=r["n"]<lo+5),key=lambda s:stable_id(s["id"])))
    def get(n):
        ret=[]
        for _ in range(n//4):
            for lo in pools:
                while pools[lo][0]["chemistry_group"] in ban:
                    pools[lo].popleft()
                r=pools[lo].popleft()
                ban.add(r["chemistry_group"])
                ret.append(r)
        return ret
    cal=get(32); validation=get(24)
    queued={"calibration":cal,"validation":validation,"independent_hard":hard,"paired_48":test48}
    assert len({r["id"] for a in queued.values() for r in a})==144
    write_json(ROOT/"calibration/cohort_manifest.json",queued)
    print({k:len(a) for k,a in queued.items()},flush=True,)

if __name__=="__main__":
    main()

