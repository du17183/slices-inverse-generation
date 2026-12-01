"""Periodic graph exposure on comparable quotient cells, with explicit unknowns."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import sys
import warnings

from pymatgen.analysis.local_env import CrystalNN
from pymatgen.core import Structure

from data76r import DATA, OUT, ROOT, composition_bin, csv_save, save

P10=ROOT.parent/"experiments/20261121_compute-1_mattergpt_p10/src"
sys.path.insert(0,str(P10))
from voltage_graph import Graph, equivalent


def encode(s):
    nn=CrystalNN(porous_adjustment=False,weighted_cn=True)
    no_charge=s.copy()
    no_charge.remove_oxidation_states()
    bonds=nn.get_bonded_structure(no_charge)
    edges=[]
    for a,b,d in bonds.graph.edges(data=True):
        anchor=d.get("from_jimage",(0,0,0))
        offset=tuple(y-x for x,y in zip(anchor,d["to_jimage"],strict=True))
        edges.append((a,b,offset))
    return Graph.from_edges([site.specie.symbol for site in no_charge],edges)


def inspect(comp,local,refs):
    warnings.filterwarnings("ignore",module="pymatgen")
    trials=[]
    errors=[]
    by_cell=defaultdict(list)
    for k,scope,text in refs:
        s=Structure.from_dict(text)
        by_cell[len(s)].append((k,scope,s))
    cache={}
    for r in local:
        material=r["material"]
        s=Structure.from_dict(r["structure"])
        candidates=by_cell[len(s)]
        if not candidates:
            continue
        try:
            graph=encode(s)
        except (ValueError,KeyError,RuntimeError,TypeError) as err:
            errors.append((material,repr(err)))
            continue
        for k,scope,ref in candidates:
            if k not in cache:
                try:
                    cache[k]=encode(ref)
                except (ValueError,KeyError,RuntimeError,TypeError) as err:
                    cache[k]=None
                    errors.append((k,repr(err)))
            trial=cache[k]
            if trial is None:
                status="REFERENCE_GRAPH_UNRESOLVED"
            elif graph.bucket!=trial.bucket:
                status="DIFFERENT"
            else:
                status=equivalent(graph,trial).verdict
            trials.append(dict(material=material,reference=k,scope=scope,status=status,sites=len(s)))
    return trials,errors


def main():
    d=defaultdict(list)
    refs=defaultdict(list)
    for line in (DATA/"evaluation_structures.jsonl").open():
        row=json.loads(line)
        d[composition_bin(row["formula"])].append(row)
    with gzip.open(DATA/"relevant_reference_bank.jsonl.gz","rt") as f:
        for line in f:
            r=json.loads(line)
            key=tuple(tuple(kv) for kv in r["formula"])
            if key in d:
                refs[key].append((r["material"],r["scope"],r["structure"]))
    with ProcessPoolExecutor(max_workers=10) as pool:
        jobs=[pool.submit(inspect,f,r,refs[f]) for f,r in d.items() if refs[f]]
        outcomes=[x.result() for x in jobs]
    rows=[r for values,_ in outcomes for r in values]
    errors=[r for _,values in outcomes for r in values]
    csv_save("provenance/e2_exposure_pairs.csv",rows)
    save("provenance/e2_exposure_summary.json",dict(counts=Counter(r["status"] for r in rows),
         tested_materials=len({r["material"] for r in rows}), errors=errors, scope="same composition and sites only; E3 filters all reference sizes using frozen primitive-cell search"))
    print(len(rows),Counter(r["status"] for r in rows),flush=True)


if __name__=="__main__":
    main()
