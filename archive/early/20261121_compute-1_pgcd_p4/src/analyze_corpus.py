"""Audit frozen strings and re-build each CIF with the four upstream graph rules."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import warnings
import time

import numpy as np
from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from slices.core import SLICES
from periodic_graph_validator import parse_text
from prefix_graph_state import VoltageGraph
from exact_rank import analyze
from networkx import __version__ as networkx_version

root = Path(os.environ["P4"])
bank = Path(os.environ["BANK"])
up = bank/"upstream/MatterGPT"
splits = bank/"p15_20261120/configs"
manifest = json.loads((splits/"split_manifest_v2.json").read_text())
config = json.loads((root/"src/contract.json").read_text())
vocab_file = up/"1_train_generate/model/eform_bandgap_vocab.json"
words = json.loads(vocab_file.read_text())["stoi"]
cif_file = up/"0_dataset/cifs_filtered.json"
cifs = json.loads(cif_file.read_text())
assert len(words)==183 and manifest["block_size"]==415
methods = config["neighbor_scope"]
parser = None
neighbors = {}


def digest(text):
    return sha256(text.encode()).hexdigest()



def independent_metrics(symbols, edges):
    graph = analyze(len(symbols),edges)
    uf = VoltageGraph()
    for _ in symbols:
        uf.atom()
    for edge in edges:
        uf.edge(*edge)
    assert (graph["rank_global"], graph["n_components"]) == (uf.rank,uf.components), (symbols,edges)
    degrees=Counter(k for i,j,_ in edges for k in (i,j))
    graph["degree_hist"] = dict(Counter(degrees[i] for i in range(len(symbols))))
    graph["bond_element_pairs"] = dict(Counter("-".join(sorted((symbols[i],symbols[j]))) for i,j,_ in edges))
    for component in graph["components"]:
        component.pop("cycle_vectors")
        component.pop("nodes")
    return graph


def initialize():
    global parser, neighbors
    parser = SLICES(relax_model="none")
    neighbors = {method:SLICES(graph_method=method,relax_model="none") for method in methods}


def locked_check(text):
    saved = np.random.get_state()
    try:
        np.random.seed(int(digest(text)[:8],16))
        return bool(parser.check_SLICES(text,4,dupli_check=True))
    finally:
        np.random.set_state(saved)


def one(task):
    fold, ident, row, native_check, historical_strict = task
    txt=row["SLICES"].strip()
    g=parse_text(txt)
    parser.from_SLICES(txt,4,fix_duplicate_edge=False)
    native_edges = [(int(i),int(j),tuple(map(int,shift)))
                    for (i,j),shift in zip(parser.edge_indices,parser.to_jimages,strict=True)]
    assert list(parser.atom_symbols)==g.symbols and native_edges == g.edges, ident
    graph = independent_metrics(g.symbols,g.edges)
    original = cifs[ident]["cif"]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("once")
        s=Structure.from_str(original,fmt="cif")
        symmetry = {}
        try:
            primary=SpacegroupAnalyzer(s,symprec=.01)
            equivalent=primary.get_symmetrized_structure()
            symmetry={"space_group":primary.get_space_group_number(),
                      "wyckoff":"|".join(sorted(equivalent.wyckoff_symbols))}
        except Exception as error:
            symmetry["error"]=f"{type(error).__name__}: {error}"
    symbols=[site.specie.symbol for site in s]
    elements=Counter(symbols)
    composition=s.composition.element_composition
    anonymized=composition.anonymized_formula
    prototype=f"{anonymized}/{symmetry.get('space_group','?')}/{symmetry.get('wyckoff','?')}"
    data={"id":ident,"split":fold,"cif_sha256":digest(original),"slices_sha256":digest(txt),
          "tokens":len(txt.split()),"formation_energy_per_atom":float(row["formation_energy_per_atom"]),
          "band_gap":float(row["band_gap"]),"crystal_system":row["crystal_system"],
          "encoded_space_group":g.space_group,"chem_system":"-".join(sorted(elements)),
          "reduced_formula":composition.reduced_formula,"prototype_proxy":prototype,
          "prototype_complete":all(k in symmetry for k in ("space_group","wyckoff")),
          "n_atoms_SLICES":len(g.symbols),"n_atoms_CIF":len(s),"elements":dict(elements),
          "symmetry":symmetry,"cif_warning_count":len(w),"historical_strict":historical_strict,
          "official":graph,"alternatives":{}}
    for method,obj in neighbors.items():
        start=time.monotonic()
        try:
            with warnings.catch_warnings(record=True) as notices:
                warnings.simplefilter("once")
                sg=obj.structure2structure_graph(s)
            edges=[]
            for u,v,d in sg.graph.edges(data=True):
                shift = tuple(int(x)-int(y) for x,y in zip(d["to_jimage"],d.get("from_jimage",(0,0,0)),strict=True))
                edges.append((u,v,shift))
        except Exception as error:
            data["alternatives"][method]={"status":"ERROR","error":f"{type(error).__name__}: {error}",
                                           "seconds":time.monotonic()-start}
            continue
        details=independent_metrics(symbols,edges)
        encodable=bool(edges) and not any(abs(d)>1 for _,_,t in edges for d in t)
        details.update(status="OK",encodable_without_clipping=encodable,warnings=len(notices))
        if native_check and encodable:
            serialized=obj.get_slices4(symbols,[(u,v) for u,v,_ in edges],[t for _,_,t in edges],None)
            details["native_strict_on_fixed_subset"]=locked_check(serialized.strip())
        else:
            details["native_strict_on_fixed_subset"]=None
        details["seconds"]=time.monotonic()-start
        data["alternatives"][method]=details
    return data


def main():
    assert (root/"periodic_rank/math_validation.json").is_file()
    previous={}
    receipt = Path(os.environ["P1"])/"pgcd/results/prefix_rows.jsonl"
    for line in receipt.read_text().splitlines():
        d=json.loads(line)
        previous[d["split"],d["source_line"]-2]=d
    old={}
    for fold in ("train","val"):
        with (up/f"0_dataset/{fold}_data.csv").open() as f:
            old[fold]=list(csv.DictReader(f))
    tasks=[]
    for fold,n in manifest["per_split"].items():
        with (splits/f"{fold}.csv").open() as f:
            entries=list(csv.DictReader(f))
        groups=[g for g in manifest["groups"] if g["split"]==fold]
        assert len(groups)==len(entries)==n
        fixed_subset=set(sorted((g["representative"] for g in groups),key=lambda k:digest(f"native:P4:{k}"))[:16])
        for grp,row in zip(groups,entries,strict=True):
            ident=grp["representative"]
            _,oldfold,j=next(alias for alias in grp["original_alias_rows"] if alias[0]==ident)
            assert row==old[oldfold][j] and digest(row["SLICES"]) and set(row["SLICES"].strip().split())<=words.keys()
            assert len(row["SLICES"].strip().split())<=415
            tasks.append((fold,ident,row,ident in fixed_subset,previous[oldfold,j]["strict"]))
    print("Input fold counts",Counter(t[0] for t in tasks),flush=True)
    with (root/"periodic_rank/structures.jsonl").open("x",buffering=1) as f:
        with ProcessPoolExecutor(max_workers=4, initializer=initialize) as pool:
            for i,res in enumerate(pool.map(one,tasks,chunksize=6),1):
                f.write(json.dumps(res,allow_nan=False)+"\n")
                if i%150==0:
                    print("Audited",i,flush=True)
    paths=[cif_file,vocab_file,splits/"split_manifest_v2.json",*(splits/f"{k}.csv" for k in ("train","val","test"))]
    with (root/"audit/dataset_manifest.json").open("x") as f:
        json.dump({"folds":manifest["per_split"],"total":len(tasks),"inputs":{str(p):sha256(p.read_bytes()).hexdigest() for p in paths},
                   "networkx":networkx_version,"source":"94ef8e079b69c37138159805e3c701b8df87a5d7"},f,indent=2)


if __name__=="__main__":
    main()
