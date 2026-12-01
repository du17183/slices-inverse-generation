"""P2.0 independent paths and exact graph primitives from the protected tools."""
from collections import Counter,defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from pymatgen.core import Structure
from pymatgen.analysis.graphs import StructureGraph
from pymatgen.analysis.local_env import EconNN
from slices.core import SLICES

from p19_common import PARENT,P15,P16,P17,P18,gkeys,sha,jdump,save,store,graph_of
from periodic_graph_validator import Graph,edge_key,parse_text,graph_state

ROOT=Path(__file__).resolve().parents[1]
P19=PARENT/"p19_20261120"
OLD=P19/"results/p19"
OUT=ROOT/"results/p20"


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def old_orbits():
    with gzip.open(OLD/"orbit_dataset.jsonl.gz","rt") as f:
        return [json.loads(l) for l in f]


def stable_number(s,tol=.01):
    import spglib
    d=spglib.get_symmetry_dataset((s.lattice.matrix,s.frac_coords,s.atomic_numbers),
                                 symprec=tol,angle_tolerance=5)
    return int(d.number) if d is not None else None


def direct_graph(s,nn=None):
    finder=EconNN(tol=.2,cutoff=10.,cation_anion=False,use_fictive_radius=False) if nn is None else nn
    if not s.is_ordered:
        raise ValueError("nonunit or disordered site")
    _,_,_,d=s.get_neighbor_list(10.)
    if not len(d) or np.min(d)<=1e-8:
        raise ValueError("coincident sites or empty neighbor list")
    dg=StructureGraph.from_local_env_strategy(s,finder).graph
    return Graph([site.specie.symbol for site in s],
                 [edge_key(i,j,tuple(int(b-a) for a,b in zip(z.get("from_jimage",(0,0,0)),z["to_jimage"],strict=True)))
                  for i,j,z in dg.edges(data=True)])


def actual_encoder(s,encoder):
    def exact(cell):
        _,_,_,d=cell.get_neighbor_list(10.)
        if not len(d) or np.min(d)<=1e-8:
            raise ValueError("coincident sites or empty neighbor list")
        z,i,n,sg=encoder._crystal_graph_rep(cell)
        species=[site.specie.symbol for site in cell]
        native=Graph(species,[(int(x),int(y),tuple(map(int,shift))) for (x,y),shift in zip(i,n,strict=True)],sg)
        text=encoder.get_slices_by_strategy(4,species,i,n,sg)
        try:
            syntax=parse_text(text)
            error=None
        except Exception as exc:
            syntax=None
            error=f"{type(exc).__name__}: {exc}"
        return cell,native,syntax,text,error
    return encoder._run_with_primitive_fallback(s,exact)
