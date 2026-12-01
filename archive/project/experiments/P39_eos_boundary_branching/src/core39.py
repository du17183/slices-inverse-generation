"""P39 frozen runtime, conditional C2 distribution, and exact prefix identities."""
from pathlib import Path
import hashlib
import json

import numpy as np
import torch

from core38 import EOS,BOS,STOI,VOCAB,N,WINDOW,ROOT,P26,csv_out,digest,dump,read,probabilities
from constraints import Grammar
from mask30 import Masks
from prefix_graph import PrefixGraph
from policy33 import Cursor
from readout28 import decode_completion

HERE=Path(__file__).resolve().parents[1]
DATA,RUN=HERE/"data",HERE/"runs"
OLD=HERE.parent/"P38_token_level_diversity_attribution"
TASKS=("eform","bandgap","joint")
ARMS=("B0","B1","B2","B3")
SYSTEMS=("triclinic","monoclinic","orthorhombic","tetragonal","trigonal","hexagonal","cubic")
TARGETS={"eform":{"formation_energy_per_atom":-1.},"bandgap":{"band_gap":2.},
         "joint":{"formation_energy_per_atom":-1.,"band_gap":2.}}


def hash_record(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def seed_for(*ids):
    return int(hash_record(["P39_EBBD_v1",*ids])[:15],16)


def prefix_identity(row,ids):
    return hash_record([row["checkpoint"],row["condition"],row["target_system"],ids])


def conditioned(p):
    p=np.asarray(p,dtype=float).copy()
    if p.shape!=(N,) or not np.isfinite(p).all() or min(p)<0 or abs(p.sum()-1)>2e-6:
        raise ValueError("Invalid frozen sampling probabilities")
    if p[EOS]<=0:
        raise ValueError("EOS absent from sampling support")
    p[EOS]=0
    total=p.sum()
    if total<=0:
        raise ValueError("Continue mass is zero")
    return p/total


def draw(p,u):
    support=np.flatnonzero(p>0)
    if not len(support) or not 0<=u<1:
        raise ValueError("Cannot sample empty support or undefined uniform")
    cdf=np.cumsum(p[support],dtype=np.float64)
    j=int(np.searchsorted(cdf,u*cdf[-1],side="right"))
    return int(support[min(j,len(support)-1)])


def make_cursor(g,ids):
    c=Cursor(g)
    for v in ids:
        c.push(v)
    return c


def state_for(g,c):
    graph=PrefixGraph(g,distances=False)
    for i in c.ids:
        graph.feed(VOCAB[i])
    assert graph.lex.phase==c.phase and graph.lex.keys==c.keys and graph.current_cov==c.covered
    return dict(phase=c.phase,n=c.n,header=c.header,coverage=sorted(c.covered),partial=list(graph.partial),
                edge_count=len(graph.edges),edges=graph.edges,components=graph.components,
                duplicate_count=c.duplicates,eos_legal=c.ready(2),species=graph.symbols)


def parse_boundary(g,c):
    g.parser.from_SLICES(" ".join(VOCAB[v] for v in c.ids),strategy=4,fix_duplicate_edge=False)
    nodes=len(g.parser.atom_types)
    edges=g.parser.edge_indices.tolist()
    if nodes!=c.n or set(x for pair in edges for x in pair)!=c.covered:
        raise ValueError("Official graph disagrees on boundary coverage")
    return nodes,len(edges)


def package(row,arm,ids,seed,rep,dead=None):
    assert len(ids)<=WINDOW and EOS not in ids[:-1]
    padding=ids+[EOS]*(WINDOW-len(ids)) if ids and ids[-1]==EOS else ids
    body,end,status=decode_completion(padding)
    sample=f"{row['unit_id']}:{arm}:{rep}"
    n=row["index"]*2+rep
    reconst=seed_for(row["unit_id"],"structure",rep)%(2**32-1)
    return dict(sample_id=sample,unit_id=row["unit_id"],candidate_id=n,task=row["task"],train_seed=row["train_seed"],
                block=row["block"],checkpoint=row["checkpoint"],weight_sha=row["weight_sha"],decoder="C2",arm=arm,
                branch=("STOP" if rep==0 else "CONTINUE") if arm=="B2" else f"draw{rep}",
                parent_request_id=row["parent_request_id"],condition_id=row["condition_id"],condition=row["condition"],
                target_system=row["target_system"],prefix_id=row["prefix_id"] if arm in ("B1","B2") else None,
                token_ids=padding,first_eos=end,slices=body or "",readout_status=status,decode_this=True,
                generated_positions=len(ids),prefix_positions=len(row["ids"]) if arm in ("B1","B2") else 0,
                dead_step=dead,rng_seed=reconst-n,reconstruction_seed=reconst,sampling_rng_seed=seed,replicate=rep)
