"""Explicit periodic-edge witnesses for fixed-cell, ordered periodic graphs."""
from collections import Counter
from itertools import product
from dataclasses import dataclass
import sys
from pathlib import Path

import networkx as nx
import numpy as np
from sympy import Matrix

P10 = Path(__file__).resolve().parents[4] / "experiments/20261121_compute-1_mattergpt_p10/src"
sys.path.insert(0,str(P10))
from voltage_graph import (Graph, centroid_normal_form, choose_anchors,
                           candidate_voltages, row_lattice)


def edge_array(graph):
    return [[i,j,list(v)] for i,j,v in graph.edges]


def extract_from_decoder(decoder, text):
    decoder.from_SLICES(text,strategy=4,fix_duplicate_edge=True)
    return Graph.from_edges(decoder.atom_symbols,
          [(int(i),int(j),t) for (i,j),t in zip(decoder.edge_indices,decoder.to_jimages,strict=True)])


def extract_from_geometry(decoder, structure):
    sg=decoder.structure2structure_graph(structure)
    entries=[]
    for i,j,data in sg.graph.edges(data=True):
        a,b=data.get("from_jimage",(0,0,0)),data["to_jimage"]
        t=tuple(int(q)-int(p) for p,q in zip(a,b,strict=True))
        entries.append((i,j,t))
    return Graph.from_edges([s.specie.symbol for s in structure],entries)


def inv_u(u):
    out=Matrix(u).inv()
    if any(x.q!=1 for x in out):
        raise ValueError("Non-unimodular integer map")
    return np.asarray(out.tolist(),dtype=np.int64)


def int_det(a):
    return int(Matrix(a).det())


def map_key(e):
    i,j,v=e
    return min((i,j,v),(j,i,tuple(-x for x in v)))


def witness_for(a,b,permutation,u):
    """With row vectors and target ordering, t_b = t_a U + k_j - k_i."""
    perm=tuple(map(int,permutation))
    matched=b.relabel(perm)
    if a.symbols!=matched.symbols or a.bundles.keys()!=matched.bundles.keys():
        return None
    diffs={}
    for pair,left in a.bundles.items():
        right=matched.bundles[pair]
        if len(left)!=len(right):
            return None
        if pair[0]==pair[1]:
            continue
        # Each parallel bundle is translated by the same integer offset.
        offsets=np.sum(np.asarray(right),0)-np.sum(np.asarray(left)@u,0)
        if np.any(offsets%len(left)):
            return None
        diffs[pair]=offsets//len(left)
    adj={i:[] for i in range(len(a.symbols))}
    for (i,j),delta in diffs.items():
        adj[i].append((j,delta));adj[j].append((i,-delta))
    shift={}
    for root in adj:
        if root in shift:
            continue
        shift[root]=np.zeros(3,dtype=int)
        queue=[root]
        for i in queue:
            for j,d in adj[i]:
                trial=shift[i]+d
                if j in shift:
                    if not np.array_equal(shift[j],trial):
                        return None
                else:
                    shift[j]=trial
                    queue.append(j)
    expected=Counter(map_key((i,j,tuple(map(int,np.asarray(v)@u+shift[j]-shift[i]))))
                     for i,j,v in a.edges)
    if expected!=Counter(matched.edges):
        return None
    return (perm,tuple(tuple(map(int,x)) for x in u),tuple(tuple(map(int,shift[i])) for i in adj))


@dataclass
class WitnessSearch:
    state: str
    maps: list
    skeleton_maps: int = 0
    basis_attempts: int = 0
    proper_count: int = 0


def enumerate_witnesses(a,b,limit_maps=3000,limit_candidates=20000,limit_witness=256):
    """Reuse P10's integer anchors. Enumerate complete, right-handed mapping candidates."""
    if a.bucket!=b.bucket or sorted(a.symbols)!=sorted(b.symbols):
        return WitnessSearch("NO_EDGE_ISOMORPHISM",[])
    normal=centroid_normal_form(a)
    basis,origins=choose_anchors(normal)
    if len(basis)!=3:
        return WitnessSearch("LOW_RANK",[])
    if not nx.is_connected(a.skeleton):
        return WitnessSearch("DISCONNECTED_GAUGE",[])
    leftinv=Matrix(basis).inv()
    hnf=row_lattice(basis)
    gm=nx.algorithms.isomorphism.GraphMatcher(a.skeleton,b.skeleton,
             node_match=lambda x,y:x["color"]==y["color"],edge_match=lambda x,y:x["m"]==y["m"])
    w=set()
    maps,tests=0,0
    for mapping in gm.isomorphisms_iter():
        if maps>=limit_maps:
            return finish("CAP",w,maps,tests)
        maps+=1
        perm=tuple(mapping[i] for i in range(len(a.symbols)))
        b_norm=centroid_normal_form(b.relabel(perm))
        matches=(candidate_voltages(b_norm[pair],pair[0]==pair[1]) for pair in origins)
        for b_basis in product(*matches):
            if tests>=limit_candidates:
                return finish("CAP",w,maps,tests)
            tests+=1
            mat=Matrix(b_basis)
            if mat.det()==0 or row_lattice(b_basis)!=hnf:
                continue
            u=leftinv@mat
            if any(x.q!=1 for x in u) or abs(u.det())!=1:
                continue
            cert=witness_for(a,b,perm,np.asarray(u.tolist(),dtype=np.int64))
            if cert is not None and cert not in w:
                if len(w)>=limit_witness:
                    return finish("CAP",w,maps,tests)
                w.add(cert)
    return finish("COMPLETE" if w else "NO_VOLTAGE_WITNESS",w,maps,tests)


def finish(state,records,nm,na):
    maps=sorted(records,key=lambda w:(int_det(w[1])<0,w))
    return WitnessSearch(state,maps,nm,na,sum(int_det(w[1])==1 for w in maps))


def align_ref(cell, frac, cert):
    perm,u,k=cert
    m=np.asarray(u,dtype=int)
    return m@cell, (frac[list(perm)]+np.asarray(k))@inv_u(m)


def wrap_voltage(frac, graph):
    f=np.asarray(frac,dtype=float)
    shift=np.floor(f).astype(np.int64)
    new=Graph.from_edges(graph.symbols,[(i,j,tuple(np.asarray(t)+shift[j]-shift[i])) for i,j,t in graph.edges])
    return f-shift,new,shift


def vectors(frac,cell,graph):
    return np.array([(frac[j]-frac[i]+v)@cell for i,j,v in graph.edges])


def minimum_periodic_length(lattice, delta):
    # True minimum image in a general skew cell; component-wise round is not sufficient.
    return float(lattice.get_distance_and_image(np.zeros(3),np.asarray(delta))[0])


def restore_cif_order(exported, reference, tolerance=1e-7):
    """Verify roundtrip with the authoritative serialized node order, no RMSD fitting."""
    if len(exported)!=len(reference):
        raise ValueError("CIF site count changed")
    p=[]
    for a in reference:
        candidates=[]
        for j,b in enumerate(exported):
            displacement=(a.frac_coords-b.frac_coords+.5)%1-.5
            if a.species==b.species and np.max(np.abs(displacement))<=tolerance:
                candidates.append(j)
        if len(candidates)!=1:
            raise ValueError("CIF roundtrip site missing or ambiguous")
        p.append(candidates[0])
    if len(set(p))!=len(p):
        raise ValueError("CIF roundtrip correspondence is not one-to-one")
    return p
