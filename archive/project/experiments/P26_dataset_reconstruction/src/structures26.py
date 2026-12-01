"""Frozen structural identity and source-CIF checks without energy evaluation."""
from collections import defaultdict
import json
import math
import re
import warnings

import numpy as np
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Element, Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from slices.core import SLICES
from audit_alex import split_graph

from io26 import CONTRACT,FROZEN,MINI,MP,SPLITS,ROOT,load,rows,text_sha

warnings.filterwarnings("ignore",message="Issues encountered while parsing CIF")
VOCAB=set(load(FROZEN/"splits/split_manifest_v2.json")["vocab"])
NATIVE=None


def molecule(cif):
    s=Structure.from_str(cif,fmt="cif")
    if not s.is_ordered or len(s)==0:
        raise ValueError("disordered or empty structure")
    if s.volume<=0 or not np.isfinite(s.frac_coords).all() or not np.isfinite(s.lattice.matrix).all():
        raise ValueError("invalid coordinates or cell")
    return s


def composition_key(composition):
    component=composition.element_composition.fractional_composition
    return tuple(sorted((e.symbol,round(n,10)) for e,n in component.items()))


def comparable(row):
    identity,cif=row
    try:
        s=molecule(cif)
    except (ValueError,ArithmeticError,TypeError,IndexError) as e:
        return identity,None,repr(e)
    return identity,s,None


def comparator():
    return StructureMatcher(**CONTRACT["matcher"])


def pair(matcher,a,b):
    forward=bool(matcher.fit(a,b))
    reverse=bool(matcher.fit(b,a))
    return "MATCH" if forward and reverse else ("ONE_DIRECTION" if forward!=reverse else "DISTINCT")


def native_model():
    global NATIVE
    if NATIVE is None:
        NATIVE=SLICES(graph_method="econnn",relax_model="none")
    return NATIVE


def inspect(text,structure):
    """Exact lexical check followed by a native graph/embedding preflight."""
    d=native_model()
    words=text.split()
    if len(words)>414 or len(words)==0 or not set(words)<=VOCAB or {"<",">"}&set(words):
        return "VOCAB_OR_WINDOW"
    try:
        elem,edges,_=split_graph(text)
    except (ValueError,KeyError,StopIteration,IndexError):
        return "LEXICAL_REJECTED"
    # split_graph returns elements in sequence order.
    direct={i:elem.count(i) for i in set(elem)}
    expected=structure.composition.element_composition
    signature=tuple(sorted((Element.from_Z(k).symbol,round(v/len(elem),10)) for k,v in direct.items()))
    if signature != composition_key(expected):
        return "STRUCTURE_COMPOSITION_MISMATCH"
    if len(elem)>20:
        return "NODE_WINDOW"
    coverage={vertex for edge in edges for vertex in edge[:2]}
    if len(coverage)!=len(elem):
        return "UNCOVERED_NODE"
    np.random.seed(CONTRACT["native_graph"]["rng_seed"])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if not d.check_SLICES(text,strategy=4,dupli_check=False,graph_rank_check=True):
                return "NATIVE_GRAPH_REJECTED"
    except (ValueError,RuntimeError,ArithmeticError,KeyError,IndexError,AttributeError) as e:
        return "NATIVE_GRAPH_ERROR:"+type(e).__name__
    return "PASS"


def encode_item(entry):
    identity, s, stored = entry
    if stored is not None:
        t=stored
    else:
        try:
            encoder=native_model()
            atoms,edges,images,sg=encoder.structure2crystal_graph_rep(s)
            if np.any(np.abs(images)>1):
                return identity,"NONUNIT_IMAGE_UNREPRESENTABLE",None,None
            t=encoder.get_slices_by_strategy(4,[Element.from_Z(i).symbol for i in atoms],edges,images,sg).strip()
        except (IndexError,ValueError,RuntimeError,ArithmeticError,LookupError,AttributeError,TypeError) as e:
            return identity, "ENCODE_ERROR:"+type(e).__name__, None, repr(e)
    result=inspect(t,s)
    return identity,result,t,None


def checked_source_tables():
    raw=load(FROZEN/"raw/cifs_filtered.json")
    mapping=rows(FROZEN/"metadata/structure_groups.csv")
    frozen={}
    for split in SPLITS:
        seq=rows(FROZEN/"splits"/f"{split}.csv")
        joined=sorted((r for r in mapping if r["split"]==split),key=lambda r:int(r["row"]))
        assert len(joined)==len(seq)
        for j,(r,terms) in enumerate(zip(joined,seq,strict=True)):
            assert j==int(r["row"])
            i=int(r["source_cif_index"])
            assert r["group_id"]==f"cif_{i:04}"
            for attr in ("formation_energy_per_atom","band_gap"):
                assert abs(float(terms[attr])-float(raw[i][attr]))<=1e-10
            frozen[f"F:{split}:{j}"]=dict(terms,**r,cif=raw[i]["cif"])
    source={}
    for split in SPLITS:
        tab=rows(MP/f"{split}.csv")
        for i,r in enumerate(tab):
            assert re.fullmatch(r"(?:mp|mvc)-[0-9]+",r["material_id"]),r["material_id"]
            source[f"M:{split}:{i}"]=dict(r,source_split=split,source_row=i)
    mini={f"m:{j}":r for j,r in enumerate(rows(MINI))}
    return raw,frozen,source,mini
