"""Deterministic composition and SLICES features with prefix-only access."""
from collections import Counter
import re

import numpy as np
from pymatgen.core import Element

from io28 import VOCAB

ELEMENTS={w:Element(w).Z for w in VOCAB if re.fullmatch(r"[A-Z][a-z]?",w) and Element.is_valid_symbol(w)}
ATOMS=tuple(ELEMENTS)
EDGE=re.compile(r"[+o-]{3}")


def atom_header(words):
    found=[]
    for w in words:
        if w.isascii() and w.isdecimal():
            break
        if w in ELEMENTS:
            found.append(w)
    return found


def base(words,mode):
    atoms=atom_header(words)
    n=len(atoms)
    cnt=Counter(atoms)
    frac=[cnt[e]/max(n,1) for e in ATOMS]
    comp=frac+[n,len(cnt)]
    if mode=="composition":
        return comp
    if mode=="prefix_length":
        return [*comp,len(words)]
    shifts=[w for w in words if EDGE.fullmatch(w)]
    begin=next((i for i,w in enumerate(words) if w.isdecimal()),len(words))
    tokens=words[begin:]
    edges=[tokens[i:i+3] for i in range(0,len(tokens)-2,3)]
    good=[(int(a),int(b),v) for a,b,v in edges if a.isdecimal() and b.isdecimal() and EDGE.fullmatch(v)]
    loops=sum(a==b for a,b,_ in good)
    cover=len({x for a,b,_ in good for x in (a,b)})
    return [*comp,len(words),len(shifts),len(good),len(set(good)),cover,loops,*[sum(x[k]!="o" for x in shifts) for k in range(3)]]


def vectorize(records,mode):
    return np.array([base(r["SLICES"].split(),mode) for r in records],dtype=np.float32)
