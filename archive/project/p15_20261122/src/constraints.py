"""Strategy-4 finite state decoding with a token-budget lower bound for node coverage."""
from collections import defaultdict
from functools import lru_cache
from itertools import product

import numpy as np
from pymatgen.core import Element
from slices.core import SLICES
from slices.utils_wyckoff import get_space_group_num_from_letter_enc, sg_encoding

ELEMENTS={str(e) for e in Element}
LABELS={"".join(x) for x in product("-o+",repeat=3)}


def normalized(u,v,image):
    return (u,v,image) if u<=v else (v,u,image.translate(str.maketrans("+-","-+")))


class Grammar:
    def __init__(self, stoi):
        self.stoi=stoi
        self.itos={i:w for w,i in stoi.items()}
        self.elements=set(stoi)&ELEMENTS
        self.indices={w:int(w) for w in stoi if w.isascii() and w.isdecimal() and str(int(w))==w}
        if set(self.indices.values())!=set(range(len(self.indices))):
            raise ValueError("The coverage proof requires a contiguous frozen endpoint vocabulary")
        self.labels=set(stoi)&LABELS
        self.headers={""}
        for entry in sg_encoding.values():
            enc=entry["enc"]
            opts=[{ch} for ch in enc]
            if enc[0] in "01":
                opts[0].add("o" if enc[0]=="0" else "+")
            if enc[1].isdigit():
                opts[1].add(chr(ord("z")-int(enc[1])))
            if enc[-1]=="0":
                opts[-1].add("o")
            if len(enc)>=4 and enc[-4]=="1":
                opts[-4].add("+")
            for v in product(*opts):
                s="".join(v)
                try:
                    get_space_group_num_from_letter_enc(s)
                except ValueError:
                    continue
                self.headers.add(s)
        self.header_children=defaultdict(set)
        self.header_distance={}
        header_words=set(stoi)-self.elements-{"<",">"}
        for word in self.headers:
            self.header_distance[word]=0
        all_prefixes={s[:i] for s in self.headers for i in range(len(s)+1)}
        for p in sorted(all_prefixes,key=len,reverse=True):
            children={w for w in header_words if p+w in self.header_distance}
            if children:
                self.header_children[p]=children
                if p not in self.header_distance:
                    self.header_distance[p]=1+min(self.header_distance[p+w] for w in children)
        self.parser=SLICES(relax_model="none")

    @lru_cache(maxsize=8192)
    def native(self,text):
        # Match the P14 endpoint checker. Keep NumPy sampler state independent of checks.
        original=np.random.get_state()
        try:
            np.random.seed(251122)
            return bool(self.parser.check_SLICES(text,strategy=4,dupli_check=False))
        finally:
            np.random.set_state(original)


class State:
    def __init__(self,grammar):
        self.g=grammar
        self.phase="header"
        self.header=""
        self.n=0
        self.covered=set()
        self.words=[]
        self.u=self.v=None
        self.keys=set()
        self.duplicates=0

    def append(self,w):
        if self.phase in ("ended","unknown"):
            return
        if w=="<":
            self.phase="ended"
            return
        self.words.append(w)
        if self.phase=="header":
            if w in self.g.elements and self.header in self.g.headers:
                self.n=1
                self.phase="atoms"
            elif w in self.g.header_children[self.header]:
                self.header+=w
            else:
                self.phase="unknown"
        elif self.phase=="atoms" and w in self.g.elements:
            self.n+=1
        elif self.phase in ("atoms","edge") and w in self.g.indices and self.g.indices[w]<self.n:
            self.u=self.g.indices[w]
            self.phase="second"
        elif self.phase=="second" and w in self.g.indices and self.g.indices[w]<self.n:
            self.v=self.g.indices[w]
            self.phase="image"
        elif self.phase=="image" and w in self.g.labels:
            e=normalized(self.u,self.v,w)
            self.duplicates+=e in self.keys
            self.keys.add(e)
            self.covered.update((self.u,self.v))
            self.phase="edge"
        else:
            self.phase="unknown"

    def ready(self,arm):
        if self.phase!="edge" or len(self.covered)!=self.n:
            return False
        return arm==2 or self.g.native(" ".join(self.words))

    def edge_bound(self,missing,slots_before_partial=0,partial_tokens=0):
        free=max(missing-slots_before_partial,0)
        return partial_tokens+3*((free+1)//2)

    def allowed(self,remaining,arm):
        p,g=self.phase,self.g
        if p=="ended":
            return {"<"} if arm>=2 else None
        if arm==1:
            return set(g.stoi)-{"<"} if p not in ("unknown","header") and len(self.covered)<self.n else None
        if p=="unknown":
            return set()
        n=self.n
        missing=n-len(self.covered)
        words=set()
        if p=="header":
            if remaining>=4 and self.header in g.headers:
                words.update(g.elements)
            for w in g.header_children[self.header]:
                if 1+g.header_distance[self.header+w]+4<=remaining:
                    words.add(w)
        if p=="atoms" and n<len(g.indices) and 1+self.edge_bound(missing+1)<=remaining:
            words.update(g.elements)
        ids={w:i for w,i in g.indices.items() if i<n}
        if p in ("atoms","edge"):
            words.update(w for w,i in ids.items() if 1+self.edge_bound(missing-(i not in self.covered),1,2)<=remaining)
        elif p=="second":
            words.update(w for w,i in ids.items()
                if 1+self.edge_bound(missing-len({self.u,i}-self.covered),0,1)<=remaining)
        elif p=="image":
            if 1+self.edge_bound(missing-len({self.u,self.v}-self.covered))<=remaining:
                words.update(g.labels)
        if p=="edge" and self.ready(arm):
            words.add("<")
        return words
