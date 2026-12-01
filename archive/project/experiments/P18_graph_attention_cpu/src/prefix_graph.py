"""Causal graph events for the pinned Strategy 4 vocabulary.

P15 supplies lexical recognition and C2's closure contract. Graph membership
is updated only by a consumed translation token, using the native convention.
"""
from dataclasses import dataclass

import numpy as np

from constraints import State, normalized

SIGNS={"-":-1,"o":0,"+":1}
INFINITE=127


@dataclass(frozen=True, slots=True)
class Entity:
    index: int
    token_id: int | None
    token: str
    role: str
    node: int | None = None
    edge: int | None = None
    endpoints: tuple[int,...] = ()
    translation: tuple[int,...] = ()
    complete: bool = True
    duplicate: bool = False


class PrefixGraph:
    def __init__(self,grammar,distances=True):
        self.g=grammar
        self.lex=State(grammar)
        self.entities=[]
        self.symbols=[]
        self.edges=[]
        self.degree=np.zeros(len(grammar.indices),dtype=np.int16)
        self.axis_counts=np.zeros(3,dtype=np.int16)
        self.parent=list(range(len(grammar.indices)))
        self.component_sizes=[1]*len(grammar.indices)
        self.components=0
        self.unaddressable=False
        self.adj=set()
        self.translated=np.zeros((len(grammar.indices),len(grammar.indices)),dtype=np.bool_)
        self.distance=None
        if distances:
            self.distance=np.full(self.translated.shape,INFINITE,dtype=np.int16)
            np.fill_diagonal(self.distance,0)

    @property
    def phase(self):
        return self.lex.phase

    @property
    def partial(self):
        if self.phase=="second":
            return (self.lex.u,)
        if self.phase=="image":
            return self.lex.u,self.lex.v
        return ()

    @property
    def current_cov(self):
        return self.lex.covered

    @property
    def c2_eos(self):
        return self.lex.ready(2)

    def eos(self):
        return self.c2_eos and self.g.native(" ".join(self.lex.words))

    def root(self,i):
        while i!=self.parent[i]:
            i=self.parent[i]
        return i

    def commit(self,u,v,word):
        key=normalized(u,v,word)
        duplicate=key in self.lex.keys
        self.edges.append((u,v,word))
        if duplicate:
            return True
        self.degree[u]+=1
        self.degree[v]+=1
        self.axis_counts+=np.array([z!="o" for z in key[2]],dtype=np.int16)
        if key[2]!="ooo":
            self.translated[u,v]=self.translated[v,u]=True
        a,b=self.root(u),self.root(v)
        if a!=b:
            if self.component_sizes[b]>self.component_sizes[a]:
                a,b=b,a
            self.parent[b]=a
            self.component_sizes[a]+=self.component_sizes[b]
            self.components-=1
        pair=key[:2]
        if self.distance is not None and u!=v and pair not in self.adj:
            d=self.distance
            d[:]=np.minimum(np.minimum(d,d[:,u,None]+1+d[None,v,:]),d[:,v,None]+1+d[None,u,:])
        self.adj.add(pair)
        return False

    def feed(self,word):
        phase=self.lex.phase
        role="invalid"
        details={}
        if word==">" and not self.entities:
            role="BOS"
        elif phase=="ended" and word=="<":
            role="PAD"
        elif phase in ("unknown","ended"):
            pass
        elif word not in self.g.stoi:
            self.lex.phase="unknown"
        elif word=="<":
            role="EOS" if phase=="edge" else "EOS_INCOMPLETE"
            self.lex.append(word)
        else:
            if phase in ("header","atoms") and word in self.g.elements and (
                    phase=="atoms" or self.lex.header in self.g.headers):
                role="AtomNode"
                details["node"]=len(self.symbols)
                self.symbols.append(word)
                self.components+=1
                if len(self.symbols)>len(self.g.indices):
                    self.unaddressable=True
            elif phase=="header" and word in self.g.header_children[self.lex.header]:
                role="SymmetryHeader"
            elif phase in ("atoms","edge","second") and word in self.g.indices and self.g.indices[word]<self.lex.n:
                role="EndpointV" if phase=="second" else "EndpointU"
                details.update(node=self.g.indices[word],edge=len(self.edges),complete=False,
                               endpoints=(self.lex.u,self.g.indices[word]) if phase=="second" else (self.g.indices[word],))
            elif phase=="image" and word in self.g.labels:
                u,v=self.partial
                role="PeriodicEdgeLabel"
                details.update(edge=len(self.edges),endpoints=(u,v),translation=tuple(SIGNS[c] for c in word),
                               duplicate=self.commit(u,v,word))
            self.lex.append(word)
        # The first invalid token poisons the prefix. Never silently interpret a later
        # valid-looking suffix as an independently accepted graph.
        if role=="invalid":
            self.lex.phase="unknown"
            details["complete"]=False
        q=Entity(len(self.entities),self.g.stoi.get(word),word,role,**details)
        self.entities.append(q)
        return q

    def snapshot(self):
        edges=tuple(sorted(self.lex.keys))
        return (self.phase,tuple(self.symbols),edges,tuple(sorted(self.current_cov)),
                tuple(self.degree),self.partial,tuple(self.axis_counts),self.components,
                self.unaddressable)

    def impossible(self,remaining):
        if self.phase=="ended":
            return False
        if self.phase=="unknown" or self.unaddressable or remaining<0:
            return True
        unresolved=self.partial
        missing=len(self.symbols)-len(self.current_cov)
        pending=len(set(unresolved)-self.current_cov)
        if self.phase=="second":
            required=self.lex.edge_bound(missing-pending,1,2)
        elif self.phase=="image":
            required=self.lex.edge_bound(missing-pending,0,1)
        elif self.phase in ("atoms","edge"):
            required=max(3 if self.phase=="atoms" else 0,self.lex.edge_bound(missing))
        else:
            required=self.g.header_distance.get(self.lex.header,416)+4
        return remaining<required
