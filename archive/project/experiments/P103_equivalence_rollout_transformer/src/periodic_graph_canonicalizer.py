"""Two explicit canonical domains, with bounded unknowns kept outside classes."""
from dataclasses import dataclass,field
from itertools import permutations,product
from collections import defaultdict
from math import factorial,prod

from common103 import *
from equivalence_validator import raw_fingerprint,general,voltage,Recorded,reverse


def same_chart_code(g,cap=100000):
    """Exact lexicographic canonical bytes within a fixed signed chart."""
    positions=defaultdict(list)
    for i,e in enumerate(g.elements):
        positions[e].append(i)
    labels=sorted(positions)
    states=prod(factorial(len(positions[z])) for z in labels)
    if states>cap:
        return dict(status="UNKNOWN",candidate_permutations=states)
    winner=None
    for blocks in product(*(permutations(positions[z]) for z in labels)):
        order=[i for block in blocks for i in block]
        p={v:i for i,v in enumerate(order)}
        edges=[(p[u],p[v],*t) for u,v,*t in g.edges]
        code=stable([g.space_group,[g.elements[i] for i in order],sorted(min(e,reverse(e)) for e in edges)])
        if winner is None or code<winner:
            winner=code
    return dict(status="CERTIFIED",candidate_permutations=states,sha256=digest(winner),canonical_bytes=winner)


@dataclass
class VoltageCatalogue:
    """Deterministic finite catalogue. Its identity is scoped to a fixed corpus."""
    known:dict=field(default_factory=lambda:defaultdict(list))
    previous:str=""

    def declare(self,key,g):
        if key<=self.previous:
            raise ValueError("freeze and traverse input identities in ascending order")
        self.previous=key
        bucket=(g.space_group,voltage(g).bucket)
        if_unresolved=[]
        for k,ref,c in self.known[bucket]:
            q=general(ref,g)
            if q["verdict"]=="EQUAL":
                return dict(status="CERTIFIED",representative=k,canonical_sha256=c,witness=q)
            if q["verdict"]=="UNKNOWN":
                if_unresolved.append(k)
        if if_unresolved:
            return dict(status="UNKNOWN",unresolved=if_unresolved)
        c=raw_fingerprint(g)
        self.known[bucket].append((key,g,c))
        return dict(status="CERTIFIED",representative=key,canonical_sha256=c,witness={"verdict":"SELF"})
