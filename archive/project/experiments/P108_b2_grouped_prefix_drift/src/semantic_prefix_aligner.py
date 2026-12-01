"""Conservative identity witness for already observed SLICES graph state."""
from collections import Counter
from dataclasses import dataclass
from math import isfinite
from mask30 import Masks,Prefix
from common108 import stable,digest

@dataclass
class Snapshot:
    position: int
    atoms: tuple
    edges: tuple
    pending: tuple
    role: str
    header: str
    covered: int
    legal: tuple
    history: str

    def graph_key(self):
        return (self.position,self.header,self.atoms,self.edges,self.pending,self.role,self.covered)

    @property
    def graph_digest(self):
        return digest(stable(self.graph_key()))

def identity_support(a,b,mapping=None):
    if mapping is None:
        mapping={i:i for i in a}
    if set(mapping)!=set(a) or len(set(mapping.values()))!=len(mapping) or set(mapping.values())!=set(b):
        raise ValueError("Comparable semantic support needs an exact one-to-one witness")
    return tuple(mapping[i] for i in a)

def energy_context(conditions,system):
    # Identify a condition by its exact recorded scalar and crystal-system value.
    for value in conditions.values():
        if not isinstance(value,(int,float)) or not isfinite(value):raise ValueError("Invalid property")
    return stable([conditions,system])

def scan(grammar,ids,accept=None, require_legal=True):
    mask=Masks(grammar)
    state=Prefix(grammar)
    atoms=[]
    passed=[]
    for pos,tok in enumerate(ids):
        previous=state.phase
        keep=(accept is None or accept(pos,previous,len(passed)))
        if keep:
            legal=tuple(sorted(mask.allowed_ids(state,415-pos)))
            pending=()
            if previous=="second":pending=(state.u,)
            if previous=="image":pending=(state.u,state.v)
            candidate=Snapshot(pos,tuple(atoms),tuple(sorted(Counter(passed).items())),pending,previous,
                               state.header,state.coverage_bits,legal,digest(bytes(ids[:pos]).hex()))
            if require_legal and tok not in legal:raise ValueError((pos,tok,previous))
            yield candidate
        name=grammar.itos[tok]
        state.append(name)
        if previous in ("atoms","header") and name in grammar.elements:atoms.append(name)
        if previous=="image" and state.phase=="edge":passed.append((state.u,state.v,name))
        if previous not in {"header","atoms","unknown"} and state.n!=len(atoms):
            raise ValueError("Atom declarations and graph scan differ")
        if name=="<":break

