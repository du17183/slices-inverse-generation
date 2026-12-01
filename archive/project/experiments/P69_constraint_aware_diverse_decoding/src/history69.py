"""CPU-only online history contract, gated from production by P69's STOP."""
from collections import defaultdict,Counter
from dataclasses import dataclass,field
from typing import Callable
from partial69 import decode_graph,cut,similarity,Partial

@dataclass
class History:
    same_structure: Callable
    entries: dict = field(default_factory=lambda: defaultdict(list))
    indexed: dict = field(default_factory=lambda: defaultdict(list))
    decisions: Counter = field(default_factory=Counter)

    def append_completed(self, c, request, ids, structure, *, c2, parsed, recon, reasonable):
        if structure is None or not (c2 and parsed and recon and reasonable):
            self.decisions['reconstruction_or_admission_failed']+=1
            return False
        if any(self.same_structure(structure, item[1]) for item in self.entries[c]):
            self.decisions['geometry_duplicate']+=1
            return False
        g=decode_graph(ids)
        self.entries[c].append((request,structure))
        for n in range(1,len(g.edges)+1):
            self.indexed[(c,len(g.elements),n,'edge')].append((request,cut(g,n).feature()))
        self.decisions['accepted']+=1
        return True

    def penalty(self,c,partial):
        parts=self.indexed.get((c,len(partial.elements),len(partial.edges),'edge'))
        if not parts:
            self.decisions['no_aligned_history']+=1
            return None
        f=partial.feature()
        self.decisions['aligned_lookup']+=1
        return max(similarity(f,p) for _,p in parts)
