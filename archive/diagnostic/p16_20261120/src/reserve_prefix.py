"""A necessary completion-budget bound for coverage and quotient connectivity."""
from itertools import combinations

from prefix_state_machine import PrefixState


class ReserveState(PrefixState):
    def allowed(self, remaining):
        base=super().allowed(remaining)
        if not base or self.phase not in ("elements","edge_start","edge_end","translation"):
            return base
        n=len(self.node_types)
        if self.phase=="elements":
            # No edges yet. One new site increases the minimum spanning edge count by one.
            return {w for w in base if w.isdecimal() or remaining-1>=3*n}
        ids=list(range(n))
        roots=ids.copy()
        for i,j,_ in self.edges:
            old,new=roots[j],roots[i]
            if old!=new:
                roots=[new if x==old else x for x in roots]
        comps=len(set(roots))
        uncovered=set(ids)-self.used_nodes
        cost={"edge_start":3,"edge_end":2,"translation":1}[self.phase]
        slots=(remaining-cost)//3

        def viable(i,j):
            joined=roots[i]!=roots[j]
            count=len(uncovered-{i,j})
            return slots>=max((count+1)//2,comps-1-joined,0)

        if self.phase=="translation":
            return base if viable(self.i,self.j) else set()
        if self.phase=="edge_end":
            return {w for w in base if viable(self.i,int(w))}
        # Usually there is generous slack. Avoid scanning every pair in that case.
        if slots>=max((len(uncovered)+1)//2,comps-1):
            return base
        return {w for w in base if w=="<" or
                any(viable(int(w),j) and next(self.possible_labels(int(w),j),None) is not None for j in ids)}
