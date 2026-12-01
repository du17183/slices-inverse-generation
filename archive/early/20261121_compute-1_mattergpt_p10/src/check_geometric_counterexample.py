"""An explicit same-topology cell model with unmatched relative lattice lengths."""
from pymatgen.analysis.structure_matcher import ElementComparator, StructureMatcher
from pymatgen.core import Lattice, Structure

from shared import OUT, write_json
from voltage_graph import Graph, equivalent

g=Graph.from_edges(("Si",),[(0,0,(1,0,0)),(0,0,(0,1,0)),(0,0,(0,0,1))])
h=Graph.from_edges(("Si",),[(0,0,(0,0,-1)),(0,0,(0,1,0)),(0,0,(-1,0,0))])
assert equivalent(g,h).verdict=="EQUAL"
a=Structure(Lattice.cubic(4.),["Si"],[(0.,0.,0.)])
b=Structure(Lattice.orthorhombic(2.8,4.2,7.),["Si"],[(0.,0.,0.)])
matcher=StructureMatcher(.2,.3,5,primitive_cell=True,scale=True,attempt_supercell=False,comparator=ElementComparator())
assert not matcher.fit(a,b) and not matcher.fit(b,a)
write_json(OUT/"equivalence/E2_not_implies_E3_synthetic.json",{"a_edges":g.edges,"b_edges":h.edges,
           "E2":"EQUAL","E3":"DIFFERENT","a_lengths_A":list(a.lattice.abc),"b_lengths_A":list(b.lattice.abc),
           "scope":"explicit translations, no real structure re-encoding or reconstruction"})
