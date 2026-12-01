"""Fast CPU contracts for graph multiplicity, primitive matching and composition."""
import unittest
from pymatgen.core import Structure,Lattice
from common71 import read
from geometry71 import directed_voltage,equivalent,frozen_pair
from stats71 import groupkey,counts

class Tests(unittest.TestCase):
    def test_graph_multiedges(self):
        a='Na Cl 0 1 ooo 0 1 +oo 0 0 oo+'
        b='Cl Na 1 0 +oo 0 1 ooo 1 1 oo-'
        graph,_=directed_voltage(a)
        other,_=directed_voltage(b)
        self.assertEqual(equivalent(graph,other).verdict,'EQUAL')
        with_repeat,_=directed_voltage(a+' 0 1 ooo')
        self.assertEqual(equivalent(graph,with_repeat).verdict,'DIFFERENT')
    def test_primitive_supercell(self):
        a=Structure(Lattice.cubic(4),['Na','Cl'],[[0,0,0],[.5,.5,.5]])
        b=a.copy()
        b.make_supercell([2,1,1])
        self.assertEqual(frozen_pair(a,b),(1,False))
    def test_matching_dims(self):
        fields=dict(task='eform',condition={'e':-1},system='cubic',formula='NaCl',n_nodes=2,
                    primitive_sites=2,volume_atom=32,E2_group=12)
        self.assertEqual(groupkey(fields,3),groupkey(fields,1)+(12,))
    def test_prefill(self):
        anchors=read('composition_prefix/anchors.json')
        self.assertEqual(len(anchors),30)
        for a in anchors:
            self.assertFalse(any(x.isdecimal() for x in a['prefix']))
            self.assertEqual(a['prefix'][-a['n_nodes']:],a['elements'])

if __name__=='__main__':unittest.main()
