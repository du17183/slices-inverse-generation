"""CPU checks against the archived C2 and D4 source on deterministic inputs."""
from collections import defaultdict
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1]
EXP=ROOT/"archive/project/experiments"
sys.path.insert(0,str(EXP/"P111_diversity_preserving_generation/src"))
sys.path.insert(0,str(EXP/"P30_constrained_curriculum/src"))
sys.path.insert(0,str(ROOT/"archive/project/p15_20261122/src"))
from select111 import take

def masks():
    # Supply import-only crystallographic interfaces for this synthetic mask smoke.
    # No native reconstruction or package-equivalence claim is made by this test.
    for name in ("pymatgen","pymatgen.core","slices","slices.core","slices.utils_wyckoff"):
        sys.modules[name]=ModuleType(name)
    sys.modules["pymatgen.core"].Element=("Na","Cl")
    sys.modules["slices.core"].SLICES=object
    module=sys.modules["slices.utils_wyckoff"]
    module.sg_encoding={}
    module.get_space_group_num_from_letter_enc=lambda text: None
    return importlib.import_module("mask30")

class TestDecoding(unittest.TestCase):
    def test_dynamic_endpoints_budget_and_eos(self):
        m=masks()
        vocab=["<","Na","Cl","0","1","2","ooo","o++"]
        stoi={v:i for i,v in enumerate(vocab)}
        g=SimpleNamespace(stoi=stoi,indices={"0":0,"1":1,"2":2},labels={"ooo","o++"},
                          elements={"Na","Cl"},headers={""},header_children=defaultdict(set),
                          header_distance={"":0})
        st=m.Prefix(g)
        controller=m.Masks(g)
        def allowed(left):
            x={vocab[i] for i in controller.allowed_ids(st,left)}
            assert x==st.allowed(left,2)
            return x
        self.assertEqual(allowed(3),set())
        self.assertEqual(allowed(7),{"Na","Cl"})
        st.append("Na")
        self.assertEqual(allowed(3),{"0"})
        st.append("Cl")
        self.assertNotIn("2",allowed(3))
        self.assertNotIn("<",allowed(3))
        st.append("0")
        self.assertEqual(allowed(2),{"1"})
        st.append("1")
        self.assertEqual(allowed(1),{"ooo","o++"})
        st.append("ooo")
        self.assertEqual(st.coverage_bits,3)
        self.assertEqual(allowed(0),{"<"})

class TestSelection(unittest.TestCase):
    def test_maxmin_quality_filter_and_fallback(self):
        rows=[dict(valid=True,score=s,fingerprint=True,P0_error=e)
              for s,e in ((.9,.18),(.8,.36),(.7,.20),(.65,.22))]
        distances=[[0,.95,.2,.8],[.95,0,.1,.3],[.2,.1,0,.4],[.8,.3,.4,0]]
        self.assertEqual(take(rows,distances,"D2",3,1,"synthetic")[0],[0,1,2])
        choice, ledger=take(rows,distances,"D4",4,1,"synthetic")
        self.assertEqual(choice,[0,3,2,1])
        self.assertEqual([x["reason"] for x in ledger],["quality-start","MaxMin","MaxMin","quality-fallback"])
    def test_no_eligible_candidate_quality_fallback(self):
        rows=[dict(valid=True,score=.8,fingerprint=True,P0_error=.40),
              dict(valid=True,score=.9,fingerprint=False,P0_error=.10)]
        choice, info=take(rows,[[0,1],[1,0]],"D4",2,1,"synthetic")
        self.assertEqual(choice,[1,0])
        self.assertTrue(all(x["reason"]=="quality-fallback" for x in info))

if __name__=="__main__":
    unittest.main(verbosity=2)
