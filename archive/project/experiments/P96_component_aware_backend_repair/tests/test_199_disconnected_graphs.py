import json
import unittest
from evidence96 import M, R, rows


class DisconnectedArchives(unittest.TestCase):
    def test_families_and_historical_seal(self):
        a=rows(R/"P96_component_family_results.csv")
        a=[x for x in a if x["edition"]=="P93"]
        self.assertEqual(len(a),199)
        self.assertTrue(all(x["status"]=="PARAMETERIZED_FAMILY" and x["unique_cif"]=="False" and x["cell_identified"]=="False" for x in a))
        for r in a:
            self.assertEqual(int(r["relative_dof"]),3*(len(json.loads(r["components"]))-1))
