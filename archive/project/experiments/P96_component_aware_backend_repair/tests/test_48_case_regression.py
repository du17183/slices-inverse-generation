import csv
import unittest
from evidence96 import M, R, read, rows


class HistoricalGeometry(unittest.TestCase):
    def test_geometry_and_repeats(self):
        csv.field_size_limit(4_000_000)
        summary=read(M/"geometry_summary.json")
        self.assertTrue(summary["all_repeated"])
        self.assertEqual(summary["same_successful"],48)
        self.assertEqual(summary["normal_same"],summary["normal_count"])
        old=rows(R/"P96_48_case_regression.csv")
        self.assertEqual(len(old),96)
        self.assertTrue(all(r["final_energy_evaluated"]=="False" for r in old))
