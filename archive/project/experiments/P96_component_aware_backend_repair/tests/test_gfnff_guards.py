import unittest
from evidence96 import R,rows
from numerical_guards import TargetDomainError,sqrt_norm2


class GfnGuards(unittest.TestCase):
    def test_negative_requires_a_certified_bound(self):
        with self.assertRaises(TargetDomainError):
            sqrt_norm2(-1e-15)
        with self.assertRaises(TargetDomainError):
            sqrt_norm2(-1.,1e-15)
        self.assertEqual(sqrt_norm2(4.),(2.,False))

    def test_fixed_archives_and_normal_controls(self):
        table=rows(R/"P96_gfnff_regression.csv")
        self.assertEqual(len(table),8)
        self.assertEqual(sum(a["classification"]=="INCONSISTENT_RADIAL_ANGLE_TARGET" for a in table),3)
        self.assertEqual(sum(a["normal_values_match"]=="True" for a in table),5)
