from pathlib import Path
import unittest
import numpy as np
from graph53 import Graph
from matrix_solver import solve


class MatrixDimensions(unittest.TestCase):
    def test_preserves_edges_and_two_components(self):
        edges=np.array([(0,1,0,0,0),(1,0,0,0,1),(0,0,0,0,0),(0,0,1,0,0),
                        (2,2,0,1,0),(2,2,0,0,1),(2,2,1,0,0)])
        g=Graph(("Si","C","C"),tuple(map(tuple,edges)))
        out=solve(g,edges)
        self.assertEqual(out["components"],[[0,1],[2]])
        self.assertEqual(out["periodic_lift"],"COUNTABLY_INFINITE")
        self.assertEqual(out["incidence_rank"],1)
        self.assertEqual(out["exact_rank"],len(edges))
        self.assertEqual(out["rhs"].shape,(7,3))
        np.testing.assert_array_equal(out["normalized_edges"],edges)
        np.testing.assert_allclose(out["incidence"]@out["coordinates"]+edges[:,2:],out["arcs"],atol=1e-12)
        np.testing.assert_allclose(out["cycle"]@out["arcs"],out["cycle"]@edges[:,2:],atol=1e-12)
        np.testing.assert_allclose(out["cocycle"]@out["arcs"],0,atol=1e-12)

    def test_194_native_operations_and_mathematical_receipts(self):
        from evidence96 import M, R, read, rows
        a=rows(R/"P96_matrix_regression_results.csv")
        b=read(M/"matrix_summary.json")
        self.assertEqual(len(a),194)
        self.assertEqual(b["reproduced_p74"],142)
        self.assertTrue(all(x["old_reproduced"]=="True" and x["set_preserved"]=="True" and x["period_preserved"]=="True" for x in a))
        self.assertLess(b["max_system_residual"],1e-9)
