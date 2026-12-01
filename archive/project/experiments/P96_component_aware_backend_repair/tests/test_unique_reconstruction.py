import unittest
import numpy as np
from evidence96 import HERE
from geometry_constraints import Constraints
from component_reconstructor import describe
from matrix_solver import solve
from reconstruction_backend import ReconstructionBackend
from status_contract import ConstraintConflict
from test_component_freedom import fixture


class UniqueReconstruction(unittest.TestCase):
    def test_four_noncoplanar_distances_prove_global_identifiability(self):
        f,raw,cell,x,obs=fixture("double6")
        g=solve(raw,np.asarray(raw.edges))
        distances=[(0,3,i,float(np.linalg.norm(x[3]-x[0]+np.array(i)@cell)))
                   for i in ((0,0,0),(1,0,0),(0,1,0),(0,0,1))]
        full=Constraints(cell=cell.tolist(),edge_vectors=obs,distances=tuple(distances))
        family=describe(raw,g,full)
        self.assertTrue(family["unique_observed"])
        np.testing.assert_allclose(family["particular_A"][:-3],x-x[0],atol=1e-10)
        partial=describe(raw,g,Constraints(cell=cell.tolist(),edge_vectors=obs,distances=tuple(distances[:2])))
        self.assertFalse(partial["unique_observed"])
        self.assertEqual(len(partial["unresolved_distances"]),2)
        self.assertEqual(partial["relative_translation_dof"],1)
        self.assertIn("certified continuous",partial["relative_translation_dof_semantics"])
        reflected=describe(raw,g,Constraints(cell=cell.tolist(),edge_vectors=obs,distances=tuple(distances[:3])))
        self.assertFalse(reflected["unique_observed"])
        self.assertEqual(reflected["relative_translation_dof"],0)
        self.assertEqual(reflected["geometrical_system"]["unresolved_rigid_spheres"][0]["discrete_candidates"],2)
        engine=ReconstructionBackend()
        out=engine.reconstruct(f["slices"],seed=96,folder=HERE/"data/synthetic_unique",constraints=full)
        self.assertEqual(out["status"],"UNIQUE_CIF")
        self.assertTrue(out["cif"])

    def test_inconsistent_observations_are_rejected(self):
        f,raw,cell,x,obs=fixture("double6")
        graph=solve(raw,np.asarray(raw.edges))
        conflict=Constraints(cell=cell.tolist(),edge_vectors=obs,offsets=((0,1,(0,0,0),[9,9,9]),))
        with self.assertRaises(ConstraintConflict):
            describe(raw,graph,conflict)
