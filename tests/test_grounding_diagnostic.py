import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from diagnose_rigid_grounding import local_plane


class GroundingDiagnosticTests(unittest.TestCase):
    def test_dominant_slope_survives_elevated_object_returns(self):
        import numpy as np
        rng=np.random.default_rng(7);xy=rng.uniform(-4,4,(160,2))
        expected=np.array([.02,.06,-.8]);z=np.column_stack([xy,np.ones(len(xy))])@expected+rng.normal(0,.003,len(xy))
        z[-40:]+=.4
        coefficients,inliers,_=local_plane(np.column_stack([xy,z]))
        np.testing.assert_allclose(coefficients,expected,atol=.002)
        self.assertEqual(int(inliers.sum()),120)

    def test_sparse_surface_does_not_become_a_ground_measurement(self):
        import numpy as np
        self.assertIsNone(local_plane(np.zeros((12,3))))


if __name__=='__main__':unittest.main()
