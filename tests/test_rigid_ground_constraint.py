import importlib.util
from pathlib import Path
import math
import unittest

spec=importlib.util.spec_from_file_location('ground',Path(__file__).resolve().parents[1]/'tools/rigid_ground_constraint.py')
ground=importlib.util.module_from_spec(spec);spec.loader.exec_module(ground)


class GroundConstraintTest(unittest.TestCase):
    def test_shrink_does_not_lift_bottom(self):
        constraint={'plane_z_from_xy':[0,0,-1.], 'tolerance_m':.03}
        values=[0,0,0,0,math.log(.8)]
        self.assertAlmostEqual(ground.bottom_and_z_interval(values,[0,0,-1],constraint)[0],.2)
        values[2]=ground.project_ground_z(values,[0,0,-1],constraint,-.25,.25)
        self.assertAlmostEqual(values[2],-.17)
        self.assertAlmostEqual(ground.bottom_and_z_interval(values,[0,0,-1],constraint)[0],.03)

    def test_slope_translation_and_yaw(self):
        constraint={'plane_z_from_xy':[.1,.05,-1.], 'tolerance_m':.03}
        values=[.2,-.1,0,math.pi/2,math.log(.9)]
        values[2]=ground.project_ground_z(values,[.1,.2,-1],constraint,-.4,.4)
        gap,_=ground.bottom_and_z_interval(values,[.1,.2,-1],constraint)
        self.assertLessEqual(abs(gap),.0300001)

    def test_infeasible_ground_is_rejected(self):
        with self.assertRaises(ValueError):
            ground.project_ground_z([0,0,0,0,0],[0,0,-1],
                {'plane_z_from_xy':[0,0,-2.], 'tolerance_m':.03},-.25,.25)

    def test_measured_offset_allows_bounded_fit_without_lifting_ground(self):
        constraint={'plane_z_from_xy':[0,0,-.9522147], 'tolerance_m':.03}
        bottom=[0,0,-.7555]
        bound=ground.evidence_z_bound(bottom,constraint)
        self.assertGreater(bound,.24)
        self.assertLessEqual(bound,.35)
        values=[0,0,0,0,math.log(1/1.1)]
        values[2]=ground.project_ground_z(values,bottom,constraint,-bound,bound)
        self.assertLessEqual(abs(ground.bottom_and_z_interval(values,bottom,constraint)[0]),.0300001)

    def test_adaptive_bound_does_not_authorize_unbounded_offsets(self):
        constraint={'plane_z_from_xy':[0,0,-2.], 'tolerance_m':.03}
        bound=ground.evidence_z_bound([0,0,-.75],constraint)
        self.assertEqual(bound,.35)
        with self.assertRaises(ValueError):
            ground.project_ground_z([0]*5,[0,0,-.75],constraint,-bound,bound)
        with self.assertRaises(ValueError):
            ground.evidence_z_bound([0,0,-.75],constraint,maximum=1.)


if __name__=='__main__':unittest.main()


def test_borderline_support_requires_surrounding_stable_near_native_points(tmp_path):
    import numpy as np
    from tools.rigid_ground_constraint import stable_near_native_support
    rng=np.random.default_rng(1)
    xy=rng.uniform(-3,3,(2000,2));z=rng.normal(0,.002,2000)
    points=np.c_[xy,z];path=tmp_path/'points.npz'
    np.savez(path,local_points=points,inliers=np.ones(2000,dtype=bool),plane=np.zeros(3))
    row=dict(status='local_plane_diagnostic',inlier_fraction=.79,plane_inliers=2000,
        median_inlier_residual_m=.002,native_box_bottom_above_plane_m=.007,
        nominal_asset_bottom_above_plane_m=.007,nominal_asset_bottom_local=[0,0,.007],plane_z_from_xy=[0,0,0])
    assert stable_near_native_support(row,path)['resampled_height_range_m']<.01
    assert stable_near_native_support(dict(row,nominal_asset_bottom_local=[10,10,.007]),path) is None
    assert stable_near_native_support(dict(row,native_box_bottom_above_plane_m=.20),path) is None
    assert stable_near_native_support(dict(row,inlier_fraction=.6),path) is None
    assert stable_near_native_support(dict(row,plane_inliers=1500),path) is None


def test_native_fallback_does_not_hide_mismatched_evidence(tmp_path):
    import json,hashlib
    import pytest
    from tools.rigid_ground_constraint import registration_ground_args
    plan=tmp_path/'plan.json';plan.write_text(json.dumps(dict(instance_token='token')))
    report=tmp_path/'report.json'
    row=dict(plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),instance_token='token',status='insufficient_plane_support')
    report.write_text(json.dumps(dict(results=[row])))
    assert registration_ground_args(report,plan,allow_native_fallback=True)==['--native-pose-only']
    with pytest.raises(ValueError):registration_ground_args(report,plan)
    row['plan_sha256']='changed';report.write_text(json.dumps(dict(results=[row])))
    with pytest.raises(ValueError):registration_ground_args(report,plan,allow_native_fallback=True)
