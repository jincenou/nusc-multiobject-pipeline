import math
import unittest

import numpy as np

from tools.score_generated_geometry_batch import aligned_gt_dimensions, opposing_scores, source_azimuth


class OfficialPoseScoringTests(unittest.TestCase):
    def test_barrier_gt_axis_order_does_not_create_false_shape_failure(self):
        # Actual reviewed barrier dimensions: nuScenes stores its long side
        # as width; geometric canonicalization stores the same side as X.
        canonical=np.array([.9697,.1949,.512])
        aligned=aligned_gt_dimensions([2.23,.423,1.057],'barrier')
        ratios=canonical/aligned
        self.assertLess(ratios.max()/ratios.min(),1.2)
        np.testing.assert_array_equal(aligned_gt_dimensions([2,4,1.5],'car'),[4,2,1.5])

    def test_camera_offset_and_object_rotation(self):
        # Sensor at ego +X rotates to world +Y. The actor faces world +Y too,
        # so this is a frontal observation despite non-identity ego/object poses.
        q = [math.sqrt(.5), 0, 0, math.sqrt(.5)]
        view = dict(ego_to_world=dict(translation=[10, 20, 0], rotation=q),
                    sensor_to_ego=dict(translation=[2, 0, 1.5]),
                    translation_world_m=[10, 15, 1], rotation_world_wxyz=q)
        self.assertAlmostEqual(source_azimuth(view), 0, places=6)

    def test_opposite_end_and_angle_wrap(self):
        # Brightest appearance is just short of -X. A source observed just
        # short of its official front therefore identifies review end B.
        angles = np.arange(16)*22.5
        sim = np.cos(np.deg2rad(angles-170))
        result = opposing_scores(sim, 350)
        self.assertEqual(result['front'], 'B')
        self.assertGreater(result['margin'], 1.8)
        self.assertEqual(result, opposing_scores(sim, -10))

    def test_no_evidence_does_not_invent_heading_confidence(self):
        result = opposing_scores(np.ones(16), 42)
        self.assertEqual(result['margin'], 0)
        with self.assertRaises(ValueError):
            opposing_scores(np.full(16, np.nan), 0)


if __name__ == '__main__':
    unittest.main()
