import sys
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
from fit_rigid import source_view_eligible
from rigid_evidence import reference_class


class SingleReviewedFitTest(unittest.TestCase):
    def test_reviewed_mild_source_survives_native_only_policy(self):
        row = {'occlusion': 'mild', 'quality_review': {
            'accepted': True, 'review': {'occlusion': 'mild'}}}
        self.assertTrue(source_view_eligible(row, 'single_reviewed_native_geometry', reference_class))
        self.assertFalse(source_view_eligible(row, 'clear', reference_class))
        self.assertFalse(source_view_eligible(row, 'reviewed_mild_holdout', reference_class))

    def test_rejected_or_unreviewed_cannot_use_single_reviewed_policy(self):
        for quality in ({}, {'accepted': False}):
            row = {'occlusion': 'none', 'quality_review': quality}
            self.assertFalse(source_view_eligible(row, 'single_reviewed_native_geometry', reference_class))
        self.assertFalse(source_view_eligible({'quality_review': {'accepted': False}}, 'clear', reference_class))

    def test_existing_clear_policy_remains_supported(self):
        self.assertTrue(source_view_eligible({'occlusion': 'none'}, 'clear', reference_class))


if __name__ == '__main__':
    unittest.main()
