import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from bind_source_masks import verify_source_reference, source_instance


class SourceBindingTests(unittest.TestCase):
    def test_legacy_production_identity_can_supply_missing_top_level_token(self):
        token = 'a' * 32
        binding = dict(status='matched', native_id='nuscenes:scene-0017:' + token)
        self.assertEqual(source_instance(dict(production_identity=binding), 'scene-0017'), token)
        self.assertEqual(source_instance({}, 'scene-0017', binding), token)
        with self.assertRaises(ValueError):
            source_instance(dict(instance_token='b' * 32, production_identity=binding), 'scene-0017')
        with self.assertRaises(ValueError):
            source_instance(dict(production_identity=binding), 'scene-0023')
        with self.assertRaises(ValueError):
            source_instance({}, 'scene-0017')

    def setUp(self):
        self.row = dict(channel='CAM_BACK_LEFT', token='exposure', timestamp=123)

    def test_legacy_secondary_view_uses_its_exact_capture(self):
        reference = dict(instance_token='car', quality_review=dict(source_sha256='jpeg'))
        self.assertEqual(verify_source_reference(reference, self.row, 'jpeg', 'car'),
                         'unique_jpeg_sha256_to_official_capture')

    def test_explicit_camera_is_checked_not_overridden(self):
        for camera in ['back_left', 'CAM_BACK_LEFT']:
            self.assertIn('explicit_camera', verify_source_reference(dict(camera_name=camera), self.row, 'jpeg', 'car'))
        with self.assertRaisesRegex(ValueError, 'camera mismatch'):
            verify_source_reference(dict(camera_name='front'), self.row, 'jpeg', 'car')

    def test_conflicting_identity_exposure_or_review_cannot_pass(self):
        cases = [dict(instance_token='other'), dict(sample_data_token='other'),
                 dict(timestamp_us=124), dict(source_sha256='other'),
                 dict(quality_review=dict(source_sha256='other'))]
        for reference in cases:
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                verify_source_reference(reference, self.row, 'jpeg', 'car')


if __name__ == '__main__':
    unittest.main()
