import unittest
import json
import tempfile
from pathlib import Path
from tools.index_object_visibility import classify, build


def obj(token, **views):
    return dict(instance_token=token, observations=[dict(camera=k, visible_pixels=v) for k, v in views.items()])


class VisibilityIndexTest(unittest.TestCase):
    def test_temporal_identity_and_exposure_survive_indexing(self):
        temporal = dict(segment_id='track-1', frame_index=3, timestamp_us=100)
        observation = dict(instance_token='car', asset_id='asset-1', camera='FRONT',
                           sample_data_token='exposure-1', timestamp_us=102,
                           visible_pixels=20, unoccluded_in_frame_pixels=30)
        audit = dict(instance_tokens=['car'], scene='scene-test', split='train',
                     training_quality_certified=False,
                     recipe=dict(temporal=temporal, exposures=[['FRONT', 'exposure-1', 102]]),
                     views=[dict(camera='FRONT', sample_data_token='exposure-1',
                                 timestamp_us=102, object_visibility=[observation])])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'audit.json'
            path.write_text(json.dumps(audit))
            result = build(audit, path)
            self.assertEqual(result['temporal'], temporal)
            self.assertEqual(result['objects'][0]['observations'][0]['timestamp_us'], 102)
            self.assertFalse(result['training_quality_certified'])
            observation['timestamp_us'] = 100
            with self.assertRaisesRegex(ValueError, 'physical exposure differs'):
                build(audit, path)

    def test_two_objects_in_different_views_are_not_multiview(self):
        result = classify([obj('car', FRONT=100, LEFT=0), obj('human', FRONT=0, LEFT=100)])
        self.assertTrue(result['multi_object'])
        self.assertFalse(result['same_instance_multiview'])
        self.assertEqual(result['multi_object_cameras'], {})

    def test_multiview_and_multiobject_can_coexist(self):
        result = classify([obj('car', FRONT=100, LEFT=20), obj('human', FRONT=50, LEFT=0)])
        self.assertTrue(result['multi_object'])
        self.assertEqual(result['multiview_instances'], ['car'])
        self.assertEqual(result['multi_object_cameras'], {'FRONT': ['car', 'human']})

    def test_pixel_threshold_does_not_discard_index_evidence(self):
        values = [obj('car', FRONT=100, LEFT=1)]
        self.assertTrue(classify(values)['same_instance_multiview'])
        self.assertFalse(classify(values, 10)['same_instance_multiview'])
        self.assertEqual(values[0]['observations'][1]['visible_pixels'], 1)


if __name__ == '__main__':
    unittest.main()
