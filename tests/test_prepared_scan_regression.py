"""A failed preparation must not become an executable scene version."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from merge_prepared_scene_versions import scan, write


class PreparedScanRegressionTests(unittest.TestCase):
    def test_empty_prepared_manifest_never_creates_dispatchable_latest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'source'
            scene = root / 'scenes/scene-test'
            output = Path(directory) / 'merged'
            write(scene / 'status.json', {'state': 'prepared'})
            write(scene / 'manifest.json', {'bundles': []})
            self.assertEqual(scan([root], output, set()), [])
            self.assertFalse((output / 'scenes/scene-test/latest.json').exists())
            status = json.loads((output / 'status.json').read_text())
            self.assertIn('Empty prepared manifest', status['held'][0]['reason'])

    def test_empty_source_does_not_block_other_valid_source_for_same_scene(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            empty, valid, output = base / 'empty', base / 'valid', base / 'merged'
            scene = valid / 'scenes/scene-test'
            write(empty / 'scenes/scene-test/status.json', {'state': 'prepared'})
            write(empty / 'scenes/scene-test/manifest.json', {'bundles': []})
            write(scene / 'status.json', {'state': 'prepared'})
            checkpoint = base / 'checkpoint'; checkpoint.touch()
            cache = scene / 'captures.captures.pt'; cache.touch()
            write(scene / 'captures.json', dict(scene='scene-test', checkpoint=str(checkpoint),
                  step=30000, train_from_world=[[1]], time_offset=0, sensor_ids={}))
            cameras = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
                       'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
            plan = scene / 'plan.json'
            write(plan, dict(instance_token='instance', rows=[dict(camera=c,
                  sample_data_token=c, timestamp_us=100+i) for i, c in enumerate(cameras)]))
            write(scene / 'manifest.json', dict(captures=str(cache), motion_export={},
                  bundles=[dict(members=[dict(plan=str(plan), kind='rigid')])]))
            rows = scan([empty, valid], output, set())
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['groups'], 1)
            latest = json.loads((output / 'scenes/scene-test/latest.json').read_text())
            self.assertTrue(Path(latest['manifest']).is_file())


if __name__ == '__main__':
    unittest.main()
