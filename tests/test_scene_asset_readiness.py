import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from scene_asset_readiness import readiness_reasons
from scene_pair_service import worker


class SceneAssetReadinessTests(unittest.TestCase):
    def test_unreviewed_job_waits_before_loading_gpu_dependencies(self):
        with tempfile.TemporaryDirectory() as folder:
            job = dict(scene='scene-test', assets=[dict(asset_id='a')], output=folder)
            worker(dict(require_scene_asset_readiness=True), job, 0)
            self.assertEqual(json.loads((Path(folder)/'status.json').read_text())['state'], 'waiting_for_assets')

    def test_asset_or_checkpoint_changes_invalidate_review_and_registry_reloads(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            evidence = root/'review.json'; evidence.write_text('{}')
            registry = root/'ready.json'
            config = dict(require_scene_asset_readiness=True, scene_asset_readiness=str(registry))
            job = dict(scene='s', assets=[dict(asset_id='a'), dict(asset_id='b')], checkpoint=dict(path='/weights/v1'))
            self.assertTrue(readiness_reasons(config, job))
            record = dict(state='ready_for_pairs', version='v1', asset_ids=['b','a'],
                          checkpoint_path='/weights/v1', selection_review=str(evidence))
            registry.write_text(json.dumps(dict(scenes=dict(s=record))))
            self.assertEqual(readiness_reasons(config, job), [])
            job['assets'].append(dict(asset_id='new'))
            self.assertIn('scene_asset_set_changed_requires_review', readiness_reasons(config, job))
            job['assets'].pop(); job['checkpoint']['path']='/weights/v2'
            self.assertIn('scene_checkpoint_changed_requires_review', readiness_reasons(config, job))
            job['checkpoint']['path']='/weights/v1'; evidence.unlink()
            self.assertIn('scene_asset_selection_review_missing', readiness_reasons(config, job))
            registry.write_text('{incomplete')
            self.assertIn('scene_asset_readiness_registry_unreadable', readiness_reasons(config, job))

    def test_legacy_callers_and_scene_exclusions_remain_distinct(self):
        self.assertEqual(readiness_reasons({}, {}), [])
        with tempfile.TemporaryDirectory() as folder:
            worker(dict(require_scene_asset_readiness=True, excluded_scenes=['s']),
                   dict(scene='s', output=folder), 0)
            self.assertEqual(json.loads((Path(folder)/'status.json').read_text())['state'], 'held')


if __name__ == '__main__':
    unittest.main()
