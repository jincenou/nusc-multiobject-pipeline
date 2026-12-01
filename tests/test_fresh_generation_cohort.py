import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import generation_cohort as cohort
from tools import freeze_reviewed_supplement as freezer


class FreshGenerationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.policy = self.root / 'new/generation_cohort.json'
        self.write(self.policy, dict(schema_version=1, cohort_id='fresh_test',
                                    generation_policy='fresh_once_per_physical_instance',
                                    legacy_asset_library_lookup=False, reuse_legacy_generations=False))
        self.ref = cohort.load_cohort(self.policy)
        self.token = 'a' * 32
        self.route = dict(obj_id='new-object', source=dict(instance_token=self.token))

    def write(self, p, value):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(value))

    def test_fresh_does_not_query_legacy_library(self):
        with patch('tools.supplement_library_dedup.library_index', side_effect=AssertionError('legacy read')):
            index, evidence = cohort.library_index_for_cohort(self.ref)
        self.assertEqual(index, {})
        self.assertFalse(evidence['queried'])

    def test_legacy_default_still_uses_legacy_index(self):
        with patch('tools.supplement_library_dedup.library_index', return_value=({'old': []}, {'queried': True})) as query:
            self.assertEqual(cohort.library_index_for_cohort(None)[0], {'old': []})
        query.assert_called_once_with()

    def test_frozen_policy_cannot_be_swapped_or_changed(self):
        self.assertEqual(cohort.load_cohort(frozen=self.ref), self.ref)
        with self.assertRaisesRegex(ValueError, 'differs'):
            cohort.load_cohort(self.root / 'another.json', self.ref)
        self.policy.write_text(self.policy.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'changed'):
            cohort.load_cohort(frozen=self.ref)

    def test_legacy_receipt_does_not_block_new_cohort(self):
        old = cohort.registry_for_cohort(self.root, None)
        self.write(old / (self.token + '.json'), {'state': 'generated_pending_curation'})
        new = cohort.registry_for_cohort(self.root, self.ref)
        routes, pending = cohort.partition_routes([self.route], new, self.root / 'batch', self.ref)
        self.assertEqual(routes, [self.route])
        self.assertEqual(pending, [])
        self.assertNotEqual(old, new)

    def test_existing_cohort_attempt_and_alias_never_launch_twice(self):
        registry = cohort.registry_for_cohort(self.root, self.ref)
        alias = 'b' * 32
        routes = [self.route, dict(obj_id='same-physical', source=dict(instance_token=alias))]
        with patch.object(cohort, 'identity_aliases', return_value={self.token: self.token, alias: self.token}):
            fresh, pending = cohort.partition_routes(routes, registry, self.root / 'batch', self.ref)
            self.assertEqual(fresh, [self.route])
            self.assertEqual(len(pending), 1)
            for state in ['reserved_or_resuming', 'generated_pending_curation', 'failed_no_automatic_retry']:
                self.write(registry / (self.token + '.json'), {'state': state})
                fresh, pending = cohort.partition_routes(routes, registry, self.root / 'batch', self.ref)
                self.assertEqual(fresh, [])
                self.assertEqual(len(pending), 2)

    def test_freezer_ignores_old_asset_action_and_binds_fresh_policy(self):
        pool = self.root / 'pool'; pool.mkdir(); (pool / 'ownership').mkdir()
        source = pool / 'camera__100.jpg'; source.write_bytes(b'source')
        rgba = pool / 'rgba.png'; rgba.write_bytes(b'rgba')
        digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        view = dict(source=str(source), source_sha256=digest(source), rgba_path=str(rgba), sha256=digest(rgba),
                    camera='CAM_FRONT', sample_data_token='exposure', annotation_token='annotation',
                    sample_token='sample', bbox_xyxy=[0, 0, 10, 10], crop_box=[0, 0, 10, 10], anchor=str(rgba))
        selected = dict(review_id='r', scene='scene-test', instance_token=self.token,
                        category='vehicle.car', selected_view=view, asset_action='reuse_existing')
        self.write(pool / 'selected.json', [selected])
        self.write(pool / 'segmented_assets.json', [dict(selected, views=[view])])
        reviews = pool / 'reviews.json'
        self.write(reviews, [dict(review_id='r', instance_token=self.token, view_index=0, decision='accept_for_generation',
                                 rgba_sha256=digest(rgba), generation_category='vehicle.car', description='Exact car', note='Reviewed')])
        out = self.root / 'batch'
        args = ['freeze', '--pool', str(pool), '--reviews', str(reviews), '--output', str(out),
                '--gt-source-only', '--fresh-cohort', str(self.policy)]
        with patch('sys.argv', args), patch('tools.supplement_library_dedup.library_index', side_effect=AssertionError('legacy read')), \
                patch.object(freezer, 'vehicle_scale_block', return_value=None), \
                patch.object(freezer, 'obstacle_source_block', return_value=None), \
                patch('tools.source_screening_state.valid_segment', return_value=True), contextlib.redirect_stdout(io.StringIO()):
            freezer.main()
        result = json.loads((out / 'asset_routes.json').read_text())
        self.assertEqual(result['generation_cohort'], self.ref)
        self.assertEqual(len(result['assets']), 1)
        self.assertTrue(result['assets'][0]['obj_id'].endswith('__fresh_test'))


if __name__ == '__main__':
    unittest.main()
