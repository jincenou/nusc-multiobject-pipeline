import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import plan_scene_delta as delta


class PartialDeltaTests(unittest.TestCase):
    def fixture(self, folder, state='finished_with_failures'):
        root = Path(folder)
        checkpoint = root/'model/weights/checkpoint'
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_text('weights')
        (root/'model/config.yml').write_text('config')
        cache = root/'captures.captures.pt'
        (root/'captures.json').write_text(json.dumps(dict(scene='s', checkpoint=str(checkpoint))))
        manifest = root/'manifest.json'
        manifest.write_text(json.dumps(dict(captures=str(cache), bundles=[])))
        prior = root/'prior'; prior.mkdir()
        (prior/'status.json').write_text(json.dumps(dict(state=state, counters=dict(failed=1))))
        group = prior/'groups/completed'; group.mkdir(parents=True)
        recipe = dict(scene='s', scene_identity=dict(checkpoint_sha256=delta.sha(checkpoint),
                      config_sha256=delta.sha(root/'model/config.yml'), local_edit_envelope=True),
                      exposures=[], members={})
        (group/'audit.json').write_text(json.dumps(dict(recipe=recipe)))
        return manifest, prior, root/'output'

    def test_partial_failure_reuses_only_verified_completed_audits(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest, prior, output = self.fixture(folder)
            with patch.object(delta, 'verified', return_value=True) as verify:
                report = delta.build(manifest, [prior], output)
            verify.assert_called_once()
            self.assertEqual(report['prior_group_count'], 1)
            self.assertEqual(report['prior_failures'][0]['failed_groups'], 1)

    def test_partial_failure_does_not_bypass_file_integrity(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest, prior, output = self.fixture(folder)
            with patch.object(delta, 'verified', return_value=False):
                with self.assertRaisesRegex(ValueError, 'Changed prior output'):
                    delta.build(manifest, [prior], output)
            self.assertFalse(output.exists())

    def test_retired_subset_is_not_reused_or_verified_as_missing_output(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest, prior, output = self.fixture(folder)
            audit = prior/'groups/completed/audit.json'
            (audit.parent/'retired_output.json').write_text(json.dumps(dict(
                schema=1, reason='redundant_combination_same_capture',
                audit_sha256=delta.sha(audit), retained_audit_sha256='a'*64,
                published_dataset='/published')))
            with patch.object(delta, 'verified', return_value=False) as verify:
                report = delta.build(manifest, [prior], output)
            verify.assert_not_called()
            self.assertEqual(report['prior_group_count'], 0)

    def test_running_or_waiting_batches_remain_unavailable(self):
        for state in ['running', 'waiting_for_disk', 'failed', None]:
            with self.subTest(state=state), tempfile.TemporaryDirectory() as folder:
                manifest, prior, output = self.fixture(folder, state)
                with self.assertRaisesRegex(ValueError, 'must finish'):
                    delta.build(manifest, [prior], output)
                self.assertFalse(output.exists())

    def test_package_policy_is_inherited_without_explicit_override(self):
        with tempfile.TemporaryDirectory() as folder:
            manifest, prior, output = self.fixture(folder)
            spec = json.loads(manifest.read_text())
            spec['combination_policy'] = 'all_eligible_once'
            manifest.write_text(json.dumps(spec))
            with patch.object(delta, 'verified', return_value=True), patch.object(
                    delta, 'plan_temporal_subsets', wraps=delta.plan_temporal_subsets) as planner:
                report = delta.build(manifest, [prior], output)
            self.assertEqual(planner.call_args.kwargs['combination_policy'], 'all_eligible_once')
            self.assertEqual(report['combination_policy'], 'all_eligible_once')
            self.assertEqual(json.loads((output/'manifest.json').read_text())['combination_policy'], 'all_eligible_once')


if __name__ == '__main__':
    unittest.main()
