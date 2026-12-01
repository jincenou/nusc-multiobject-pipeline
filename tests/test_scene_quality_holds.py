import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from scene_pair_service import held_instances, job_quality_holds, worker, plan_jobs


class QualityHoldTests(unittest.TestCase):
    def test_new_instance_is_not_misclassified_as_explicitly_empty(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            checkpoint = root/'weights'; checkpoint.write_text('fixture')
            model_config = root/'model.yml'; model_config.write_text('train_split_fraction: 1.0')
            inventory = root/'inventory.json'
            inventory.write_text(json.dumps(dict(assets=[dict(kind='human', asset_id='h',
                scene='s', instance_token='new', identity_verified=True)], checkpoints=[dict(
                step=30000, scene='s', path=str(checkpoint), config=str(model_config))])))
            prior = root/'prior.jsonl'
            prior.write_text('{"instance_token":"new"}\n'*2)
            report = root/'scenes/s/quality/summary.json'; report.parent.mkdir(parents=True)
            quality = dict(finite_weights=True, actor_position_max_error_m=0,
                           actor_rotation_max_error=0, gaussians_per_target={})
            config = dict(inventory=str(inventory), prior_records=str(prior),
                          reconstruction_root=name, run_root=str(root/'output'))
            report.write_text(json.dumps(quality))
            self.assertEqual(len(plan_jobs(config)), 1)
            quality['gaussians_per_target']['new'] = 0
            report.write_text(json.dumps(quality))
            self.assertEqual(len(plan_jobs(config)), 0)

    def test_saved_manifest_cannot_bypass_new_admission_hold(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            plan = root / 'plan.json'
            plan.write_text(json.dumps(dict(instance_token='bad')))
            (root / 'manifest.json').write_text(json.dumps(dict(bundles=[dict(members=[dict(plan=str(plan))])])))
            config = dict(quality_held_instances=[dict(scene='s', instance_token='bad', reason='residual')])
            job = dict(scene='s', output=name, assets=[dict(instance_token='good')])
            self.assertEqual(job_quality_holds(config, job), ['bad: residual'])
            # No model dependencies or GPU configuration are supplied: the hold
            # must return before importing or loading the reconstruction.
            worker(config, job, 0)
            self.assertEqual(json.loads((root / 'status.json').read_text())['state'], 'held')
            self.assertEqual(json.loads(plan.read_text())['instance_token'], 'bad')

    def test_scene_scope_does_not_hold_another_scene(self):
        config = dict(quality_held_instances=[dict(scene='s', instance_token='a', reason='geometry')])
        self.assertEqual(job_quality_holds(config, dict(scene='other', output='/unused', assets=[dict(instance_token='a')])), [])
        self.assertEqual(job_quality_holds(dict(excluded_scenes=['s']), dict(scene='s')), ['scene_explicitly_excluded'])

    def test_malformed_or_duplicate_rules_fail_closed(self):
        with self.assertRaises(ValueError): held_instances(dict(quality_held_instances=[dict(scene='s')]))
        row = dict(scene='s', instance_token='a', reason='geometry')
        with self.assertRaises(ValueError): held_instances(dict(quality_held_instances=[row, row]))


if __name__ == '__main__':
    unittest.main()
