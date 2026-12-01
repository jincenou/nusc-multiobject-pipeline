import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

from object_subsets import capture_signature, sample_subsets
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from render_object_subsets import load_bundle, sha, verified


class ObjectSubsetTests(unittest.TestCase):
    def test_complete_small_power_set(self):
        actual = sample_subsets('abcd', seed=9, context='scene:capture', additional_budget=100)
        expected = {x for k in range(1, 5) for x in itertools.combinations('abcd', k)}
        self.assertEqual(set(actual), expected)
        self.assertEqual(len(actual), len(expected))

    def test_reordered_inventory_and_retries(self):
        kwargs = dict(seed=3, context='scene:exposures', additional_budget=23)
        self.assertEqual(sample_subsets('abcdefghi', **kwargs), sample_subsets('ihgfedcba', **kwargs))

    def test_large_population_bounded_and_balanced(self):
        items = [str(i) for i in range(100)]
        result = sample_subsets(items, seed=1, context='a', additional_budget=99)
        self.assertEqual(len(result), 199)
        self.assertEqual(len(set(result)), 199)
        self.assertEqual({len(x) for x in result[100:]}, set(range(2, 101)))
        self.assertEqual({x[0] for x in result[:100]}, set(items))

    def test_seed_changes_combinations_not_singleton_coverage(self):
        a = sample_subsets('abcdefgh', seed=1, context='a', additional_budget=12)
        b = sample_subsets('abcdefgh', seed=2, context='a', additional_budget=12)
        self.assertEqual(a[:8], b[:8])
        self.assertNotEqual(a[8:], b[8:])

    def test_reject_duplicate_identity_and_invalid_budget(self):
        with self.assertRaises(ValueError):
            sample_subsets(['a', 'a'], seed=1, context='a', additional_budget=1)
        with self.assertRaises(ValueError):
            sample_subsets(['a'], seed=1, context='a', additional_budget=-1)

    def test_six_exposure_validation(self):
        names = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
        plan = dict(rows=[dict(camera=c, sample_data_token=str(i), timestamp_us=100+i) for i, c in enumerate(names)])
        signature = capture_signature(plan)
        plan['rows'].reverse()
        self.assertEqual(signature, capture_signature(plan))
        plan['rows'][0]['sample_data_token'] = plan['rows'][1]['sample_data_token']
        with self.assertRaises(ValueError):
            capture_signature(plan)

    def test_joint_removal_restores_every_actor_after_failure(self):
        import torch
        from types import SimpleNamespace
        from native import remove_actors
        model = torch.nn.Module()
        model.dynamic_actors = SimpleNamespace(n_actors=3)
        original = torch.nn.ParameterDict(dict(
            id=torch.nn.Parameter(torch.tensor([[0.], [1.], [0.], [2.], [3.]])),
            means=torch.nn.Parameter(torch.arange(15.).reshape(5,3))))
        model.gauss_params = original
        with self.assertRaisesRegex(RuntimeError, 'interrupted'):
            with remove_actors(model, [1, 0]) as receipt:
                self.assertEqual(receipt['removed'], 3)
                self.assertEqual(model.gauss_params['id'].flatten().tolist(), [2., 3.])
                raise RuntimeError('interrupted')
        self.assertIs(model.gauss_params, original)
        self.assertEqual(model.gauss_params['id'].flatten().tolist(), [0., 1., 0., 2., 3.])

    def test_preflight_rejects_wrong_exposure_and_changed_motion(self):
        cameras = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); (root/'motion').mkdir()
            payload = root/'payload.npz'; payload.write_bytes(b'hash-bound-payload')
            plan = dict(instance_token='a', capture_group_key='g', rows=[dict(camera=c,
                sample_data_token=str(i), timestamp_us=100+i, source=f'{i}.jpg', asset_frame=0.)
                for i,c in enumerate(cameras)])
            path = root/'plan.json'; path.write_text(json.dumps(plan))
            motion = dict(plan_sha256=sha(path), rows=[dict(camera=r['camera'], timestamp_us=r['timestamp_us'],
                asset_frame=0., path=str(payload), sha256=sha(payload)) for r in plan['rows']])
            (root/'motion/manifest.json').write_text(json.dumps(motion))
            cache = dict(rows={r['sample_data_token']:dict(channel=r['camera'], timestamp=r['timestamp_us'],
                filename=r['source']) for r in plan['rows']}, capture_groups={'g':dict(zip(cameras, map(str,range(6))))})
            bundle = dict(members=[dict(plan=str(path), motion=str(root/'motion'))])
            actors = {'a':dict(gaussians=10)}
            self.assertEqual(list(load_bundle(bundle, cache, actors)[0]), ['a'])
            cache['rows']['0']['timestamp'] += 1
            with self.assertRaisesRegex(ValueError, 'Wrong physical exposure'):
                load_bundle(bundle, cache, actors)
            cache['rows']['0']['timestamp'] -= 1
            payload.write_bytes(b'mutated')
            with self.assertRaisesRegex(ValueError, 'Motion payload changed'):
                load_bundle(bundle, cache, actors)

    def test_resume_rejects_corrupt_image_and_changed_recipe(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name); image = root/'image.png'; image.write_bytes(b'image')
            cameras = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
            views = [dict(camera=c, sample_data_token=str(i), timestamp_us=i, instance_tokens=['a','b'],
                restoration_max_error=0, files={key:dict(path='image.png', sha256=sha(image))
                for key in ['input','target','gt','removed','alpha','native_actor_alpha']}) for i,c in enumerate(cameras)]
            recipe = dict(checkpoint='one', members={'a':{}, 'b':{}},
                          exposures=json.loads(json.dumps(capture_signature(dict(rows=views)))))
            report = dict(recipe=recipe, views=views)
            (root/'audit.json').write_text(json.dumps(report))
            self.assertTrue(verified(root, recipe))
            self.assertFalse(verified(root, dict(recipe, checkpoint='two')))
            report['views'][0]['camera'] = report['views'][1]['camera']
            (root/'audit.json').write_text(json.dumps(report))
            self.assertFalse(verified(root, recipe))
            report['views'][0]['camera'] = cameras[0]
            (root/'audit.json').write_text(json.dumps(report))
            image.write_bytes(b'corrupted')
            self.assertFalse(verified(root, recipe))


if __name__ == '__main__':
    unittest.main()
