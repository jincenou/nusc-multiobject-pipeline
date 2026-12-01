import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from run_registered_asset_batch import sha, validate_registration


class RegisteredAssetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        scene = self.root/'scenes/scene-test'
        data = scene/'data/v1.0-trainval'
        data.mkdir(parents=True)
        (data/'sample_annotation.json').write_text(json.dumps([
            dict(token='ann', instance_token='instance', sample_token='sample')]))
        (data/'sample_data.json').write_text(json.dumps([
            dict(token='exposure', sample_token='sample', timestamp=123, filename='samples/source.jpg')]))
        prepared = scene/'prepared.json'
        prepared.write_text(json.dumps(dict(scene='scene-test', data=str(data.parent),
            editable_instance_tokens=['instance'])))
        source = self.root/'source.jpg'; source.write_bytes(b'physical exposure')
        mask = self.root/'mask.png'; mask.write_bytes(b'reviewed mask')
        self.route = dict(scene_id='scene-test', route='H', source=dict(
            instance_token='instance', annotation_token='ann', sample_data_token='exposure',
            timestamp_us=123, source_image=str(source), source_sha256=sha(source),
            registration_sha256=sha(prepared)), real_images=[dict(rgba_path=str(mask),
            sha256=sha(mask), sample_data_token='exposure', quality_review=dict(accepted=True))])

    def test_registration_does_not_claim_native_ownership(self):
        proof = validate_registration(self.route, self.root)
        self.assertTrue(proof['registered'])
        self.assertFalse(proof['native_ownership_verified'])

    def test_wrong_instance_or_time_rejected(self):
        for field, value in [('instance_token', 'other'), ('timestamp_us', 124)]:
            route = copy.deepcopy(self.route)
            route['source'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_registration(route, self.root)

    def test_mutated_mask_rejected(self):
        Path(self.route['real_images'][0]['rgba_path']).write_bytes(b'new mask')
        with self.assertRaises(ValueError):
            validate_registration(self.route, self.root)

    def test_different_exposure_mask_rejected(self):
        self.route['real_images'][0]['sample_data_token'] = 'other'
        with self.assertRaises(ValueError):
            validate_registration(self.route, self.root)

    def test_b0_keeps_real_source_as_provenance(self):
        self.route['route'] = 'B0'
        self.route['reviewed_source_images'] = self.route['real_images']
        self.route['real_images'] = []
        self.assertFalse(validate_registration(self.route, self.root)['native_ownership_verified'])


if __name__ == '__main__':
    unittest.main()
