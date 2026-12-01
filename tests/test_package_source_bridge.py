import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    'package_reviewed_supplement',
    Path(__file__).resolve().parents[1]/'tools/package_reviewed_supplement.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class PackageSourceBridgeTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name)
        self.metadata = {'provenance': {
            'scene_id': 'scene-test', 'instance_token': 'instance-test',
            'source': {'scene_id': 'scene-test', 'instance_token': 'instance-test'},
            'real_images': [{'source_image': 'real.jpg', 'sha256': 'real-mask'}]}}

    def test_real_reference_bridge_and_reviewed_additions(self):
        module.write_source_camera(self.path, self.metadata)
        source = self.path/'source_camera.json'
        data = json.loads(source.read_text())
        self.assertEqual(data['real_images'], self.metadata['provenance']['real_images'])
        data['real_images'].append({'source_image': 'independent-real-exposure.jpg'})
        source.write_text(json.dumps(data))
        module.write_source_camera(self.path, self.metadata)
        self.assertEqual(json.loads(source.read_text()), data)

    def test_conflicting_existing_instance_is_not_silently_reused(self):
        module.write_source_camera(self.path, self.metadata)
        source = self.path/'source_camera.json'
        data = json.loads(source.read_text())
        data['instance_token'] = 'another-instance'
        source.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'Existing source identity mismatch'):
            module.write_source_camera(self.path, self.metadata)

    def test_inconsistent_provenance_cannot_create_source(self):
        self.metadata['provenance']['source']['scene_id'] = 'another-scene'
        with self.assertRaisesRegex(ValueError, 'Package source identity mismatch'):
            module.write_source_camera(self.path, self.metadata)
        self.assertFalse((self.path/'source_camera.json').exists())


if __name__ == '__main__':
    unittest.main()
