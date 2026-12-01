import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from inventory import rigid_packages


class InventoryDiscoveryTests(unittest.TestCase):
    def test_migrated_catalogue_uses_library_relative_release_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            library = Path(tmp)
            (library / 'manifests').mkdir()
            (library / 'rigid').mkdir()
            asset = dict(uid='migrated', dataset='nuscenes',
                         source_path='releases/rigid/assets/rigid/car/example.ply')
            payload = library / asset['source_path']
            payload.parent.mkdir(parents=True)
            payload.write_bytes(b'ply\n')
            (library / 'manifests/asset_library_rigid.json').write_text(
                json.dumps(dict(assets=[asset])))
            (library / 'rigid/asset_library_rigid.json').write_text(
                json.dumps(dict(assets=[])))
            catalogue, packages = rigid_packages(library)
            self.assertEqual(catalogue, [asset])
            self.assertEqual(packages, [(asset, payload)])
            self.assertTrue(packages[0][1].is_file())

    def test_new_packages_are_found_and_existing_metadata_is_refreshed(self):
        with tempfile.TemporaryDirectory() as tmp:
            library = Path(tmp)
            root = library / 'rigid'
            root.mkdir()
            old = dict(uid='old', dataset='nuscenes', source_path='car/old/asset.ply', status='old')
            missing = dict(uid='missing', dataset='nuscenes', source_path='car/missing/asset.ply')
            (root / 'asset_library_rigid.json').write_text(json.dumps(dict(assets=[old, missing])))
            for category, name in [('car', 'old'), ('truck', 'new'), ('_archive', 'ignored')]:
                directory = root / category / name
                directory.mkdir(parents=True)
                (directory / 'asset.json').write_text(json.dumps(dict(uid=name, dataset='nuscenes', source_path='asset.ply', status='current')))
            catalogue, packages = rigid_packages(library)
            self.assertEqual(len(catalogue), 2)
            rows = {a['uid']: (a, p) for a, p in packages}
            self.assertEqual(set(rows), {'old', 'new', 'missing'})
            self.assertEqual(rows['old'][0]['status'], 'current')
            self.assertEqual(rows['new'][1], root / 'truck/new/asset.ply')
            self.assertFalse(rows['missing'][1].exists())


if __name__ == '__main__':
    unittest.main()
