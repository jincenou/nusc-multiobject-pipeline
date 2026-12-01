import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec=importlib.util.spec_from_file_location('dedup',Path(__file__).resolve().parents[1]/'tools/supplement_library_dedup.py')
dedup=importlib.util.module_from_spec(spec);spec.loader.exec_module(dedup)


class LibraryDedupTest(unittest.TestCase):
    def test_producer_namespace_does_not_hide_real_instance(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'manifests').mkdir();(root/'asset.ply').write_bytes(b'payload')
            token='a'*32
            row=dict(uid='vehicles_json:scene:asset',dataset='vehicles_json_20261105',status='keep',source_path='asset.ply',
                     provenance={'source':{'dataset':'nuscenes','instance_token':token}})
            (root/'manifests/asset_library_rigid.json').write_text(json.dumps({'assets':[row]}))
            index,_=dedup.library_index(root)
            novel,reuse=dedup.split_routes([{'obj_id':'known','source':{'instance_token':token}},
                                           {'obj_id':'new','source':{'instance_token':'b'*32}}],index)
            self.assertEqual([r['obj_id'] for r in novel],['new'])
            self.assertEqual(reuse[0]['matches'][0]['action'],'reuse_existing')
            (root/'asset.ply').unlink();index,_=dedup.library_index(root)
            self.assertEqual(index[token][0]['action'],'hold_existing_for_review')

    def test_hashes_are_not_instance_identity(self):
        self.assertEqual(list(dedup.instance_tokens({'sha256':'a'*32,'sample_data_token':'b'*32})),[])


if __name__=='__main__':unittest.main()
