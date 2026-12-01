import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from human_selection import load_selection


class PointSelectionTests(unittest.TestCase):
    def test_selection_cannot_cross_instances_runtimes_or_action_plans(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);plan=root/'plan.json';selection=root/'selection.json';indices=root/'kept_ids.npy'
            original=dict(instance_token='person1',rows=[dict(asset_frame=1.25)])
            plan.write_text(json.dumps(original))
            manifest=dict(source_hashes={'model':'hash1'},provenance={'selection':{'instance_token':'person1'}})
            np.save(indices,np.array([0,2,5],dtype=np.int64))
            proposal=dict(instance_token='person1',runtime_source_hashes=manifest['source_hashes'],original_gaussians=6,
                plan_sha256s=[hashlib.sha256(plan.read_bytes()).hexdigest()],evaluated_frames=[1.25],
                retained_gaussians=3,indices_file=indices.name,indices_sha256=hashlib.sha256(indices.read_bytes()).hexdigest())
            selection.write_text(json.dumps(proposal))
            ids,_=load_selection(selection,plan,manifest,6)
            np.testing.assert_array_equal(ids,[0,2,5])
            original['instance_token']='person2';plan.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError,'physical instance'):load_selection(selection,plan,manifest,6)
            original['instance_token']='person1';original['rows'][0]['asset_frame']=1.3;plan.write_text(json.dumps(original))
            with self.assertRaisesRegex(ValueError,'Plan was not evaluated'):load_selection(selection,plan,manifest,6)
            proposal['plan_sha256s']=[hashlib.sha256(plan.read_bytes()).hexdigest()];selection.write_text(json.dumps(proposal))
            with self.assertRaisesRegex(ValueError,'Action time'):load_selection(selection,plan,manifest,6)
            proposal['evaluated_frames']=[1.3];selection.write_text(json.dumps(proposal))
            with self.assertRaisesRegex(ValueError,'runtime'):load_selection(selection,plan,manifest,7)
            np.save(indices,np.array([0,2,2],dtype=np.int64))
            with self.assertRaisesRegex(ValueError,'Changed point'):load_selection(selection,plan,manifest,6)
            proposal['indices_sha256']=hashlib.sha256(indices.read_bytes()).hexdigest();selection.write_text(json.dumps(proposal))
            with self.assertRaisesRegex(ValueError,'repeated point'):load_selection(selection,plan,manifest,6)


if __name__=='__main__':unittest.main()
