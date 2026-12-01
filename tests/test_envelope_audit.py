"""Reject background damage even when a render's own hashes are consistent."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from audit_local_envelope import compare,equivalent_motion_manifests


class EnvelopeAuditTests(unittest.TestCase):
    def test_regenerated_motion_may_move_but_cannot_change_exposure_or_payload(self):
        import copy
        old=dict(plan_sha256='plan',runtime_source_hashes={'runtime':'hash'},rows=[dict(camera=str(i),timestamp_us=i,
            asset_frame=i/3,sha256='exact-payload-'+str(i),gaussians=100,sh_degree=3,path='/old/'+str(i)) for i in range(6)])
        new=copy.deepcopy(old);new['point_selection']=None
        for row in new['rows']:row['path']=row['path'].replace('/old/','/new/')
        equivalent_motion_manifests(old,new)
        new['rows'][0]['sha256']='changed-payload'
        with self.assertRaisesRegex(ValueError,'Regenerated motion changed'):equivalent_motion_manifests(old,new)

    def test_self_consistent_render_cannot_edit_unrelated_background(self):
        import numpy as np
        from PIL import Image
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);old=root/'original/rendered';new=root/'edited/rendered'
            old.mkdir(parents=True);new.mkdir(parents=True)
            (old.parent/'motion').mkdir();manifest=old.parent/'motion/manifest.json';manifest.write_text('{}')
            sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
            cameras=['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT']
            baseline=dict(plan_sha256='plan',scene='scene',instance_token='instance',checkpoint='checkpoint',views=[])
            edited=dict(baseline,views=[],local_edit_envelope=True,motion_manifest_sha256=sha(manifest))
            for camera in cameras:
                base_view=dict(camera=camera,sample_data_token=camera,timestamp_us=1,world_from_native=[],asset_frame=0,
                    restoration_max_error=0,alpha_mass_projected=0,files={})
                changed=dict(base_view,files={})
                for directory,view in [(old,base_view),(new,changed)]:
                    for suffix in ['input','target','gt','alpha','removed','native_actor_alpha']:
                        array=np.zeros((8,8),dtype=np.uint8) if suffix in ['alpha','native_actor_alpha'] else np.full((8,8,3),100,dtype=np.uint8)
                        file=directory/f'{camera}_{suffix}.png';Image.fromarray(array).save(file)
                        view['files'][suffix]=dict(path=file.name,sha256=sha(file))
                full=new/f'{camera}_full_removed.png';full.write_bytes((old/f'{camera}_removed.png').read_bytes())
                mask=new/f'{camera}_edit_envelope.png';Image.fromarray(np.zeros((8,8),dtype=np.uint8)).save(mask)
                changed['removal_envelope']=dict(full_removed_sha256=sha(full),envelope_sha256=sha(mask),affected_pixels=0)
                baseline['views'].append(base_view);edited['views'].append(changed)
            (old/'audit.json').write_text(json.dumps(baseline));(new/'audit.json').write_text(json.dumps(edited))
            self.assertEqual(len(compare(old,new)['views']),6)
            damaged=new/'CAM_FRONT_removed.png'
            pixels=np.full((8,8,3),100,dtype=np.uint8);pixels[0,0]=120;Image.fromarray(pixels).save(damaged)
            edited['views'][1]['files']['removed']['sha256']=sha(damaged)
            (new/'audit.json').write_text(json.dumps(edited))
            with self.assertRaisesRegex(ValueError,'Background edited outside envelope'):compare(old,new)


if __name__=='__main__':unittest.main()
