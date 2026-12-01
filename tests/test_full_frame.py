from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'tools'))
from image_geometry import full_frame_gt, require_camera_geometry, require_image_geometry
from full_frame_inventory import check_identity, rigid_identity, checkpoint_record, nuscenes_source


class GeometryTests(unittest.TestCase):
    def test_cropped_capture_is_rejected_before_render(self):
        import numpy as np
        cameras=SimpleNamespace(height=np.array([900,900,900,820,900,900]),width=np.full(6,1600))
        with self.assertRaisesRegex(ValueError,'uncropped'):
            require_camera_geometry(cameras)
        cameras.height[:]=900
        require_camera_geometry(cameras)

    def test_triplet_and_mask_dimensions_must_all_match(self):
        import numpy as np
        good=np.zeros((900,1600),dtype=np.uint8)
        require_image_geometry(dict(input=good,target=good,gt=good,mask=good))
        with self.assertRaisesRegex(ValueError,'mask'):
            require_image_geometry(dict(input=good,target=good,gt=good,mask=good[:820]))

    def test_gt_keeps_bottom_rows_and_never_pads(self):
        from PIL import Image
        image=Image.new('RGB',(1600,900))
        image.putpixel((10,899),(17,111,239))
        result=full_frame_gt(image)
        self.assertEqual(result.tobytes(),image.tobytes())
        with self.assertRaisesRegex(ValueError,'no padding'):
            full_frame_gt(image.crop((0,0,1600,820)))


class IdentityTests(unittest.TestCase):
    def test_producer_namespace_keeps_explicit_nuscenes_source(self):
        asset=dict(uid='producer:asset',dataset='vehicles_json_20261105',provenance=dict(
            source=dict(dataset='nuscenes',scene_name='scene-0005',instance_token='official')))
        self.assertTrue(nuscenes_source(asset))
        self.assertEqual(rigid_identity(asset,{})[:3],('scene-0005','official',[]))
        asset['provenance']['source']['dataset']='waymo'
        self.assertFalse(nuscenes_source(asset))

    def test_reuse_verified_identity_without_obsolete_payload_path(self):
        asset=dict(uid='old',provenance=dict(scene_id='scene-0001',source={}))
        old={('rigid','old'):dict(scene='scene-0001',instance_token='official',identity_verified=True)}
        scene,token,errors,basis=rigid_identity(asset,old)
        self.assertEqual((scene,token,errors),('scene-0001','official',[]))
        self.assertIn('archived_verified_identity',basis)
        asset['provenance']['source']['instance_token']='conflict'
        self.assertIn('identity_claim_conflict',rigid_identity(asset,old)[2])

    def test_official_scene_and_supported_interval_are_required(self):
        instances={'a':dict(nbr_annotations=5),'b':dict(nbr_annotations=1)}
        scenes={'a':{'scene-0001'},'b':{'scene-0001'}}
        self.assertEqual(check_identity('scene-0001','a',instances,scenes),[])
        self.assertEqual(check_identity('scene-0002','a',instances,scenes),['official_scene_mismatch'])
        self.assertEqual(check_identity('scene-0001','b',instances,scenes),['singleton_without_supported_motion_interval'])

    def test_present_partial_optimized_model_is_not_marked_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp);(run/'nerfstudio_models').mkdir()
            checkpoint=run/'nerfstudio_models/step-000030000.ckpt';checkpoint.write_bytes(b'test')
            (run/'config.yml').write_text('pipeline:\n  dataparser: !!python/object:nuscenes_train_only.TrainOnlyNuScenesConfig\n    sequence: scene-0068\n    train_split_fraction: 0.5\n  model:\n    optimize_trajectories: true\n    use_camopt_in_eval: false\n')
            row=checkpoint_record(checkpoint)
            self.assertFalse(row['current_adapter_candidate'])
            self.assertIn('optimized_actor_trajectories_need_validation',row['errors'])
            self.assertFalse(row['full_frame_quality_verified'])


if __name__=='__main__':
    unittest.main()
