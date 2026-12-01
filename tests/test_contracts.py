import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'tools'))
from capture_groups import CAMERAS,build_capture_groups
from batch_worker import deduplicate_images


class CaptureTests(unittest.TestCase):
    def test_asynchronous_exposures_preserve_source_times_and_parent_tokens(self):
        rows={}
        for i,name in enumerate(CAMERAS):
            token=f'view{i}'
            rows[token]=dict(channel=name,token=token,timestamp=1000000+i*5000,
                filename=token+'.jpg',sample_token=f'parent{i}',is_key_frame=False)
        groups,description=build_capture_groups(rows,[r['filename'] for r in rows.values()],{})
        self.assertEqual(len(groups),1)
        key=next(iter(groups))
        self.assertEqual(set(groups[key].values()),set(rows))
        self.assertEqual(description[key]['exposure_span_us'],25000)
        self.assertIsNone(description[key]['official_sample_token'])
        self.assertEqual([r['timestamp'] for r in rows.values()],[1000000+i*5000 for i in range(6)])
        rows['view5']['timestamp']+=200000
        self.assertEqual(build_capture_groups(rows,[r['filename'] for r in rows.values()],{})[0],{})

    def test_missing_camera_never_becomes_a_duplicate_view(self):
        row=dict(channel='CAM_FRONT',token='front',timestamp=1,filename='front.jpg',sample_token='p',is_key_frame=False)
        self.assertEqual(build_capture_groups({'front':row},['front.jpg'],{})[0],{})


class StorageTests(unittest.TestCase):
    def test_repeated_exposure_shares_storage_and_rejects_changed_pixels(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            audit=dict(scene='scene-test',views=[dict(sample_data_token='camera-exposure',files={})])
            for i in [1,2]:
                group=root/f'group{i}';(group/'rendered').mkdir(parents=True)
                for suffix in ['input','target','gt']:
                    payload=suffix.encode();path=group/'rendered'/(suffix+'.png');path.write_bytes(payload)
                    audit['views'][0]['files'][suffix]=dict(path=path.name,sha256=hashlib.sha256(payload).hexdigest())
                deduplicate_images(group,audit,root,root/'asset')
            self.assertEqual((root/'group1/rendered/input.png').stat().st_ino,(root/'group2/rendered/input.png').stat().st_ino)
            group=root/'group3';(group/'rendered').mkdir(parents=True)
            (group/'rendered/input.png').write_bytes(b'changed')
            audit['views'][0]['files']={'input':dict(path='input.png',sha256=hashlib.sha256(b'changed').hexdigest())}
            with self.assertRaises(ValueError):deduplicate_images(group,audit,root,root/'asset')
            self.assertEqual((root/'group1/rendered/input.png').read_bytes(),b'input')


class NativeEditTests(unittest.TestCase):
    def test_failed_edit_restores_original_parameter_objects(self):
        import torch
        from types import SimpleNamespace
        from native import remove_actors
        model=torch.nn.Module()
        model.dynamic_actors=SimpleNamespace(n_actors=2)
        original=torch.nn.ParameterDict(dict(id=torch.nn.Parameter(torch.tensor([[0.],[1.],[2.]])),means=torch.nn.Parameter(torch.arange(9.).reshape(3,3))))
        model.gauss_params=original
        with self.assertRaisesRegex(RuntimeError,'render failed'):
            with remove_actors(model,[1]):
                self.assertEqual(len(model.gauss_params['id']),2)
                raise RuntimeError('render failed')
        self.assertIs(model.gauss_params,original)
        torch.testing.assert_close(model.gauss_params['means'],torch.arange(9.).reshape(3,3))


class ReferenceMaskTests(unittest.TestCase):
    def test_thumbnail_restores_to_native_coordinates_and_crop(self):
        from PIL import Image,ImageDraw
        from source_masks import restore_reference_alpha
        rgba=Image.new('RGBA',(857,437))
        ImageDraw.Draw(rgba).rectangle((120,90,500,300),fill=(40,50,60,255))
        rgba.thumbnail((768,768),Image.Resampling.LANCZOS)
        restored,info=restore_reference_alpha(rgba,[313,409,1170,846],(1600,900),(1600,820))
        self.assertTrue(info['restored_thumbnail'])
        self.assertEqual(restored.size,(1600,820))
        self.assertEqual(restored.getpixel((600,600)),255)
        self.assertEqual(restored.getpixel((200,600)),0)
        box=restored.point(lambda x:255 if x>128 else 0).getbbox()
        for actual,expected in zip(box,(433,499,814,710)):
            self.assertLessEqual(abs(actual-expected),1)

    def test_distorted_or_unbound_crop_is_rejected(self):
        from PIL import Image
        from source_masks import restore_reference_alpha
        with self.assertRaisesRegex(ValueError,'aspect ratio'):
            restore_reference_alpha(Image.new('RGBA',(400,200)),[0,0,800,800],(1600,900),(1600,900))
        with self.assertRaisesRegex(ValueError,'outside'):
            restore_reference_alpha(Image.new('RGBA',(10,10)),[-1,0,9,10],(1600,900),(1600,900))


if __name__=='__main__':unittest.main()
