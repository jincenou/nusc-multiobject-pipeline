"""CPU validation of actual old/new parsers with real nuScenes sensor records.

No training, checkpoint mutation, synthetic image padding or CUDA rendering.
This proves image geometry and calibration, not unseen-border render quality.
"""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--upstream',type=Path,required=True)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--scenes',nargs='+',default=['scene-0103','scene-0164'])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    sys.path.insert(0,str(a.source.resolve()))
    import numpy as np
    import torch
    from PIL import Image
    from nerfstudio.data.dataparsers.nuscenes_dataparser import NuScenes
    from nerfstudio.data.datasets.base_dataset import InputDataset
    torch.set_num_threads(4)
    spec=importlib.util.spec_from_file_location('legacy_nuscenes_geometry',a.upstream/'nerfstudio/data/dataparsers/nuscenes_dataparser.py')
    legacy=importlib.util.module_from_spec(spec);sys.modules[spec.name]=legacy;spec.loader.exec_module(legacy)
    def read(name):
        print('Reading',name,flush=True)
        return json.loads((a.raw/'v1.0-trainval'/(name+'.json')).read_text())
    scenes={r['name']:r for r in read('scene') if r['name'] in a.scenes}
    scene_tokens={r['token'] for r in scenes.values()}
    samples={r['token']:r for r in read('sample') if r['scene_token'] in scene_tokens}
    streams={r['token']:r for r in read('sample_data') if r['sample_token'] in samples}
    calib={r['token']:r for r in read('calibrated_sensor')}
    pose_tokens={s['ego_pose_token'] for s in streams.values()}
    poses={r['token']:r for r in read('ego_pose') if r['token'] in pose_tokens}
    tables=dict(sample=samples,sample_data=streams,calibrated_sensor=calib,ego_pose=poses)
    # Official sample.json has prev/next links; NuScenes decorates it with data.
    for row in samples.values():
        row['data']={}
    sensors={r['token']:r['channel'] for r in read('sensor')}
    for row in streams.values():
        if row['is_key_frame']:
            channel=sensors[calib[row['calibrated_sensor_token']]['sensor_token']]
            samples[row['sample_token']]['data'][channel]=row['token']
    nusc=SimpleNamespace(get=lambda table,token:tables[table][token])
    reports=[]
    for name,scene in sorted(scenes.items()):
        outputs=[]
        for cls in [legacy.NuScenes,NuScenes]:
            parser=cls.__new__(cls)
            parser.config=SimpleNamespace(cameras=('all',),sequence=name,data=a.raw)
            parser.scene=scene;parser.nusc=nusc
            outputs.append(parser._get_cameras())
        (old,old_images),(new,new_images)=outputs
        assert old_images==new_images
        assert bool(((new.height==900)&(new.width==1600)).all())
        for attr in ['fx','fy','cx','cy','camera_to_worlds','times']:
            assert torch.equal(getattr(old,attr),getattr(new,attr)),attr
        assert torch.equal(old.metadata['sensor_idxs'],new.metadata['sensor_idxs'])
        checks=[]
        for sensor in range(6):
            idx=int(torch.where(new.metadata['sensor_idxs'].reshape(-1)==sensor)[0][0])
            with Image.open(new_images[idx]) as image:
                assert image.size==(1600,900)
                pixels=np.array(image.convert('RGB'))
            dataset=InputDataset.__new__(InputDataset)
            dataset.scale_factor=1.0;dataset.cameras=new
            dataset._dataparser_outputs=SimpleNamespace(image_filenames=new_images,alpha_color=None)
            full=dataset.get_image_float32(idx)
            assert tuple(full.shape)==(900,1600,3)
            assert np.array_equal((full.numpy()*255).round().astype(np.uint8),pixels)
            dataset.cameras=old
            cropped=dataset.get_image_float32(idx)
            old_h=int(old.height[idx].item())
            assert torch.equal(full[:old_h],cropped)
            checks.append(dict(sensor_index=sensor,source=str(new_images[idx]),
                old_height=old_h,new_height=900,width=1600,
                full_frame_pixels_equal_original=True,overlapping_pixels_equal_legacy=True))
        reports.append(dict(scene=name,exposures=len(new_images),
            old_dimensions=dict(Counter(f'{int(h)}x{int(w)}' for h,w in zip(old.height.reshape(-1),old.width.reshape(-1)))),
            new_dimensions={'900x1600':len(new_images)},
            intrinsics_poses_timestamps_unchanged=True,source_image_checks=checks))
    report=dict(status='passed_cpu_geometry',scenes=reports,
        source=str(a.source.resolve()),upstream=str(a.upstream.resolve()),
        training_started=False,gpu_render_performed=False,
        old_checkpoint_border_quality='unverified_requires_GPU_render_against_original_bottom_rows')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':main()
