"""Audit native reconstruction and save six-camera evidence; never certify pairs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['run','raw','source','prepared','hasim','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--expected-step',type=int,default=30000)
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0,str(a.source.resolve()))
    import torch
    import numpy as np
    from PIL import Image
    import yaml
    from probe_native import hasim_modules
    from native import load_model,capture_cameras,remove_actors
    from image_geometry import full_frame_gt, require_camera_geometry, require_image_geometry
    torch.set_num_threads(4)
    a.output.mkdir(parents=True,exist_ok=True)
    checkpoint=max((a.run/'nerfstudio_models').glob('step-*.ckpt'))
    saved=torch.load(checkpoint,map_location='cpu')
    assert saved['step']==a.expected_step,'Unexpected final training step'
    bad=[k for k,v in saved['pipeline'].items() if isinstance(v,torch.Tensor) and
         v.is_floating_point() and not bool(torch.isfinite(v).all())]
    if bad:raise ValueError('Non-finite model tensors: '+str(bad))
    state={k.removeprefix('_model.'):v for k,v in saved['pipeline'].items() if k.startswith('_model.')}
    config=yaml.load((a.run/'config.yml').read_text(),Loader=yaml.Loader)
    meta=hasim_modules(a.hasim).recover_metadata(config,a.raw,state)
    assert meta['actor_position_max_error_m']<1e-5 and meta['actor_rotation_max_error']<1e-5
    prepared=json.loads(a.prepared.read_text())
    by_token={actor['uuid']:i for i,actor in enumerate(meta['actors'])}
    assert set(prepared['editable_instance_tokens'])<=set(by_token),'Missing native target identity'
    ids=state['gauss_params.id'].reshape(-1)
    counts={token:int((ids==by_token[token]).sum()) for token in prepared['editable_instance_tokens']}
    empty=[token for token,count in counts.items() if count==0]
    cameras,images=capture_cameras(meta)
    require_camera_geometry(cameras)
    sensors=cameras.metadata['sensor_idxs'].reshape(-1)
    physical={name:index for name,index in meta['sensor_ids'].items() if name.startswith('CAM_')}
    assert len(physical)==6
    model=load_model(state,config.pipeline.model,int(saved['step']),a.device)
    def render(index,raw=False):
        with torch.no_grad():rgb=model.get_camera_outputs(cameras[index:index+1].to(a.device))['rgb'].cpu().numpy()
        require_image_geometry({'reconstruction':rgb})
        if not np.isfinite(rgb).all():raise ValueError('Non-finite rendered RGB')
        return rgb if raw else np.uint8(np.clip(rgb*255+.5,0,255))
    def save(name,array):
        if array.dtype!=np.uint8:array=np.uint8(np.clip(array*255+.5,0,255))
        path=a.output/name;Image.fromarray(array).save(path)
        return dict(path=name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    views=[]
    for name,sensor in sorted(physical.items()):
        indices=(sensors==sensor).nonzero().reshape(-1).tolist()
        assert len(indices)>=3
        for fraction in [.25,.5,.75]:
            index=indices[round((len(indices)-1)*fraction)]
            rgb=render(index);h,w=rgb.shape[:2]
            with Image.open(images[index]) as im:gt=np.asarray(full_frame_gt(im))
            mse=float(np.mean((rgb.astype(np.float32)/255-gt.astype(np.float32)/255)**2))
            stem=name+'_'+str(index)
            views.append(dict(camera=name,index=index,model_time=float(cameras.times[index].item()),
                              height=h,width=w,
                              real_image=str(images[index]),psnr_db=100 if mse==0 else -10*math.log10(mse),
                              target=save(stem+'_target.png',rgb),gt=save(stem+'_gt.png',gt)))
    removal=[]
    # These are review probes, not proof that every target is completely removed.
    for token in [t for t in prepared['editable_instance_tokens'] if counts[t]>0][:3]:
        actor_id=by_token[token];times=meta['actors'][actor_id]['timestamps']
        midpoint=float((times.min()+times.max())/2)
        for name,sensor in sorted(physical.items()):
            indices=(sensors==sensor).nonzero().reshape(-1)
            index=int(indices[torch.argmin(torch.abs(cameras.times[indices].reshape(-1)-midpoint))])
            target=render(index,raw=True)
            with remove_actors(model,[actor_id]):removed=render(index,raw=True)
            restored=render(index,raw=True)
            if not np.array_equal(target,restored):raise ValueError('Original scene restoration changed RGB')
            stem='removal_'+token+'_'+name
            removal.append(dict(instance_token=token,actor_id=actor_id,camera=name,index=index,
                                changed_pixels=int(np.any(np.abs(target-removed)>1/255,axis=2).sum()),
                                target=save(stem+'_target.png',target),removed=save(stem+'_removed.png',removed)))
    summary=dict(scene=prepared['scene'],checkpoint=str(checkpoint),step=int(saved['step']),
                 checkpoint_bytes=checkpoint.stat().st_size,finite_weights=True,
                 actor_position_max_error_m=meta['actor_position_max_error_m'],
                 actor_rotation_max_error=meta['actor_rotation_max_error'],
                 identity_coverage=len(counts),gaussians_per_target=counts,empty_target_actors=empty,
                 views=views,removal_probes=removal,training_quality_certified=False,
                 status='hold_missing_actor_gaussians' if empty else 'needs_visual_and_per_asset_review',
                 limitations=['Training-view PSNR is diagnostic, not held-out generalization.',
                              'Sparse removal probes do not certify residual removal for every asset.',
                              'Identity, geometry, occlusion and complete pair contracts require asset-level approval.'])
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(dict(scene=prepared['scene'],views=len(views),removal_probes=len(removal),status=summary['status'])),flush=True)


if __name__=='__main__':main()
