"""Ablate physical support bounds for native actor-ID removal.

Keep the native unedited target. Off-object actor Gaussians can represent scene
appearance, so actor-ID membership alone is not semantic deletion evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plans',type=Path,nargs='+',required=True)
    p.add_argument('--captures',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import numpy as np
    from PIL import Image
    import torch,yaml
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from native import load_model
    torch.set_num_threads(4)
    plans=[json.loads(path.read_text()) for path in a.plans]
    if len({p['instance_token'] for p in plans})!=1:raise ValueError('Mixed physical instances')
    cache=torch.load(a.captures,map_location='cpu',weights_only=False);meta=cache['result']
    checkpoint=Path(meta['checkpoint']);config=yaml.load((checkpoint.parent.parent/'config.yml').read_text(),Loader=yaml.Loader)
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    state={k.removeprefix('_model.'):v for k,v in saved['pipeline'].items() if k.startswith('_model.')}
    model=load_model(state,config.pipeline.model,saved['step'],'cuda:0')
    actor=next(row for row in meta['actors'] if row['instance_token']==plans[0]['instance_token'])
    original=model.gauss_params;owned=original['id'].flatten()==actor['actor_id']
    size=model.dynamic_actors.actor_sizes[actor['actor_id']];local=original['means'];radius=3*original['scales'].exp().amax(-1)
    if not torch.isfinite(local[owned]).all() or not torch.isfinite(radius[owned]).all():raise ValueError('Nonfinite actor geometry')
    distance=(local.abs()-size/2).clamp_min(0).amax(-1)
    variants=dict(all_owned=owned,centers_within_025m=owned&(distance<=.25),
        support3sigma_within_025m=owned&(distance<=radius+.25),support3sigma_within_1m=owned&(distance<=radius+1.))
    lookup={str(path):i for i,path in enumerate(cache['images'])};views=[]
    a.output.mkdir(parents=True,exist_ok=True)
    def save(file,rgb):
        Image.fromarray(np.uint8(np.clip(rgb.detach().cpu().numpy()*255+.5,0,255))).save(file)
    with torch.inference_mode():
        for plan_path,plan in zip(a.plans,plans):
            output=a.output/plan_path.parent.name;output.mkdir(exist_ok=True)
            for row in plan['rows']:
                index=lookup[row['source']];camera=cache['cameras'][index:index+1].to('cuda:0')
                poses,_,ids=model.dynamic_actors.get_boxes2world(camera.times,flatten=True)
                if int((ids==actor['actor_id']).sum())!=1:raise ValueError('Actor absent at real exposure')
                target=model.get_camera_outputs(camera)['rgb'].clone();save(output/(row['camera']+'_target.png'),target)
                with Image.open(row['source']) as im:im.convert('RGB').crop((0,0,row['width'],row['height'])).save(output/(row['camera']+'_gt.png'))
                result=dict(plan=str(plan_path),camera=row['camera'],sample_data_token=row['sample_data_token'],timestamp_us=row['timestamp_us'],variants={})
                for name,remove in variants.items():
                    try:
                        model.gauss_params=torch.nn.ParameterDict({k:torch.nn.Parameter(value.detach()[~remove],requires_grad=False) for k,value in original.items()})
                        rgb=model.get_camera_outputs(camera)['rgb'];file=output/(row['camera']+'_'+name+'.png');save(file,rgb)
                        difference=(rgb-target).abs().amax(-1)
                        result['variants'][name]=dict(removed=int(remove.sum()),changed_pixels_over_1byte=int((difference>1/255).sum()),
                            mean_rgb_change=float((rgb-target).abs().mean()),sha256=hashlib.sha256(file.read_bytes()).hexdigest())
                    finally:model.gauss_params=original
                restored=model.get_camera_outputs(camera)['rgb'];error=float((restored-target).abs().max())
                if error!=0:raise ValueError('Target restoration failed')
                result['restoration_max_error']=error;views.append(result);print(json.dumps(result),flush=True)
    report=dict(status='diagnostic_requires_removal_and_background_review',instance_token=plans[0]['instance_token'],checkpoint=str(checkpoint),
        actor_id=actor['actor_id'],native_dimensions_wlh=size.cpu().tolist(),owned_gaussians=int(owned.sum()),
        variants={name:int(mask.sum()) for name,mask in variants.items()},
        support_rule='Fixed actor-local centers; conservative three-largest-standard-deviation radius; no per-camera mask clipping.',
        plans_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in a.plans},views=views)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
