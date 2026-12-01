"""Compare source-mask-supported static leakage removal on real observations.

Diagnostic only: two training silhouettes propose a static point set; a third
real exposure is held out. This is not production ownership or inpainting.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['plan','captures','masks','output']:p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    import numpy as np
    import torch,yaml
    from PIL import Image
    from scipy.ndimage import binary_dilation
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from native import load_model
    from source_masks import restore_reference_alpha
    torch.set_num_threads(4)
    plan=json.loads(a.plan.read_text());bindings=json.loads(a.masks.read_text())
    if Path(plan['asset']).parent.resolve()!=Path(bindings['asset']).resolve() and Path(plan['asset']).resolve()!=Path(bindings['asset']).resolve():
        raise ValueError('Source evidence belongs to another asset')
    cache=torch.load(a.captures,map_location='cpu',weights_only=False);meta=cache['result']
    ckpt=Path(meta['checkpoint']);config=yaml.load((ckpt.parent.parent/'config.yml').read_text(),Loader=yaml.Loader)
    saved=torch.load(ckpt,map_location='cpu',weights_only=False)
    state={k.removeprefix('_model.'):v for k,v in saved['pipeline'].items() if k.startswith('_model.')}
    model=load_model(state,config.pipeline.model,saved['step'],'cuda:0')
    actor=next(row for row in meta['actors'] if row['instance_token']==plan['instance_token'])
    original=model.gauss_params;ids=original['id'].flatten();static=ids>=model.dynamic_actors.n_actors;owned=ids==actor['actor_id']
    index={str(path):i for i,path in enumerate(cache['images'])};views=[]
    a.output.mkdir(parents=True,exist_ok=True)
    def save(path,value):
        value=value.detach().cpu().numpy() if isinstance(value,torch.Tensor) else value
        Image.fromarray(np.uint8(np.clip(value*255+.5,0,255))).save(path)
    with torch.inference_mode():
        for evidence in bindings['views']:
            if evidence.get('occlusion') not in ['none',None]:continue
            for key in ['source','rgba']:
                if hashlib.sha256(Path(evidence[key]).read_bytes()).hexdigest()!=evidence[key+'_sha256']:raise ValueError('Changed source evidence')
            official=cache['rows'][evidence['sample_data_token']]
            if official['timestamp']!=evidence['timestamp_us'] or official['channel']!=evidence['camera']:raise ValueError('Source exposure mismatch')
            i=index[evidence['source']];camera=cache['cameras'][i:i+1].to('cuda:0')
            poses,_,actor_ids=model.dynamic_actors.get_boxes2world(camera.times,flatten=True)
            pose=poses[actor_ids==actor['actor_id']]
            if len(pose)!=1:continue
            pose=pose[0];height,width=int(camera.height.item()),int(camera.width.item())
            with Image.open(evidence['source']) as source:
                with Image.open(evidence['rgba']) as rgba:mask,geometry=restore_reference_alpha(rgba,evidence['crop_box'],source.size,(width,height))
                gt=source.convert('RGB').crop((0,0,width,height))
            mask=np.asarray(mask,dtype=np.float32)/255
            target=model.get_camera_outputs(camera)['rgb'].clone();info=model.info
            xy=info['means2d'][0].long();valid=static&(xy[:,0]>=0)&(xy[:,0]<width)&(xy[:,1]>=0)&(xy[:,1]<height)&(info['radii'][0]>0).all(-1)
            keep=valid.nonzero().flatten();support=torch.zeros_like(valid);core=torch.as_tensor(mask>.9,device='cuda:0')
            support[keep]=core[xy[keep,1],xy[keep,0]]
            outside=torch.zeros_like(valid);expanded=torch.as_tensor(binary_dilation(mask>.1,iterations=3),device='cuda:0')
            outside[keep]=~expanded[xy[keep,1],xy[keep,0]]
            size=model.dynamic_actors.actor_sizes[actor['actor_id']]
            local=(original['means']-pose[:3,3])@pose[:3,:3]
            distance=(local.abs()-size/2).clamp_min(0).amax(-1)
            key=evidence['sample_data_token'];save(a.output/(key+'_target.png'),target);gt.save(a.output/(key+'_gt.png'));save(a.output/(key+'_source_alpha.png'),mask)
            views.append(dict(evidence=evidence,camera=camera,target=target,support=support,outside=outside,
                              distance=distance,mask=mask,mask_geometry=geometry,actor_position=pose[:3,3].cpu().tolist()))
        if len(views)<3:raise ValueError('Need at least three unoccluded observations for held-out diagnosis')
        training=views[:2];heldout=views[2:]
        positive=sum(v['support'].int() for v in training);negative=sum(v['outside'].int() for v in training)
        consensus=static&(positive==2)&(negative==0)
        near=torch.stack([v['distance'] for v in training]).amin(0)
        proposals={'owned_only':owned,'mask_consensus_within_025m':owned|(consensus&(near<=.25)),
                   'mask_consensus_within_1m':owned|(consensus&(near<=1.)),
                   'mask_consensus_unbounded_diagnostic':owned|consensus}
        report=dict(status='diagnostic_only_not_production_ownership',checkpoint=str(ckpt),instance_token=plan['instance_token'],
            source_masks_sha256=hashlib.sha256(a.masks.read_bytes()).hexdigest(),training_exposures=[v['evidence']['sample_data_token'] for v in training],
            heldout_exposures=[v['evidence']['sample_data_token'] for v in heldout],static_consensus_points=int(consensus.sum()),
            consensus_box_distance_quantiles=torch.quantile(near[consensus],torch.tensor([0.,.25,.5,.75,.95,1.],device='cuda:0')).cpu().tolist() if consensus.any() else [],
            views=[],training_quality_certified=False)
        np.save(a.output/'diagnostic_static_consensus_ids.npy',consensus.nonzero().flatten().cpu().numpy())
        for v in views:
            key=v['evidence']['sample_data_token'];row=dict(camera=v['evidence']['camera'],sample_data_token=key,
                held_out=key in report['heldout_exposures'],actor_position=v['actor_position'],
                consensus_inside_source_fraction=float((consensus&v['support']).sum()/consensus.sum().clamp_min(1)),variants={})
            baseline=None
            for variant,remove in proposals.items():
                try:
                    model.gauss_params=torch.nn.ParameterDict({k:torch.nn.Parameter(x.detach()[~remove],requires_grad=False) for k,x in original.items()})
                    rgb=model.get_camera_outputs(v['camera'])['rgb'];save(a.output/(key+'_'+variant+'.png'),rgb)
                    if baseline is None:baseline=rgb.clone()
                    change=(rgb-baseline).abs().amax(-1)>2/255
                    envelope=torch.as_tensor(binary_dilation(v['mask']>.1,iterations=8),device='cuda:0')
                    row['variants'][variant]=dict(additional_removed=int((remove&~owned).sum()),changed_pixels=int(change.sum()),changed_outside_source_envelope=int((change&~envelope).sum()))
                finally:model.gauss_params=original
            restored=model.get_camera_outputs(v['camera'])['rgb'];row['restoration_max_error']=float((restored-v['target']).abs().max())
            if row['restoration_max_error']!=0:raise ValueError('Changed native target')
            report['views'].append(row);print(json.dumps(row),flush=True)
    (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
