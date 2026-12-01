"""Diagnostic ablations of static leakage; box cuts are NOT production ownership."""
import argparse
import json
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--captures',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--cameras',nargs='+',default=['CAM_BACK','CAM_BACK_RIGHT'])
    a=p.parse_args()
    import numpy as np
    from PIL import Image
    import torch,yaml
    from asset_cuda_runtime import initialize_asset_cuda
    initialize_asset_cuda()
    from gsplat.cuda._wrapper import rasterize_to_pixels
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from native import load_model
    torch.set_num_threads(4)
    plan=json.loads(a.plan.read_text())
    cache=torch.load(a.captures,map_location='cpu',weights_only=False);meta=cache['result']
    ckpt=Path(meta['checkpoint']);config=yaml.load((ckpt.parent.parent/'config.yml').read_text(),Loader=yaml.Loader)
    saved=torch.load(ckpt,map_location='cpu',weights_only=False)
    state={k.removeprefix('_model.'):v for k,v in saved['pipeline'].items() if k.startswith('_model.')}
    model=load_model(state,config.pipeline.model,saved['step'],'cuda:0')
    actor=next(x for x in meta['actors'] if x['instance_token']==plan['instance_token'])
    original=model.gauss_params
    ids=original['id'].reshape(-1)
    owned=ids==actor['actor_id'];static=ids>=model.dynamic_actors.n_actors
    size=model.dynamic_actors.actor_sizes[actor['actor_id']]
    lookup={str(path):i for i,path in enumerate(cache['images'])}
    a.output.mkdir(parents=True,exist_ok=True)
    reports=[]
    def save(name,image):
        Image.fromarray(np.uint8(np.clip(image.detach().cpu().numpy()*255+.5,0,255))).save(a.output/name)
    with torch.inference_mode():
        for row in plan['rows']:
            if row['camera'] not in a.cameras:continue
            name=row['camera'];camera=cache['cameras'][lookup[row['source']]:lookup[row['source']]+1].to('cuda:0')
            target=model.get_camera_outputs(camera)['rgb'];save(name+'_target.png',target)
            info=model.info
            poses,_,actor_ids=model.dynamic_actors.get_boxes2world(camera.times,flatten=True)
            pose=poses[actor_ids==actor['actor_id']][0]
            local=(original['means']-pose[:3,3])@pose[:3,:3]
            inside=(local.abs()<=size/2).all(-1)
            masks={'owned':owned,'owned_plus_static_box':owned|(static&inside),
                   'owned_plus_static_above_10cm':owned|(static&inside&(local[:,2]>-size[2]/2+.1))}
            selected=static&inside
            values=selected.float()[None,:,None]
            membership,_,_=rasterize_to_pixels(info['means2d'],info['conics'],values,info['opacities'],info['pix_vels'],
                info['width'],info['height'],info['tile_size'],info['isect_offsets'],info['flatten_ids'],packed=False)
            save(name+'_static_box_alpha.png',membership[0,...,0])
            record=dict(camera=name,owned_gaussians=int(owned.sum()),static_in_box=int(selected.sum()),
                static_alpha_mass=float(membership.sum()),variants={})
            for variant,remove in masks.items():
                try:
                    model.gauss_params=torch.nn.ParameterDict({k:torch.nn.Parameter(v[~remove],requires_grad=False) for k,v in original.items()})
                    output=model.get_camera_outputs(camera)['rgb'];save(name+'_'+variant+'.png',output)
                    record['variants'][variant]=dict(removed=int(remove.sum()),changed_pixels=int(((output-target).abs().amax(-1)>1/255).sum()))
                    if variant=='owned' and name=='CAM_BACK_RIGHT':
                        source=json.loads((Path(plan['asset']).parent/'source_camera.json').read_text())
                        evidence=next(v for v in source['real_images'] if v['frame_index']==source['source']['frame_index'] and v['camera_name']==source['source']['camera_name'])
                        alpha=np.array(Image.open(Path(plan['asset']).parent/evidence['rgba_path']).convert('RGBA'))[...,3]/255.
                        roi=np.zeros((int(camera.height.item()),int(camera.width.item())),np.float32)
                        x0,y0,x1,y1=evidence['crop_box'];roi[y0:y1,x0:x1]=alpha
                        roi=torch.as_tensor(roi,device='cuda:0')
                        current_ids=model.gauss_params['id'].reshape(-1)
                        inf=model.info
                        masses={}
                        for label,selected_ids in [('static',current_ids>=model.dynamic_actors.n_actors),('other_actors',current_ids<model.dynamic_actors.n_actors)]:
                            feature=selected_ids.float()[None,:,None]
                            pixels,_,_=rasterize_to_pixels(inf['means2d'],inf['conics'],feature,inf['opacities'],inf['pix_vels'],
                                inf['width'],inf['height'],inf['tile_size'],inf['isect_offsets'],inf['flatten_ids'],packed=False)
                            save(name+'_residual_'+label+'_alpha.png',pixels[0,...,0])
                            masses[label]=float((pixels[0,...,0]*roi).sum())
                        xy=inf['means2d'][0].long();h,w=roi.shape
                        valid=(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)&(inf['radii'][0]>0).all(-1)
                        valid_ids=valid.nonzero().flatten();support=roi[xy[valid_ids,1],xy[valid_ids,0]]>.5
                        valid_ids=valid_ids[support]
                        histogram=torch.bincount(current_ids[valid_ids].long(),minlength=model.dynamic_actors.n_actors+1)
                        rank=torch.argsort(histogram,descending=True)[:10]
                        record['residual_source_mask_alpha_mass']=masses
                        record['residual_projected_center_owner_counts']={str(int(i)):int(histogram[i]) for i in rank if histogram[i]>0}
                finally:model.gauss_params=original
            restored=model.get_camera_outputs(camera)['rgb']
            record['restoration_max_error']=float((target-restored).abs().max())
            if record['restoration_max_error']!=0:raise ValueError('Diagnostic mutated target')
            reports.append(record);print(record,flush=True)
    (a.output/'audit.json').write_text(json.dumps(dict(status='diagnostic_only_no_box_cut_approved',
        checkpoint=str(ckpt),actor=actor['actor_id'],views=reports),indent=2)+'\n')


if __name__=='__main__':main()
