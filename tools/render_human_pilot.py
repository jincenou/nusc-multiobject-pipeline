"""Compare native-projection opacity and expected-depth insertion baselines."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,required=True)
    p.add_argument('--captures',type=Path,required=True)
    p.add_argument('--motion',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--hasim',type=Path,required=True)
    p.add_argument('--candidate',action='store_true',help='Write real GT and a hash inventory; still requires quality review')
    p.add_argument('--local-edit-envelope',action='store_true',help='Experimental physical-box envelope; preserve native target outside the edit region')
    p.add_argument('--diagnostic-static-box-clearance',type=float,help='Diagnostic only: also remove static centres inside the native box, above this bottom clearance (metres)')
    p.add_argument('--diagnostic-occlusion-groups',action='store_true',help='Diagnostic only: omit native opacity groups one at a time, preserving the CNN background')
    a=p.parse_args()
    import numpy as np
    from PIL import Image
    from scipy.spatial.transform import Rotation
    import torch
    import yaml
    # This gsplat backend unconditionally removes its own JIT lock. Isolate
    # asset rendering from reconstruction training and serialize eager loading.
    from asset_cuda_runtime import initialize_asset_cuda
    initialize_asset_cuda()
    from gsplat.rendering import rasterization
    from gsplat.cuda._wrapper import spherical_harmonics,rasterize_to_pixels
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from native import load_model,remove_actors
    from probe_native import hasim_modules
    hasim_modules(a.hasim)
    from hasim.reconstruction.splatad.projected import capture_projection,rasterize_projected_assets
    torch.set_num_threads(4)
    plan=json.loads(a.plan.read_text())
    motion=json.loads((a.motion/'manifest.json').read_text())
    if motion['plan_sha256']!=hashlib.sha256(a.plan.read_bytes()).hexdigest():
        raise ValueError('Motion was exported for a different plan')
    cache=torch.load(a.captures,map_location='cpu',weights_only=False)
    meta=cache['result']; ckpt=Path(meta['checkpoint'])
    config=yaml.load((ckpt.parent.parent/'config.yml').read_text(),Loader=yaml.Loader)
    saved=torch.load(ckpt,map_location='cpu',weights_only=False)
    state={k.removeprefix('_model.'):v for k,v in saved['pipeline'].items() if k.startswith('_model.')}
    model=load_model(state,config.pipeline.model,saved['step'],'cuda:0')
    actor=next(x for x in meta['actors'] if x['instance_token']==plan['instance_token'])
    by_name={str(path):i for i,path in enumerate(cache['images'])}
    tensor=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda:0').contiguous()
    a.output.mkdir(parents=True,exist_ok=True)
    audits=[]
    expected={'CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT'}
    if len(plan['rows'])!=6 or {r['camera'] for r in plan['rows']}!=expected:
        raise ValueError('Require exactly the six distinct physical cameras')
    groups=set()
    for row in plan['rows']:
        official=cache['rows'][row['sample_data_token']]
        if official['channel']!=row['camera'] or official['timestamp']!=row['timestamp_us']:
            raise ValueError('Physical capture identity mismatch')
        if Path(official['filename']).name!=Path(row['source']).name:
            raise ValueError('GT source does not match capture token')
        groups.add(official['sample_token'])
        entry=next(x for x in motion['rows'] if x['camera']==row['camera'])
        if entry['timestamp_us']!=row['timestamp_us'] or abs(entry['asset_frame']-row['asset_frame'])>1e-7:
            raise ValueError('Motion evaluated at wrong physical exposure')
    if plan.get('capture_group_key'):
        bundle=cache['capture_groups'][plan['capture_group_key']]
        if any(bundle[row['camera']]!=row['sample_data_token'] for row in plan['rows']):
            raise ValueError('Capture bundle mismatch')
    elif len(groups)!=1:raise ValueError('Mixed nuScenes six-camera sample group')
    with torch.inference_mode():
        for row in plan['rows']:
            started=time.monotonic()
            name=row['camera']; index=by_name[row['source']]
            camera=cache['cameras'][index:index+1].to('cuda:0')
            if not actor['timestamps'][0]<=float(camera.times.item())<=actor['timestamps'][-1]:
                raise ValueError('Capture outside original actor interval')
            _,_,present_ids=model.dynamic_actors.get_boxes2world(camera.times,flatten=True)
            if int((present_ids==actor['actor_id']).sum())!=1:
                raise ValueError('Original actor absent at exposure')
            np.testing.assert_allclose(camera.get_intrinsics_matrices().cpu().numpy(),row['K'],atol=1e-4)
            np.testing.assert_allclose(camera.camera_to_worlds.cpu().numpy(),row['model_camera_to_world'],atol=1e-5)
            if camera.metadata['rolling_shutter_time'].abs().max()>0:
                raise ValueError('This baseline requires zero rolling-shutter interval for inserted assets')
            target=model.get_camera_outputs(camera)['rgb'].cpu().numpy()
            envelope=None
            if a.local_edit_envelope:
                from editing_envelope import box_envelope
                poses,_,actor_ids=model.dynamic_actors.get_boxes2world(camera.times,flatten=True)
                box_pose=poses[actor_ids==actor['actor_id']][0]
                camera_cv=torch.eye(4,device='cuda:0');camera_cv[:3]=camera.camera_to_worlds[0];camera_cv[:3,1:3]*=-1
                envelope=box_envelope(camera.get_intrinsics_matrices()[0],camera_cv,box_pose,
                    model.dynamic_actors.actor_sizes[actor['actor_id']],int(camera.width.item()),int(camera.height.item()))
            info=model.info
            membership=(model.gauss_params['id'].reshape(-1)==actor['actor_id']).float()[None,:,None]
            native_mask,_,_=rasterize_to_pixels(info['means2d'],info['conics'],membership,info['opacities'],
                info['pix_vels'],info['width'],info['height'],info['tile_size'],info['isect_offsets'],info['flatten_ids'],packed=False)
            native_mask=native_mask[0,...,0]
            diagnostic_mask=None
            if a.diagnostic_static_box_clearance is not None:
                if not 0<=a.diagnostic_static_box_clearance<=.3:raise ValueError('Invalid diagnostic clearance')
                poses,_,actor_ids=model.dynamic_actors.get_boxes2world(camera.times,flatten=True)
                pose=poses[actor_ids==actor['actor_id']][0]
                local=(model.gauss_params['means']-pose[:3,3])@pose[:3,:3]
                size=model.dynamic_actors.actor_sizes[actor['actor_id']]
                diagnostic_mask=((model.gauss_params['id'].reshape(-1)>=model.dynamic_actors.n_actors)
                    &(local.abs()<=size/2).all(-1)&(local[:,2]>-size[2]/2+a.diagnostic_static_box_clearance))
            with remove_actors(model,[actor['actor_id']],diagnostic_static_mask=diagnostic_mask):
                background=model.get_camera_outputs(camera)
                projection=capture_projection(model.info,scene_scale=1.)
                projection_selection=projection['selection']
                del projection['selection']
                image=background['rgb']; scene_depth=background['depth'][...,0]
                full_removed_sha=None
                if envelope is not None:
                    full_removed=a.output/f'{name}_full_removed.png'
                    Image.fromarray(np.uint8(np.clip(image.cpu().numpy()*255+.5,0,255))).save(full_removed)
                    full_removed_sha=hashlib.sha256(full_removed.read_bytes()).hexdigest()
                    image=image*envelope[...,None]+tensor(target)*(1-envelope[...,None])
                    Image.fromarray(np.uint8(np.clip(envelope.cpu().numpy()*255+.5,0,255))).save(a.output/f'{name}_edit_envelope.png')
                entry=next(x for x in motion['rows'] if x['camera']==name)
                file=Path(entry['path'])
                if hashlib.sha256(file.read_bytes()).hexdigest()!=entry['sha256']:
                    raise ValueError('Changed motion file')
                with np.load(file) as data:
                    transform=np.array(meta['train_from_world'])@np.array(row['world_from_native'])
                    scale=np.cbrt(np.linalg.det(transform[:3,:3])); rotation=transform[:3,:3]/scale
                    means=tensor(data['means']@transform[:3,:3].T+transform[:3,3])
                    quats=tensor((Rotation.from_matrix(rotation)*Rotation.from_quat(data['quats'][:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]])
                    scales=tensor(data['scales']*scale);opacity=tensor(data['opacities'].reshape(-1))
                    directions=(means-camera.camera_to_worlds[0,:3,3])@tensor(rotation)
                    directions=torch.nn.functional.normalize(directions,dim=-1)
                    colors=(spherical_harmonics(entry['sh_degree'],directions,tensor(data['sh']))+.5).clamp_min(0)
                cv=torch.eye(4,device='cuda:0');cv[:3]=camera.camera_to_worlds[0];cv[:3,1:3]*=-1
                asset,asset_alpha,info=rasterization(means=means,quats=quats,scales=scales,opacities=opacity,
                    colors=colors,velocities=torch.zeros_like(means),viewmats=torch.linalg.inv(cv)[None],
                    Ks=camera.get_intrinsics_matrices(),width=int(camera.width.item()),height=int(camera.height.item()),
                    packed=False,sh_degree=None,near_plane=.5,render_mode='RGB+ED',tile_size=projection['tile_size'],
                    rasterize_mode='classic')
                combined,alpha=rasterize_projected_assets(projection,info,colors)
                alpha=alpha[0,...,0]
                inserted=combined[0,...,:3]+image*(1-alpha[...,None])
                occlusion_groups=None
                if a.diagnostic_occlusion_groups and int((asset_alpha>.5).sum())>100:
                    from hasim.reconstruction.splatad.projected import _FIELDS
                    poses,_,actor_ids=model.dynamic_actors.get_boxes2world(camera.times,flatten=True)
                    pose=poses[actor_ids==actor['actor_id']][0]
                    local=(model.gauss_params['means']-pose[:3,3])@pose[:3,:3]
                    size=model.dynamic_actors.actor_sizes[actor['actor_id']]
                    static=model.gauss_params['id'].reshape(-1)>=model.dynamic_actors.n_actors
                    low=local[:,2]<=-size[2]/2+.1
                    categories={'static_low':static&low,'static_high':static&~low,'other_actors':~static}
                    occlusion_groups={}
                    for label,mask in categories.items():
                        selected=mask[projection_selection]
                        ablated=dict(projection)
                        for field in _FIELDS:
                            ablated[field]=projection[field][:,~selected].contiguous()
                        pixels,vis=rasterize_projected_assets(ablated,info,colors)
                        vis=vis[0,...,0]
                        composed=pixels[0,...,:3]+image*(1-vis[...,None])
                        for suffix,value in [('alpha',vis),('input',composed)]:
                            Image.fromarray(np.uint8(np.clip(value.cpu().numpy()*255+.5,0,255))).save(a.output/f'{name}_without_{label}_{suffix}.png')
                        occlusion_groups[label]=dict(omitted_projected_gaussians=int(selected.sum()),
                            recovered_alpha_mass=float((vis-alpha).sum()),
                            alpha_mass=float(vis.sum()),
                            limitation='Opacity-only ablation, unchanged CNN background; not a valid production render or semantic road classification')
                depth_visible=asset[0,...,3] <= scene_depth+.05
                depth_alpha=asset_alpha[0,...,0]*depth_visible
                depth_inserted=asset[0,...,:3]*depth_visible[...,None]+image*(1-depth_alpha[...,None])
                for suffix,value in [('input_projected',inserted),('input_depth',depth_inserted),('removed',image)]:
                    if a.candidate and suffix=='input_depth':continue
                    Image.fromarray(np.uint8(np.clip(value.cpu().numpy()*255+.5,0,255))).save(a.output/f'{name}_{suffix}.png')
                if name=='CAM_FRONT_LEFT' and not a.candidate:
                    np.savez(a.output/'standalone_asset.npz',rgb=asset[0,...,:3].cpu().numpy(),alpha=asset_alpha[0,...,0].cpu().numpy())
                Image.fromarray(np.uint8(np.clip(alpha.cpu().numpy()*255+.5,0,255))).save(a.output/f'{name}_alpha.png')
                Image.fromarray(np.uint8(np.clip(asset_alpha[0,...,0].cpu().numpy()*255+.5,0,255))).save(a.output/f'{name}_unoccluded_asset_alpha.png')
                Image.fromarray(np.uint8(np.clip(native_mask.cpu().numpy()*255+.5,0,255))).save(a.output/f'{name}_native_actor_alpha.png')
                Image.fromarray(np.uint8(np.clip(target*255+.5,0,255))).save(a.output/f'{name}_target.png')
                union=torch.maximum(alpha,native_mask).sum()
                silhouette_iou=float(torch.minimum(alpha,native_mask).sum()/union) if union>1 else None
                audits.append(dict(camera=name,timestamp_us=row['timestamp_us'],sample_data_token=row['sample_data_token'],
                    asset_frame=row['asset_frame'],world_from_native=row['world_from_native'],
                    projected_visible_pixels=int((alpha>.01).sum()),depth_visible_pixels=int((depth_alpha>.01).sum()),
                    alpha_mass_projected=float(alpha.sum()),alpha_mass_depth=float(depth_alpha.sum()),
                    native_actor_alpha_mass=float(native_mask.sum()),native_vs_asset_soft_iou=silhouette_iou,
                    seconds=time.monotonic()-started))
                unoccluded_pixels=int((asset_alpha[0,...,0]>.01).sum())
                visible_pixels=int((alpha>.01).sum())
                audits[-1]['inserted_visibility']=dict(alpha_threshold=.01,visible_pixels=visible_pixels,
                    unoccluded_in_frame_pixels=unoccluded_pixels,
                    visible_fraction=visible_pixels/unoccluded_pixels if unoccluded_pixels else None,
                    denominator='same asset and camera rendered without scene occluders; clipped to image',
                    original_object_mask_is_native_proxy=True)
                if diagnostic_mask is not None:
                    audits[-1]['diagnostic_static_removed']=int(diagnostic_mask.sum())
                if occlusion_groups is not None:
                    audits[-1]['diagnostic_occlusion_groups']=occlusion_groups
                if envelope is not None:
                    audits[-1]['removal_envelope']=dict(method='Require unpadded native actor box to intersect actual camera rays; then 0.25 m padding, 8 px halo, 4 px feather',
                        envelope_sha256=hashlib.sha256((a.output/f'{name}_edit_envelope.png').read_bytes()).hexdigest(),
                        affected_pixels=int((envelope>0).sum()),effective_native_alpha_mass=float((native_mask*envelope).sum()),
                        full_removed_sha256=full_removed_sha,
                        limitation='Image-space background protection; native ownership/leakage inside the envelope still requires review')
                print(name,audits[-1],flush=True)
            if a.candidate:
                restored=model.get_camera_outputs(camera)['rgb'].cpu().numpy()
                error=float(np.max(np.abs(target-restored)))
                if error!=0:raise ValueError('Actor edit altered the unedited target')
                audits[-1]['restoration_max_error']=error
                h,w=target.shape[:2]
                Image.open(row['source']).convert('RGB').crop((0,0,w,h)).save(a.output/f'{name}_gt.png')
                (a.output/f'{name}_input_projected.png').rename(a.output/f'{name}_input.png')
                audits[-1]['files']={suffix:dict(path=f'{name}_{suffix}.png',sha256=hashlib.sha256((a.output/f'{name}_{suffix}.png').read_bytes()).hexdigest()) for suffix in ['input','target','gt','alpha','removed','native_actor_alpha','unoccluded_asset_alpha']}
                audits[-1]['insertion_visibility']='visible' if audits[-1]['projected_visible_pixels'] else 'no_asset_contribution_after_frustum_and_native_opacity'
    if a.candidate and not any(v['projected_visible_pixels']>0 for v in audits):
        raise ValueError('No inserted instance is visible in any of the six physical cameras')
    (a.output/'audit.json').write_text(json.dumps(dict(plan=str(a.plan),checkpoint=str(ckpt),actor=actor,
        composition='Projected native/external opacity sorting; RGB-over-native-CNN remains a layer approximation',
        scene=meta['scene'],instance_token=plan['instance_token'],sample_token=next(iter(groups)) if len(groups)==1 else None,
        capture_group_key=plan.get('capture_group_key'), official_parent_sample_tokens=sorted(groups),
        plan_sha256=hashlib.sha256(a.plan.read_bytes()).hexdigest(),
        motion_manifest_sha256=hashlib.sha256((a.motion/'manifest.json').read_bytes()).hexdigest(),
        point_selection=motion.get('point_selection'),
        local_edit_envelope=a.local_edit_envelope,
        diagnostic_static_box_clearance=a.diagnostic_static_box_clearance,
        diagnostic_occlusion_groups=a.diagnostic_occlusion_groups,
        status=('diagnostic_occlusion_not_production_approved' if a.diagnostic_occlusion_groups else
                'diagnostic_static_cut_not_production_approved' if a.diagnostic_static_box_clearance is not None else
                'candidate_pending_visual_quality' if a.candidate else 'comparison_pilot_not_quality_approved'),
        training_quality_certified=False,views=audits),indent=2)+'\n')


if __name__=='__main__':
    main()
