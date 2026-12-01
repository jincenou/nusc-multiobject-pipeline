"""Bind a canonical rigid asset to a verified native SplatAD actor trajectory."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.vehicle_source_scale_policy import vehicle_scale_block


def parser():
    p=argparse.ArgumentParser()
    p.add_argument('--asset',type=Path,required=True)
    p.add_argument('--captures',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--sample-data-token',help='Explicit real exposure selecting the six-camera sample group')
    p.add_argument('--group-key',help='Explicit real exposure bundle, including non-keyframes')
    p.add_argument('--registration',type=Path,help='Fitted plan with one shared box correction')
    p.add_argument('--reuse-motion',type=Path,help='Reuse one verified static payload for all groups')
    p.add_argument('--plyfile-module',type=Path,help='Optional pure-Python plyfile.py from an existing installation')
    return p


def prepare_one(a, shared=None):
    shared = {} if shared is None else shared
    import numpy as np
    import torch
    # Reuse the installed pure-Python reader without importing another env's
    # NumPy/Torch or modifying the shared SplatAD environment.
    import importlib.util
    if a.plyfile_module:
        spec=importlib.util.spec_from_file_location('pair_plyfile',a.plyfile_module)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        PlyData=module.PlyData
    else:
        from plyfile import PlyData
    from scipy.special import expit
    from nerfstudio.model_components.dynamic_actors import DynamicActors
    torch.set_num_threads(4)
    asset=json.loads((a.asset.parent/'asset.json').read_text())
    canonical=asset['canonical']; source=asset['provenance']['source']
    identity=source['production_identity']['native_id'].split(':')
    if len(identity)!=3 or identity[0]!='nuscenes' or source['production_identity']['status']!='matched':
        raise ValueError('Require recorded nuScenes identity')
    if source.get('instance_token',identity[2])!=identity[2]:
        raise ValueError('Source instance differs from recorded native identity')
    scale_block=vehicle_scale_block(a.output,identity[2])
    if scale_block:raise ValueError('Source excluded before insertion: '+scale_block['reason'])
    orientation=canonical.get('orientation_review',{})
    obstacle_mode={'barrier':'long_axis_to_box_long_axis','cone':'upright_cone','trash_can':'long_axis_to_box_long_axis'}.get(asset['category'])
    reviewed_obstacle=(obstacle_mode is not None and orientation.get('mode')==obstacle_mode
        and orientation.get('status')=='reviewed_for_pilot' and bool(orientation.get('evidence_sha256')))
    if reviewed_obstacle and hashlib.sha256(Path(orientation['evidence']).read_bytes()).hexdigest()!=orientation['evidence_sha256']:
        raise ValueError('Obstacle orientation evidence changed')
    if (not canonical.get('heading_verified') and not reviewed_obstacle) or canonical['up']!='+Z' or canonical.get('metric_scale_baked'):
        raise ValueError('Require verified vehicle heading or explicit obstacle axis review, with canonical Z-up normalized PLY')
    if hashlib.sha256(a.asset.read_bytes()).hexdigest()!=canonical['sha256']:
        raise ValueError('Asset payload changed')
    def file_key(path):
        path=Path(path).resolve();stat=path.stat()
        return (str(path),stat.st_ino,stat.st_size,stat.st_mtime_ns)
    capture_key=('captures',file_key(a.captures))
    if capture_key not in shared:
        shared[capture_key]=torch.load(a.captures,map_location='cpu',weights_only=False)
    cache=shared[capture_key];meta=cache['result']
    if identity[1]!=meta['scene']:
        raise ValueError('Wrong reconstructed scene')
    actor=next(x for x in meta['actors'] if x['instance_token']==identity[2])
    dynamic_key=('dynamic_actors',file_key(meta['checkpoint']))
    if dynamic_key not in shared:
        ckpt=torch.load(meta['checkpoint'],map_location='cpu',weights_only=False)
        state={k.removeprefix('_model.dynamic_actors.'):v for k,v in ckpt['pipeline'].items() if k.startswith('_model.dynamic_actors.')}
        dynamic=DynamicActors.__new__(DynamicActors);torch.nn.Module.__init__(dynamic)
        for k,v in state.items():dynamic.register_buffer(k,v)
        dynamic.n_times,dynamic.n_actors=dynamic.actor_positions.shape[:2]
        dynamic.actor_editing=dict(lateral=0.,longitudinal=0.,rotation=0.,index=-1.,height=0.)
        dynamic.eval();shared[dynamic_key]=dynamic
        del ckpt
    dynamic=shared[dynamic_key]
    rows=cache['rows'];name='CAM_'+source['camera_name'].upper()
    source_row=rows[a.sample_data_token] if a.sample_data_token else next(r for r in rows.values() if r['timestamp']==source['timestamp_us'] and r['channel']==name)
    group=cache['capture_groups'][a.group_key] if a.group_key else cache['groups'][source_row['sample_token']]
    image_lookup={Path(path).name:i for i,path in enumerate(cache['images'])}
    sizes=dynamic.actor_sizes[actor['actor_id']].numpy()
    scale_category={'truck':'vehicle.truck','trailer':'vehicle.trailer'}.get(asset['category'],asset['category'])
    scale_block=vehicle_scale_block(a.output,identity[2],scale_category,sizes.tolist())
    if scale_block:raise ValueError('Source vehicle requires scale review before insertion: '+scale_block['reason'])
    size_xyz=np.array(canonical['size_xyz'])
    # Native X is box width, Y is box length. Barriers may be wider than
    # they are long in nuScenes; their PCA long axis is not a vehicle front.
    axis_rotation=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    axis_basis='canonical +X vehicle front -> native +Y front'
    if reviewed_obstacle:
        if obstacle_mode=='long_axis_to_box_long_axis':
            axis_rotation=np.eye(3) if sizes[0]>=sizes[1] else axis_rotation
            axis_basis='canonical object long axis -> longest native horizontal box axis; end sign remains pilot-reviewable'
        else:
            axis_rotation=np.eye(3)
            axis_basis='upright cone, initial zero box yaw; base alignment requires insertion review'
    native_size_in_asset=np.abs(axis_rotation.T)@sizes
    ratios=native_size_in_asset/size_xyz
    scale=float(np.exp(np.mean(np.log(ratios))))
    if np.max(np.abs(size_xyz*scale/native_size_in_asset-1))>.25:
        rejection=dict(state='rejected',reason='Asset proportions disagree with native object dimensions by over 25%; requires review',
            canonical_size_xyz=size_xyz.tolist(),native_dimensions_in_asset_axes=native_size_in_asset.tolist(),
            uniform_scale=scale,relative_dimension_errors=(size_xyz*scale/native_size_in_asset-1).tolist())
        a.output.mkdir(parents=True,exist_ok=True)
        (a.output/'rejection.json').write_text(json.dumps(rejection,indent=2)+'\n')
        print(json.dumps(rejection),flush=True)
        raise SystemExit(3)
    # PLY is already canonical +X-front, including its reviewed A/B correction.
    # Native boxes use +Y-front. Never apply canonical.rotation a second time.
    box_from_asset=np.eye(4)
    box_from_asset[:3,:3]=axis_rotation*scale
    box_from_asset[2,3]=-float(sizes[2])/2
    initial_box_from_asset=box_from_asset.copy()
    registration=None
    if a.registration:
        fitted=json.loads(a.registration.read_text())
        if fitted['instance_token']!=identity[2] or Path(fitted['asset']).resolve()!=a.asset.resolve() or abs(fitted['uniform_scale']-scale)>1e-6:
            raise ValueError('Registration identity or initial scale mismatch')
        registration=fitted['registration']
        box_from_asset=np.asarray(registration['box_correction'])@box_from_asset
    world_from_train=np.linalg.inv(np.array(meta['train_from_world']))
    planned=[]
    for name in ['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT']:
        row=rows[group[name]];index=image_lookup[Path(row['filename']).name];camera=cache['cameras'][index:index+1]
        t=camera.times
        if float(t)<actor['timestamps'][0] or float(t)>actor['timestamps'][-1]:
            raise ValueError('Exposure outside recorded actor interval')
        with torch.no_grad():
            poses,query_ids,actor_ids=dynamic.get_boxes2world(t,flatten=True)
            available=(actor_ids==actor['actor_id'])
            if int(available.sum())!=1:raise ValueError('Actor absent at this exposure')
            pose=poses[available][0].numpy()
        world=world_from_train@pose@box_from_asset
        planned.append(dict(camera=name,timestamp_us=row['timestamp'],sample_data_token=row['token'],asset_frame=0.,
            world_from_native=world.tolist(),source=str(cache['images'][index]),width=int(camera.width.item()),height=int(camera.height.item()),
            K=camera.get_intrinsics_matrices().tolist(),model_camera_to_world=camera.camera_to_worlds.tolist()))
    a.output.mkdir(parents=True,exist_ok=True)
    plan=dict(asset=str(a.asset),instance_token=identity[2],asset_id=asset['uid'],rows=planned,
        geometry_basis='Native actor trajectory; '+axis_basis+'; uniform fit to recorded box dimensions; no jitter',
        initial_box_from_asset=initial_box_from_asset.tolist(),
        uniform_scale=scale,dimension_ratios=ratios.tolist(),native_dimensions_wlh=sizes.tolist(),
        source_observation=source,anchor_sample_data_token=source_row['token'],quality_approved=False)
    if registration:plan['registration']=registration
    if a.group_key:plan['capture_group_key']=a.group_key
    plan_path=a.output/'plan.json';plan_path.write_text(json.dumps(plan,indent=2)+'\n')
    if a.reuse_motion:
        prior=json.loads((a.reuse_motion/'manifest.json').read_text())
        first=prior['rows'][0]
        if len({r['sha256'] for r in prior['rows']})!=1:
            raise ValueError('Only a static rigid payload can be shared across times')
        if hashlib.sha256(Path(first['path']).read_bytes()).hexdigest()!=first['sha256']:
            raise ValueError('Shared rigid payload changed')
        output=a.output/'motion';output.mkdir(exist_ok=True)
        records=[dict(first,camera=r['camera'],timestamp_us=r['timestamp_us']) for r in planned]
        (output/'manifest.json').write_text(json.dumps(dict(plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),rows=records),indent=2)+'\n')
        print(json.dumps(dict(reused_payload=first['path'],views=len(records))))
        return
    vertex=PlyData.read(a.asset)['vertex']
    stack=lambda keys:np.stack([vertex[k] for k in keys],axis=-1).astype(np.float32)
    means=stack(['x','y','z']);quats=stack(['rot_0','rot_1','rot_2','rot_3']);quats/=np.linalg.norm(quats,axis=-1,keepdims=True)
    scales=np.exp(stack(['scale_0','scale_1','scale_2']));opacity=expit(np.array(vertex['opacity'],dtype=np.float32))
    dc=stack(['f_dc_0','f_dc_1','f_dc_2'])[:,None,:]
    names=sorted([k for k in vertex.data.dtype.names if k.startswith('f_rest_')],key=lambda k:int(k.split('_')[-1]))
    sh=np.concatenate([dc,stack(names).reshape(len(means),3,-1).transpose(0,2,1)],axis=1) if names else dc
    degree=int(np.sqrt(sh.shape[1])-1)
    if (degree+1)**2!=sh.shape[1]:raise ValueError('Incomplete SH degree')
    if not all(np.isfinite(x).all() for x in [means,quats,scales,opacity,sh]) or not (scales>0).all():raise ValueError('Invalid Gaussian payload')
    output=a.output/'motion';output.mkdir(exist_ok=True);payload=output/'static_asset.npz'
    np.savez(payload,means=means,quats=quats,scales=scales,opacities=opacity,sh=sh)
    digest=hashlib.sha256(payload.read_bytes()).hexdigest()
    records=[dict(camera=r['camera'],timestamp_us=r['timestamp_us'],asset_frame=0.,path=str(payload),sha256=digest,gaussians=len(means),sh_degree=degree) for r in planned]
    (output/'manifest.json').write_text(json.dumps(dict(plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),rows=records),indent=2)+'\n')
    print(json.dumps(dict(actor=actor['actor_id'],asset=asset['uid'],scale=scale,dimension_ratios=ratios.tolist(),gaussians=len(means))))


def main():
    if len(sys.argv)>1 and sys.argv[1]=='--batch-requests':
        requests=json.loads(Path(sys.argv[2]).read_text());shared={}
        for index,request in enumerate(requests):
            prepare_one(parser().parse_args(request),shared)
            print('prepared_request',index+1,'of',len(requests),flush=True)
        return
    prepare_one(parser().parse_args())


if __name__=='__main__':main()
