"""Reuse admitted rigid geometry over supported real six-camera capture groups.

Produces hash-bound candidate plans, never new assets or extrapolated trajectories.
Final-frame review is required independently of asset-library admission.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--publication',type=Path,help='Explicit versioned asset-publication receipt')
    p.add_argument('--captures-root',type=Path,help='Per-scene native.captures.pt root, including registered static-actor models')
    p.add_argument('--minimum-interval-seconds',type=float,default=0.,
                   help='0 retains every supported real capture; positive values are sparse diagnostic sampling')
    a=p.parse_args()
    if not 0<=a.minimum_interval_seconds<float('inf'):raise ValueError('Finite nonnegative capture spacing required')
    if a.output.exists():raise FileExistsError('Use a fresh versioned planning directory')
    import numpy as np
    import torch
    from nerfstudio.model_components.dynamic_actors import DynamicActors
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from image_geometry import require_camera_geometry
    torch.set_num_threads(4)
    b=a.batch.resolve();publication=json.loads((a.publication or b/'publication_ground_v2.json').read_text())
    library=Path('/mnt/ojc/workplace1/asset_library')
    central={x['uid']:x for x in json.loads((library/'manifests/asset_library_rigid.json').read_text())['assets']}
    raw=Path('/mnt/public_data/nuScenes/v1.0-trainval')
    timestamps={r['token']:r['timestamp'] for r in json.loads((raw/'sample.json').read_text())}
    intervals={}
    for r in json.loads((raw/'sample_annotation.json').read_text()):
        intervals.setdefault(r['instance_token'],[]).append(timestamps[r['sample_token']])
    scenes=[]
    for published in publication['assets']:
        if not published['published']:continue
        asset=central[published['global_uid']];binding=asset['provenance']['insertion_binding']
        plan_path=Path(binding['plan'])
        if sha(plan_path)!=binding['plan_sha256']:raise ValueError('Reviewed registration changed')
        if sha(library/asset['source_path'])!=asset['canonical']['sha256']:raise ValueError('Published payload changed')
        template=json.loads(plan_path.read_text());token=template['instance_token'];scene=binding['scene_id']
        captures=(a.captures_root or b/'ownership')/scene/'native.captures.pt';cache=torch.load(captures,map_location='cpu',weights_only=False)
        require_camera_geometry(cache['cameras']);meta=cache['result']
        if meta['scene']!=scene or Path(meta['checkpoint']).resolve()!=Path(binding['checkpoint']).resolve():
            raise ValueError('Capture cache must use the exact reviewed scene checkpoint and actor registry')
        actor=next(r for r in meta['actors'] if r['instance_token']==token)
        if actor['gaussians']<=0:
            raise ValueError('Reviewed instance has no native ownership in this model')
        saved=torch.load(meta['checkpoint'],map_location='cpu',weights_only=False)
        if saved['step']!=30000:raise ValueError('Only final reconstruction weights are supported')
        dynamic=DynamicActors.__new__(DynamicActors);torch.nn.Module.__init__(dynamic)
        for key,value in saved['pipeline'].items():
            if key.startswith('_model.dynamic_actors.'):
                dynamic.register_buffer(key.removeprefix('_model.dynamic_actors.'),value)
        dynamic.n_times,dynamic.n_actors=dynamic.actor_positions.shape[:2]
        dynamic.actor_editing=dict(lateral=0.,longitudinal=0.,rotation=0.,index=-1.,height=0.);dynamic.eval();del saved
        base=np.asarray(template['initial_box_from_asset'])
        box_from_asset=np.asarray(template['registration']['box_correction'])@base
        world_from_train=np.linalg.inv(meta['train_from_world'])
        motion=json.loads((plan_path.parent/'motion/manifest.json').read_text())
        if motion['plan_sha256']!=sha(plan_path):raise ValueError('Motion binding changed')
        static=motion['rows'][0]
        if sha(static['path'])!=static['sha256']:raise ValueError('Motion payload changed')
        index={Path(path).name:i for i,path in enumerate(cache['images'])}
        ordered=sorted(cache['capture_groups'],key=lambda k:cache['rows'][cache['capture_groups'][k]['CAM_FRONT']]['timestamp'])
        lo,hi=min(intervals[token]),max(intervals[token]);last=None;bundles=[];skipped=[]
        for key in ordered:
            group=cache['capture_groups'][key];time=cache['rows'][group['CAM_FRONT']]['timestamp']
            if last is not None and time-last<a.minimum_interval_seconds*1e6:continue
            times=[cache['rows'][exposure]['timestamp'] for exposure in group.values()]
            if min(times)<lo or max(times)>hi:continue
            rows=[]
            for name,exposure in group.items():
                record=cache['rows'][exposure];i=index[Path(record['filename']).name];camera=cache['cameras'][i:i+1]
                if not actor['timestamps'][0]<=float(camera.times.item())<=actor['timestamps'][-1]:break
                with torch.no_grad():poses,_,ids=dynamic.get_boxes2world(camera.times,flatten=True)
                poses=poses[ids==actor['actor_id']]
                if len(poses)!=1:break
                world_from_native=world_from_train@poses[0].numpy()@box_from_asset
                rows.append(dict(camera=name,sample_data_token=exposure,timestamp_us=record['timestamp'],source=str(cache['images'][i]),
                    width=int(camera.width.item()),height=int(camera.height.item()),K=camera.get_intrinsics_matrices().tolist(),
                    model_camera_to_world=camera.camera_to_worlds.tolist(),world_from_native=world_from_native.tolist(),asset_frame=0.))
            if len(rows)!=6:
                skipped.append(dict(group=key,reason='outside_supported_native_interval'));continue
            folder=a.output/scene/'plans'/key;plan=folder/'plan.json';out_motion=folder/'motion'
            result=dict(template,rows=rows,capture_group_key=key,asset_id=published['global_uid'],
                expansion=dict(reviewed_registration_sha256=binding['plan_sha256'],source_plan=str(plan_path),
                    interval_us=[lo,hi],extrapolation=False,quality_approved=False))
            write(plan,result);write(out_motion/'manifest.json',dict(plan_sha256=sha(plan),rows=[dict(static,
                camera=r['camera'],timestamp_us=r['timestamp_us'],asset_frame=0.) for r in rows]))
            bundles.append(dict(members=[dict(plan=str(plan.resolve()),motion=str(out_motion.resolve()),kind='rigid')]))
            last=time
        manifest=a.output/scene/'manifest.json'
        write(manifest,dict(captures=str(captures),raw='/mnt/public_data/nuScenes',bundles=bundles))
        scenes.append(dict(scene=scene,asset_id=published['global_uid'],instance_token=token,groups=len(bundles),
            manifest=str(manifest.resolve()),skipped=skipped,quality_approved=False))
        print(scene,len(bundles),'supported groups',flush=True)
    write(a.output/'summary.json',dict(scenes=scenes,groups=sum(r['groups'] for r in scenes),
        camera_observations=6*sum(r['groups'] for r in scenes),minimum_interval_seconds=a.minimum_interval_seconds,
        temporal_sampling='all_supported_real_capture_groups' if a.minimum_interval_seconds==0 else 'sparse_diagnostic_sampling',
        status='prepared_candidate_pairs_not_quality_approved',new_assets_generated=0))


if __name__=='__main__':main()
