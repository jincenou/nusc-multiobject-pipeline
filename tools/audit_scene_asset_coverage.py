"""Read-only object coverage and source-view triage for the active scene queue.

Candidates are not certified assets. Projection uses keyframe boxes only for
source-image screening, never for final placement at asynchronous exposures.
"""
import argparse
from collections import Counter, defaultdict
import csv
import itertools
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--manifests',nargs='+',default=['queue_manifest.json'],
                   help='Queue manifests relative to --run; each scene must occur once')
    p.add_argument('--categories',nargs='+',help='Explicit category experiment; include these official categories only')
    a=p.parse_args()
    import numpy as np
    from scipy.spatial.transform import Rotation
    read=lambda path:json.loads(path.read_text())
    inventory=read(a.run/'inventory/inventory.json')
    jobs=[job for name in a.manifests for job in read(a.run/name)['jobs']]
    if len({j['scene'] for j in jobs}) != len(jobs):
        raise ValueError('Overlapping scene manifests')
    assets=inventory['assets'];records=[];scene_rows=[]
    def rotation(q):return Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()
    vehicle={'vehicle.car','vehicle.truck','vehicle.bus.rigid','vehicle.bus.bendy','vehicle.trailer',
             'vehicle.construction','vehicle.emergency.ambulance','vehicle.emergency.police'}
    obstacle={'movable_object.barrier','movable_object.trafficcone'}
    human={'human.pedestrian.adult','human.pedestrian.child','human.pedestrian.police_officer','human.pedestrian.construction_worker'}
    native_prefixes=('vehicle.car','vehicle.bicycle','vehicle.motorcycle','vehicle.bus','vehicle.truck',
                     'vehicle.trailer','movable_object.pushable_pullable','human.pedestrian')
    for job in jobs:
        prepared=read(Path(job['prepared']));scene=job['scene'];data=Path(prepared['data']);meta=data/'v1.0-trainval'
        categories={x['token']:x['name'] for x in read(meta/'category.json')}
        instances={x['token']:categories[x['category_token']] for x in read(meta/'instance.json')}
        tracks=defaultdict(list)
        for x in read(meta/'sample_annotation.json'):tracks[x['instance_token']].append(x)
        samples={x['token']:x for x in read(meta/'sample.json')}
        sensors={x['token']:x['channel'] for x in read(meta/'sensor.json')}
        calib={x['token']:x for x in read(meta/'calibrated_sensor.json')}
        poses={x['token']:x for x in read(meta/'ego_pose.json')}
        cameras=defaultdict(list)
        for row in read(meta/'sample_data.json'):
            if row['is_key_frame'] and sensors[calib[row['calibrated_sensor_token']]['sensor_token']].startswith('CAM_'):
                c=calib[row['calibrated_sensor_token']];e=poses[row['ego_pose_token']]
                wc=rotation(e['rotation'])@rotation(c['rotation'])
                tc=rotation(e['rotation'])@np.asarray(c['translation'])+np.asarray(e['translation'])
                cameras[row['sample_token']].append((row,np.asarray(c['camera_intrinsic']),wc,tc,sensors[c['sensor_token']]))
        present={x['instance_token'] for x in assets if x['scene']==scene and x['planning_eligible']}
        declared={x['instance_token'] for x in assets if x['scene']==scene and x['instance_token']}
        unresolved=sum(x['scene']==scene and 'official_identity_unresolved' in x['errors'] for x in assets)
        start=len(records)
        for token,track in tracks.items():
            cat=instances[token]
            kind='vehicle' if cat in vehicle else 'road_obstacle' if cat in obstacle else 'human' if cat in human else 'other'
            if a.categories:
                if cat not in a.categories:continue
            elif kind=='other':continue
            position=np.asarray([x['translation'][:2] for x in track],dtype=np.float32)
            dynamic=len(track)>1 and bool((position.std(axis=0,ddof=1)>.5).any())
            explicit=token in prepared['editable_instance_tokens']
            expected= len(track)>1 and (explicit or (dynamic and any(cat==k or cat.startswith(k+'.') for k in native_prefixes)))
            best=[]
            # Look across the supported interval, preferring visibility evidence.
            ranked=sorted(track,key=lambda x:(int(x['visibility_token']),x['num_lidar_pts']),reverse=True)[:8]
            for ann in ranked:
                w,l,h=ann['size']
                corners=np.asarray(list(itertools.product([-l/2,l/2],[-w/2,w/2],[-h/2,h/2])))
                world=corners@rotation(ann['rotation']).T+np.asarray(ann['translation'])
                for sd,K,R,t,channel in cameras[ann['sample_token']]:
                    local=(world-t)@R
                    if (local[:,2]<=.2).any():continue
                    projected=local@K.T;uv=projected[:,:2]/projected[:,2:3]
                    lo=uv.min(0);hi=uv.max(0);width,height=hi-lo
                    clipped_lo=np.maximum(lo,[0,0]);clipped_hi=np.minimum(hi,[1600,900]);wh=clipped_hi-clipped_lo
                    if (wh<=0).any():continue
                    ratio=float(wh.prod()/max(float(width*height),1e-8))
                    source=data/sd['filename']
                    if not source.is_file():continue
                    score=float(wh.prod())*ratio*int(ann['visibility_token'])/4
                    best.append(dict(camera=channel,source=str(source.resolve()),sample_data_token=sd['token'],
                                     sample_token=ann['sample_token'],annotation_token=ann['token'],
                                     visibility_token=int(ann['visibility_token']),bbox_xyxy=[*clipped_lo.tolist(),*clipped_hi.tolist()],
                                     bbox_width=float(wh[0]),bbox_height=float(wh[1]),in_frame_fraction=ratio,score=score))
            best.sort(key=lambda x:x['score'],reverse=True)
            # Loose preview shortlist, not a hard publication quality threshold.
            screen=[x for x in best if x['visibility_token']>=2 and x['in_frame_fraction']>=.5
                    and x['bbox_width'] >= (16 if kind in ('human','road_obstacle') else 32)
                    and x['bbox_height'] >= (80 if kind=='human' else 16)]
            status='in_confirmed_library' if token in present else 'declared_identity_needs_check' if token in declared else 'not_in_confirmed_library'
            records.append(dict(scene=scene,instance_token=token,category=cat,kind=kind,library_status=status,
                                annotation_count=len(track),visible_annotations=sum(int(x['visibility_token'])>=2 for x in track),
                                duration_s=(max(samples[x['sample_token']]['timestamp'] for x in track)-min(samples[x['sample_token']]['timestamp'] for x in track))/1e6,
                                explicit_training_target=explicit,native_actor_expected_from_current_parser=expected,
                                registration_note='verify_checkpoint_gaussians_after_training' if expected else 'not_guaranteed_editable_under_current_training_registry',
                                unresolved_library_assets_in_scene=unresolved,
                                source_screen_pass=len(track)>=2 and bool(screen),source_views=(screen or best)[:3],
                                quality_status='metadata_screen_only_not_visually_approved'))
        rows=records[start:]
        scene_rows.append(dict(scene=scene,current_rigid_assets=sum(x['scene']==scene and x['planning_eligible'] and x['kind']=='rigid' for x in assets),
                               current_human_assets=sum(x['scene']==scene and x['planning_eligible'] and x['kind']=='human' for x in assets),
                               unresolved_library_assets=unresolved,
                               **{k+'_official_instances':sum(x['kind']==k for x in rows) for k in ['vehicle','road_obstacle','human']},
                               **{k+'_screened_not_confirmed':sum(x['kind']==k and x['source_screen_pass'] and x['library_status']=='not_in_confirmed_library' for x in rows) for k in ['vehicle','road_obstacle','human']}))
        if len(scene_rows)%10==0:print('Audited',len(scene_rows),'scenes',flush=True)
    candidate=[x for x in records if x['source_screen_pass'] and x['library_status']=='not_in_confirmed_library']
    summary=dict(scenes=len(scene_rows),current_assets=dict(rigid=sum(s['current_rigid_assets'] for s in scene_rows),human=sum(s['current_human_assets'] for s in scene_rows)),
                 unresolved_library_assets=sum(s['unresolved_library_assets'] for s in scene_rows),
                 official_priority_instances=dict(Counter(x['kind'] for x in records)),
                 screened_not_confirmed=dict(Counter(x['kind'] for x in candidate)),
                 candidates_expected_in_training=dict(Counter(x['kind'] for x in candidate if x['native_actor_expected_from_current_parser'])),
                 candidates_not_guaranteed_editable=dict(Counter(x['kind'] for x in candidate if not x['native_actor_expected_from_current_parser'])),
                 caveats=['Not-in-confirmed-library is not proof of absence: resolve unbound assets before regeneration.',
                          'Visibility labels and keyframe projected boxes are screening hints; inspect actual object crops before asset generation.',
                          'Expected parser actor is not a guarantee of surviving owned Gaussians in a trained checkpoint.',
                          'Do not edit frozen active training registries or resume mismatched actor numbering.'])
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (a.output/'objects.json').write_text(json.dumps(records,indent=2)+'\n')
    (a.output/'candidates.json').write_text(json.dumps(candidate,indent=2)+'\n')
    with (a.output/'scenes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(scene_rows[0]));writer.writeheader();writer.writerows(scene_rows)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
