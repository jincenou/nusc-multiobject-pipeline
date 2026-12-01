"""Rank source-bound objects and select a diverse 30-scene weather extension.

Official keyframe boxes are used only for source-image triage. Final insertion
still requires exposure-time interpolation and trained native ownership checks.
"""
import argparse
from collections import Counter, defaultdict
import csv
import itertools
import json
from pathlib import Path
import sys


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a=p.parse_args(); out=a.output.resolve(); out.mkdir(parents=True,exist_ok=True)
    import numpy as np
    from scipy.spatial.transform import Rotation
    from supplement_library_dedup import library_index
    raw=Path('/mnt/public_data/nuScenes'); meta=raw/'v1.0-trainval'
    read=lambda name:json.loads((meta/(name+'.json')).read_text())
    existing={j['scene'] for n in ['queue','followup'] for j in json.loads((a.base_run/(n+'_manifest.json')).read_text())['jobs']}
    scenes={s['name']:s for s in read('scene') if s['name'] not in existing and any(w in s['description'].lower() for w in ['night','rain'])}
    assert len(scenes)==228
    samples={s['token']:s for s in read('sample') if s['scene_token'] in {r['token'] for r in scenes.values()}}
    scene_names={r['token']:r['name'] for r in scenes.values()}
    cats={c['token']:c['name'] for c in read('category')}
    instances={i['token']:cats[i['category_token']] for i in read('instance')}
    allowed={'vehicle.car':'vehicle','vehicle.truck':'vehicle','vehicle.bus.rigid':'vehicle',
             'vehicle.bus.bendy':'vehicle','vehicle.trailer':'vehicle',
             'movable_object.barrier':'road_obstacle','movable_object.trafficcone':'road_obstacle',
             'human.pedestrian.adult':'human','human.pedestrian.construction_worker':'human'}
    tracks=defaultdict(lambda:defaultdict(list))
    print('Reading annotations',flush=True)
    for ann in read('sample_annotation'):
        if ann['sample_token'] in samples and instances[ann['instance_token']] in allowed:
            tracks[scene_names[samples[ann['sample_token']]['scene_token']]][ann['instance_token']].append(ann)
    sensors={x['token']:x['channel'] for x in read('sensor')}
    calibs={x['token']:x for x in read('calibrated_sensor')}
    print('Reading keyframe camera metadata',flush=True)
    frames=[x for x in read('sample_data') if x['sample_token'] in samples and x['is_key_frame'] and sensors[calibs[x['calibrated_sensor_token']]['sensor_token']].startswith('CAM_')]
    pose_ids={x['ego_pose_token'] for x in frames}
    poses={x['token']:x for x in read('ego_pose') if x['token'] in pose_ids}
    rot=lambda q:Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()
    cameras=defaultdict(list)
    for sd in frames:
        c=calibs[sd['calibrated_sensor_token']]; e=poses[sd['ego_pose_token']]
        cameras[sd['sample_token']].append((sd,np.asarray(c['camera_intrinsic']),rot(e['rotation'])@rot(c['rotation']),rot(e['rotation'])@np.asarray(c['translation'])+e['translation'],sensors[c['sensor_token']]))
    del frames, poses
    live, live_receipt=library_index(); write(out/'live_library_dedup.json',live_receipt)
    records=[]; stats=[]
    for name,scene in sorted(scenes.items()):
        objects=[]
        for token,track in tracks[name].items():
            cat=instances[token];kind=allowed[cat]
            if len(track)<4:continue
            views=[]
            for ann in sorted(track,key=lambda x:(int(x['visibility_token']),x['num_lidar_pts']),reverse=True)[:10]:
                w,l,h=ann['size']
                corners=np.asarray(list(itertools.product([-l/2,l/2],[-w/2,w/2],[-h/2,h/2])))
                world=corners@rot(ann['rotation']).T+np.asarray(ann['translation'])
                for sd,K,R,t,channel in cameras[ann['sample_token']]:
                    local=(world-t)@R
                    if (local[:,2]<=.2).any():continue
                    projected=local@K.T;uv=projected[:,:2]/projected[:,2:3]
                    lo,hi=uv.min(0),uv.max(0);clo,chi=np.maximum(lo,[0,0]),np.minimum(hi,[1600,900]);wh=chi-clo
                    if (wh<=0).any():continue
                    fraction=float(wh.prod()/max(float((hi-lo).prod()),1e-8)); visibility=int(ann['visibility_token'])
                    minw,minh=(90,45) if kind=='vehicle' else (24,120) if kind=='human' else (24,30)
                    if fraction<.7 or visibility<(3 if kind=='human' else 2) or wh[0]<minw or wh[1]<minh:continue
                    source=raw/sd['filename']
                    if not source.is_file():continue
                    score=float(wh.prod())*fraction*visibility/4
                    views.append(dict(camera=channel,source=str(source),sample_data_token=sd['token'],timestamp_us=sd['timestamp'],
                        sample_token=ann['sample_token'],annotation_token=ann['token'],visibility_token=visibility,
                        bbox_xyxy=[*clo.tolist(),*chi.tolist()],bbox_width=float(wh[0]),bbox_height=float(wh[1]),in_frame_fraction=fraction,score=score))
            if not views:continue
            views.sort(key=lambda x:x['score'],reverse=True)
            distinct=[]
            for v in views:
                if not distinct or all(v['camera']!=x['camera'] or abs(v['timestamp_us']-x['timestamp_us'])>=400000 for x in distinct):distinct.append(v)
                if len(distinct)==3:break
            position=np.asarray([x['translation'][:2] for x in track]);dynamic=bool((position.std(axis=0,ddof=1)>.5).any())
            row=dict(scene=name,instance_token=token,category=cat,kind=kind,annotation_count=len(track),
                duration_s=(max(samples[x['sample_token']]['timestamp'] for x in track)-min(samples[x['sample_token']]['timestamp'] for x in track))/1e6,
                source_views=distinct,selected_view=distinct[0],candidate_score=distinct[0]['score']*(1+.15*(len(distinct)-1)),
                cross_camera_source_evidence=len({x['camera'] for x in views})>1,
                existing_library_matches=live.get(token,[]),native_actor_expected_from_current_parser=dynamic and kind in ('vehicle','human'),
                source_review_status='pending_visual_review',quality_status='metadata_candidate_only',
                registration_status='must_register_before_training')
            objects.append(row)
        objects.sort(key=lambda x:x['candidate_score'],reverse=True); records.extend(objects)
        counts=Counter(x['kind'] for x in objects)
        d=scene['description'].lower(); group='night_rain' if 'night' in d and 'rain' in d else 'night' if 'night' in d else 'rain'
        quality=sum(min(x['candidate_score'],150000)/150000 for x in objects if x['kind']=='vehicle')
        stats.append(dict(scene=name,description=scene['description'],log_token=scene['log_token'],environment=group,
            vehicles=counts['vehicle'],obstacles=counts['road_obstacle'],humans=counts['human'],
            cross_camera_candidates=sum(x['cross_camera_source_evidence'] for x in objects),
            score=min(quality,8)+min(counts['road_obstacle'],5)*.4+min(counts['human'],3)*.25))
        if len(stats)%20==0:print('Projected',len(stats),'scenes',flush=True)
    write(out/'all_228_candidates.json',records); write(out/'all_228_scene_scores.json',stats)
    selected=[];log_count=Counter()
    for group,quota in [('night_rain',6),('night',12),('rain',12)]:
        pool=[s for s in stats if s['environment']==group and s['vehicles']>=2]
        for _ in range(quota):
            if not pool:raise ValueError('Insufficient suitable scenes for '+group)
            pool.sort(key=lambda s:(log_count[s['log_token']],-s['score'],s['scene']))
            choice=pool.pop(0);selected.append(choice);log_count[choice['log_token']]+=1
    names={s['scene'] for s in selected}; assert len(names)==30 and not names&existing
    final=[]
    for scene in selected:
        scene_records=[x for x in records if x['scene']==scene['scene']]
        for kind,limit in [('vehicle',12),('road_obstacle',6),('human',2)]:
            final.extend([x for x in scene_records if x['kind']==kind][:limit])
    for i,row in enumerate(final):row['review_id']='CE%04d'%i
    write(out/'selected_scenes.json',selected);write(out/'asset_candidates.json',final)
    with (out/'selected_scenes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(selected[0]));writer.writeheader();writer.writerows(selected)
    write(out/'selection_summary.json',dict(scenes=30,groups=dict(Counter(s['environment'] for s in selected)),
        logs=len(log_count),asset_candidates=len(final),categories=dict(Counter(x['category'] for x in final)),
        notes=['Scene and asset ranking uses official metadata; visual review must precede demo input approval.',
               'Night/rain descriptions do not establish fog or rain intensity.',
               'Static object identities must be explicitly registered before this new training run.']))
    print(json.dumps(json.loads((out/'selection_summary.json').read_text()),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
