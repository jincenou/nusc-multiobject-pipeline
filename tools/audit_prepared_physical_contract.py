"""Audit every prepared physical exposure and instance against original nuScenes tables."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict, Counter
import time
import numpy as np
from audit_published_temporal_contract import array_records
from nuscenes.utils.splits import create_splits_scenes


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def is_annotated_keyframe(sample_data, instance_token, annotation_samples):
    """nuScenes get_boxes uses the sample's annotations for its keyframe cameras.

    Camera exposures need not equal the sample timestamp. Require the exact
    official sample/instance annotation; do not add an arbitrary time margin.
    """
    return (sample_data.get('is_key_frame') is True and
            sample_data.get('sample_token') in annotation_samples.get(instance_token, set()))


def audit(queue_path, raw):
    queue=read(queue_path);scene_rows=read(raw/'scene.json')
    scenes={r['token']:r['name'] for r in scene_rows}
    scene_info={r['name']:r for r in scene_rows}
    samples={r['token']:(scenes[r['scene_token']],r['timestamp']) for r in read(raw/'sample.json')}
    official_instances=defaultdict(list)
    annotation_samples=defaultdict(set)
    for row in read(raw/'sample_annotation.json'):
        official_instances[row['instance_token']].append(samples[row['sample_token']])
        annotation_samples[row['instance_token']].add(row['sample_token'])
    splits=create_splits_scenes();split_for={s:key for key in ['train','val'] for s in splits[key]}
    calibs={r['token']:r for r in read(raw/'calibrated_sensor.json')}
    sensors={r['token']:r['channel'] for r in read(raw/'sensor.json')}
    expected={};instances=defaultdict(set);assets=defaultdict(set);errors=[];counts=[];plan_count=0
    boundary_candidates=defaultdict(list);annotated_keyframe_boundaries=[]
    cameras={'CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT'}
    for row in queue['scenes']:
        scene=row['scene'];split=split_for.get(scene)
        if split is None:errors.append(['scene_without_official_split',scene]);continue
        if sha(row['manifest'])!=row['manifest_sha256']:errors.append(['changed_manifest',scene])
        spec=read(row['manifest']);signatures=set();members=set();multi=0;human=0
        for bundle in spec['bundles']:
            signature=None;tokens=set()
            for member in bundle['members']:
                plan=read(member['plan']);token=plan['instance_token'];plan_count+=1
                tokens.add(token);members.add(token);instances[token].add(split);assets[plan['asset_id']].add(split)
                official=official_instances.get(token,[])
                if not official or {x[0] for x in official}!={scene}:
                    errors.append(['instance_scene_mismatch',scene,token]);continue
                low=min(x[1] for x in official);high=max(x[1] for x in official)
                rows=plan['rows'];current=tuple(sorted((r['camera'],r['sample_data_token'],r['timestamp_us']) for r in rows))
                if len(rows)!=6 or {r['camera'] for r in rows}!=cameras:errors.append(['six_camera_set',scene,token])
                if signature is not None and current!=signature:errors.append(['different_member_exposures',scene,token])
                signature=current
                for exposure in rows:
                    if not low<=exposure['timestamp_us']<=high:
                        boundary_candidates[exposure['sample_data_token']].append((scene,token,exposure['timestamp_us']))
                    if (exposure['height'],exposure['width'])!=(900,1600):errors.append(['not_full_frame',scene,token])
                    value=dict(scene=scene,camera=exposure['camera'],timestamp_us=exposure['timestamp_us'],
                               basename=Path(exposure['source']).name,K=exposure['K'])
                    old=expected.setdefault(exposure['sample_data_token'],value)
                    if old!=value:errors.append(['conflicting_exposure_plan',scene,exposure['sample_data_token']])
                    matrix=np.asarray(exposure['world_from_native'])
                    if matrix.shape!=(4,4) or not np.isfinite(matrix).all():errors.append(['invalid_object_transform',scene,token])
                human+=member['kind']=='human'
            if signature in signatures:errors.append(['duplicate_capture',scene])
            if len(tokens)!=len(bundle['members']):errors.append(['duplicate_member',scene])
            signatures.add(signature);multi+=len(tokens)>1
        description=scene_info[scene]['description'].lower()
        environment='night_rain_related' if 'night' in description and 'rain' in description else 'night' if 'night' in description else 'rain_related' if 'rain' in description else 'other_or_unspecified'
        counts.append(dict(scene=scene,split=split,log_token=scene_info[scene]['log_token'],environment=environment,
            prepared_instances=len(members),candidate_captures=len(signatures),multi_object_captures=multi,human_plan_exposures=human))
    checked=set()
    for row in array_records(raw/'sample_data.json'):
        wanted=expected.get(row['token'])
        if wanted is None:continue
        checked.add(row['token']);calib=calibs[row['calibrated_sensor_token']]
        value=(samples[row['sample_token']][0],sensors[calib['sensor_token']],row['timestamp'],Path(row['filename']).name)
        target=(wanted['scene'],wanted['camera'],wanted['timestamp_us'],wanted['basename'])
        if value!=target:errors.append(['official_exposure_mismatch',row['token']])
        for scene,token,timestamp in boundary_candidates.get(row['token'],[]):
            if value==target and is_annotated_keyframe(row,token,annotation_samples):
                annotated_keyframe_boundaries.append(dict(scene=scene,instance_token=token,
                    sample_data_token=row['token'],sample_token=row['sample_token'],
                    exposure_timestamp_us=timestamp,annotation_sample_timestamp_us=samples[row['sample_token']][1],
                    rule='Exact official keyframe sample has this instance annotation; nuScenes get_boxes returns that annotation'))
            else:
                errors.append(['outside_official_trajectory',scene,token,timestamp])
        if not np.allclose(np.asarray(wanted['K']).reshape(3,3),calib['camera_intrinsic'],atol=1e-3,rtol=0):
            errors.append(['official_intrinsics_mismatch',row['token']])
    for token in expected.keys()-checked:errors.append(['official_exposure_missing',token])
    for token in boundary_candidates.keys()-checked:
        errors.extend(['outside_official_trajectory',scene,instance,timestamp]
                      for scene,instance,timestamp in boundary_candidates[token])
    leaks={kind:{k:sorted(v) for k,v in mapping.items() if len(v)>1} for kind,mapping in [('instance',instances),('asset_id',assets)]}
    environments=[]
    for env in sorted({r['environment'] for r in counts}):
        rows=[r for r in counts if r['environment']==env]
        environments.append(dict(environment=env,prepared_scenes=len(rows),independent_logs=len({r['log_token'] for r in rows}),
            prepared_instances=sum(r['prepared_instances'] for r in rows),candidate_captures=sum(r['candidate_captures'] for r in rows)))
    return dict(created=time.time(),queue=str(queue_path.resolve()),queue_sha256=sha(queue_path),scenes=len(counts),
        plans_checked=plan_count,official_exposures_checked=len(checked),unique_instances=len(instances),
        errors=errors,split_leaks=leaks,passed=not errors and not any(leaks.values()),
        annotated_keyframe_boundaries=annotated_keyframe_boundaries,
        official_annotation_support_rule='Inside annotation interval, or exact official keyframe with the same instance annotated at its sample; no arbitrary timestamp tolerance',
        environment_summary=environments,scene_summary=counts,
        scope='Prepared plans only: original camera, timestamp, basename, intrinsics, instance scene/support interval, six-camera grouping, scene-based split and asset-ID isolation. Not visual certification, payload-alias leakage certification, camera-pose optimization validation or published counts.',
        environment_method='Scene description keywords; rain-related may include before/after rain. No fog/extreme-weather inference.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--queue',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.queue,a.raw);a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['scene_summary','errors','split_leaks']},indent=2));print('errors',len(result['errors']))
    raise SystemExit(0 if result['passed'] else 1)
