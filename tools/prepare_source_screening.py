"""Build source-first Qwen packets from existing raw proposals, without assets.

Accepts candidate.json files or raw_opportunities.json.gz files. For a scan,
--centers-per-scene bounds intake (default one); it is not an object-count cap.
Also accepts --segmented for a separate actual-mask review queue.
"""
import argparse
import copy
import gzip
from pathlib import Path

from PIL import Image, ImageDraw
from tools.source_screening_state import read, write, sha, digest, reserve, valid_segment
from tools.build_raw_multiobject_demo import load_scene, exposure_pose, RAW, RUN, CAMERAS

C = RUN/'consolidated_preparation_20261128'


def checked_view(scene, member, view):
    v = copy.deepcopy(view)
    idx = scene['idx']
    ann = idx['sample_annotation'][v['annotation_token']]
    sd = idx['sample_data'][v['sample_data_token']]
    calib = idx['calibrated_sensor'][sd['calibrated_sensor_token']]
    camera = idx['sensor'][calib['sensor_token']]['channel']
    if (ann['instance_token'] != member['instance_token'] or
            v['instance_token'] != member['instance_token'] or
            sd['timestamp'] != v['timestamp_us'] or v['camera'] != camera or
            v['sample_token'] != ann['sample_token'] or
            (sd['is_key_frame'] and sd['sample_token'] != ann['sample_token']) or
            Path(v['source']).resolve() != (RAW/sd['filename']).resolve()):
        raise ValueError('Official source identity/exposure mismatch')
    category = idx['category'][idx['instance'][member['instance_token']]['category_token']]['name']
    if category != member['category']:
        raise ValueError('Official category mismatch')
    import numpy as np
    pose=exposure_pose(scene,ann,sd['timestamp'])
    if pose is None:raise ValueError('Source lies outside real trajectory support')
    position,rotation,size=pose
    quaternion=rotation.as_quat()[[3,0,1,2]]
    if (not np.allclose(v['translation_world_m'],position,atol=1e-5,rtol=0) or
            not np.allclose(v['size_wlh_m'],size,atol=1e-5,rtol=0) or
            not (np.allclose(v['rotation_world_wxyz'],quaternion,atol=1e-5,rtol=0) or
                 np.allclose(v['rotation_world_wxyz'],-quaternion,atol=1e-5,rtol=0))):
        raise ValueError('3D pose/dimensions differ from official exposure interpolation')
    with Image.open(v['source']) as image:
        if image.size != (1600, 900):
            raise ValueError('Source must retain native 1600 x 900 pixels')
    box = v['bbox_xyxy']
    if not (0 <= box[0] < box[2] <= 1600 and 0 <= box[1] < box[3] <= 900):
        raise ValueError('Invalid source box')
    v.update(camera_intrinsic=calib['camera_intrinsic'], sensor_to_ego=calib,
             ego_to_world=idx['ego_pose'][sd['ego_pose_token']], source_sha256=sha(v['source']))
    return v


def prepare(candidates, output, scope_path, centers_per_scene=1):
    output = Path(output).resolve()
    reserve(output)
    scope = read(scope_path)
    scoped = {r['scene']:r for r in scope['records']}
    contract = read(C/'execution_contract.json')
    excluded = set(contract['excluded_scenes']) | set(scope['excluded_scene_names'])
    scenes, jobs, objects, captures, seen = {}, {}, [], [], set()
    for path in candidates:
        path = Path(path)
        if path.suffix == '.gz':
            import json
            with gzip.open(path, 'rt') as f:
                data = json.load(f)
            centers = data['centers'][:centers_per_scene]
        else:
            centers = [read(path)]
        for center in centers:
            name = center['scene'] if 'scene' in center else data['scene']
            record = scoped[name]  # Out-of-scope scenes are an error, never silently added.
            cid = name + ':' + center['sample_token']
            if cid in seen:
                continue
            seen.add(cid)
            if name not in scenes:
                scenes[name] = load_scene(name)
            scene = scenes[name]
            scene_row = next(r for r in scene['idx']['scene'].values() if r['name'] == name)
            exposures = [dict(camera=cam, sample_data_token=sd['token'], timestamp_us=sd['timestamp'],
                              source=str(RAW/sd['filename'])) for cam, sd in scene['groups'][center['sample_token']].items()]
            if {e['camera'] for e in exposures} != set(CAMERAS):
                raise ValueError('Missing official camera exposure')
            captures.append(dict(candidate_id=cid, scene=name, sample_token=center['sample_token'],
                                 timestamp_us=center['timestamp_us'], exposures=exposures,
                                 proposed_instances=[m['instance_token'] for m in center['members']],
                                 source_candidate=str(path.resolve()), sampling_validated=False))
            for member in center['members']:
                row = copy.deepcopy(member)
                views = {v['sample_data_token']:v for v in [member['selected_view']]+member['source_views']}
                verified = [checked_view(scene, member, v) for v in views.values()]
                token = member['instance_token']
                track_times = [scene['idx']['sample'][a['sample_token']]['timestamp'] for a in scene['tracks'][token]]
                row.update(scene=name, scene_token=scene_row['token'], log=scene['idx']['log'][scene_row['log_token']],
                           track_id=token, checkpoint=record['checkpoint'], prepared=record['prepared'],
                           trajectory_support_us=[min(track_times), max(track_times)],
                           candidate_id=cid, source_candidate=str(path.resolve()), source_views=verified,
                           selected_view=verified[0], source_job_ids=[], scene_excluded=name in excluded)
                for v in verified:
                    key = digest(dict(scene=name, instance=token, token=v['sample_data_token'],
                                      bbox=v['bbox_xyxy'], source_sha256=v['source_sha256']))
                    jid = name+'_'+token+'_'+key[:16]
                    row['source_job_ids'].append(jid)
                    if jid in jobs:
                        continue
                    folder = output/'packets'/key[:2]/key
                    reserve(folder)
                    folder.mkdir(parents=True, exist_ok=True)
                    context_path, crop_path = folder/'context.png', folder/'crop.png'
                    if not context_path.exists() or not crop_path.exists():
                        im = Image.open(v['source']).convert('RGB')
                        box = v['bbox_xyxy']
                        context = im.copy()
                        ImageDraw.Draw(context).rectangle(box, outline='#ff20ff', width=4)
                        context.save(context_path)
                        im.crop((max(0,int(box[0])-8), max(0,int(box[1])-8),
                                 min(1600,int(box[2])+9), min(900,int(box[3])+9))).save(crop_path)
                    jobs[jid] = dict(job_id=jid, stage='raw_source', scene=name, instance_token=token,
                                     category=member['category'], view=v, source_sha256=v['source_sha256'],
                                     identity_verified=True, scene_excluded=name in excluded,
                                     images=[str(context_path),str(crop_path)],
                                     metadata=dict(category=member['category'], camera=v['camera'], native_image_hw=[900,1600],
                                                   bbox_xyxy=v['bbox_xyxy']))
                objects.append(row)
    write(output/'jobs.json', list(jobs.values()))
    write(output/'objects.json', objects)
    write(output/'captures.json', captures)
    write(output/'preparation.json', dict(scope_manifest=str(scope_path), scope_sha256=sha(scope_path),
          objects=len(objects), jobs=len(jobs), captures=len(captures), asset_library_used_for_selection=False,
          contract_sha256=sha(C/'execution_contract.json'), production_enabled=False))
    return dict(jobs=len(jobs), objects=len(objects), captures=len(captures))


def prepare_masks(segmented, output):
    import numpy as np
    from scipy.ndimage import label
    output = Path(output).resolve()
    jobs = []
    for row in read(segmented):
        for view in row['views']:
            key = digest([row['instance_token'], view['sample_data_token'], view['sha256']])
            folder = output/'packets'/key
            reserve(folder)
            folder.mkdir(parents=True, exist_ok=True)
            observed = folder/'observed.png'
            Image.open(view['source']).convert('RGB').crop(view['crop_box']).save(observed)
            holds = []
            if valid_segment(view):
                labels, _ = label(np.asarray(Image.open(view['mask_path']).convert('L'))>0,
                                  structure=np.ones((3,3)))
                sizes = sorted(np.bincount(labels.ravel())[1:], reverse=True)
                if len(sizes)>1 and sizes[1] >= max(64, sum(sizes)*.005):
                    holds.append('substantial_disconnected_foreground_requires_review')
            else:
                holds.append('invalid_segmentation_evidence')
            jobs.append(dict(job_id=row['scene']+'_'+row['instance_token']+'_'+key[:16], stage='mask',
                             scene=row['scene'], instance_token=row['instance_token'], category=row['category'],
                             view=view, images=[str(observed),view['anchor']], identity_verified=True,
                             deterministic_mask_holds=holds,
                             metadata=dict(category=row['category'], layout='original then actual masked input')))
    write(output/'jobs.json', jobs)
    return dict(mask_jobs=len(jobs))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--candidates', type=Path, nargs='+')
    group.add_argument('--segmented', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--scope', type=Path, default=C/'multiobject_rebuild_v1/scope_scan_v1/scope_manifest.json')
    p.add_argument('--centers-per-scene', type=int, default=1)
    a = p.parse_args()
    if a.centers_per_scene < 1:
        p.error('centers-per-scene must be positive')
    result = prepare(a.candidates, a.output, a.scope, a.centers_per_scene) if a.candidates else prepare_masks(a.segmented, a.output)
    print(result)


if __name__ == '__main__':
    main()
