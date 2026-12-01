"""Recover reviewed obstacle plans and combine them with current scene members.

Requires the exact registered checkpoint used for the original obstacle fit.
Source aliases, calibrations, timestamps, ownership and motion hashes are checked;
world placement and human action times are retained. A new joint pilot remains due.
"""
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def absolute(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT/path


def sha(path):
    h = hashlib.sha256()
    with absolute(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2)+'\n')


def build(base, scene, output):
    if output.exists():
        raise ValueError('Require a fresh package directory')
    torch.set_num_threads(4)
    run = base.parent
    tail = base/'residual_source_preparation_v1'
    asset = next(a for a in read(tail/'inventory.json')['assets'] if a['scene']==scene)
    assert asset['planning_eligible']
    metadata = read(Path(asset['asset_path']).parent/'asset.json')
    binding = metadata['provenance']['insertion_binding']
    assert sha(binding['plan']) == binding['plan_sha256']
    captures = tail/'scenes'/scene/'captures.captures.pt'
    cache = torch.load(captures, map_location='cpu', weights_only=False)
    meta = cache['result']
    assert absolute(binding['checkpoint']).resolve() == Path(meta['checkpoint']).resolve()
    old = run/'asset_supplement/obstacle_pairs_v1'/scene/'manifest.json'
    old_recipe = read(old.parent/'render/recipe.json')
    assert sha(meta['checkpoint']) == old_recipe['checkpoint_sha256']
    assert sha(Path(meta['checkpoint']).parent.parent/'config.yml') == old_recipe['config_sha256']
    current = base/'production_packages_v12/scenes'/scene/'manifest.json'
    current_spec = read(current)
    current_evidence = read(current.with_name('evidence.json'))
    assert sha(current) == current_evidence['manifest_sha256']
    actors = {a['instance_token']:a for a in meta['actors']}
    camera_index = {Path(p).name:i for i,p in enumerate(cache['images'])}
    raw = Path('/mnt/public_data/nuScenes/v1.0-trainval')
    sample_times = {r['token']:r['timestamp'] for r in read(raw/'sample.json')}
    intervals = defaultdict(list)
    for row in read(raw/'sample_annotation.json'):
        intervals[row['instance_token']].append(sample_times[row['sample_token']])
    signatures = {}
    for key, group in cache['capture_groups'].items():
        signature = tuple(sorted((cam, token, cache['rows'][token]['timestamp']) for cam,token in group.items()))
        signatures[signature] = key
    hash_cache = {}

    def cached_sha(path):
        path = str(absolute(path))
        if path not in hash_cache:
            hash_cache[path] = sha(path)
        return hash_cache[path]

    groups = {}; skipped = []; proofs = []
    for source in [current, old]:
        for bundle in read(source)['bundles']:
            for original in bundle['members']:
                original_path = absolute(original['plan'])
                old_sha = sha(original_path)
                if source == current:
                    assert old_sha == current_evidence['plans'][str(original_path.resolve())]
                plan = read(original_path); token = plan['instance_token']
                actor = actors[token]
                assert actor['gaussians'] > 0, token
                rows = plan['rows']
                signature = tuple(sorted((r['camera'],r['sample_data_token'],r['timestamp_us']) for r in rows))
                assert len(signature)==6 and len({r[0] for r in signature})==6
                assert signature in signatures
                key = signatures[signature]
                lower,upper = min(intervals[token]), max(intervals[token])
                unsupported = []
                for row in rows:
                    physical = cache['rows'][row['sample_data_token']]
                    assert physical['channel']==row['camera'] and physical['timestamp']==row['timestamp_us']
                    index = camera_index[Path(physical['filename']).name]
                    camera = cache['cameras'][index:index+1]
                    if not lower<=row['timestamp_us']<=upper or not actor['timestamps'][0]<=float(camera.times.item())<=actor['timestamps'][-1]:
                        unsupported.append(row['camera'])
                    assert Path(row['source']).name == Path(cache['images'][index]).name
                    assert cached_sha(row['source']) == cached_sha(cache['images'][index])
                    np.testing.assert_allclose(camera.get_intrinsics_matrices().numpy(),row['K'],atol=1e-4,rtol=0)
                    np.testing.assert_allclose(camera.camera_to_worlds.numpy(),row['model_camera_to_world'],atol=1e-5,rtol=0)
                    assert (int(camera.height.item()),int(camera.width.item())) == (row['height'],row['width']) == (900,1600)
                    row['source'] = str(absolute(cache['images'][index]))
                if unsupported:
                    skipped.append(dict(plan=str(original_path), instance_token=token, cameras=unsupported,
                                        reason='outside_official_or_registered_native_interval'))
                    continue
                plan['capture_group_key'] = key
                if 'asset' in plan:
                    plan['asset'] = str(absolute(plan['asset']))
                    assert Path(plan['asset']).is_file()
                if token == asset['instance_token']:
                    assert cached_sha(plan['asset']) == asset['source_revision']
                    plan['asset'] = asset['asset_path']
                dest = output/'members'/token/key
                member = dict(original,plan=str(dest/'plan.json'),motion=str(dest/'motion'))
                if original['kind']=='rigid':
                    motion_path = absolute(original['motion'])/'manifest.json'
                    motion = read(motion_path)
                    assert motion['plan_sha256']==old_sha
                    for row in motion['rows']:
                        row['path']=str(absolute(row['path']))
                        assert cached_sha(row['path'])==row['sha256']
                    write(dest/'plan.json',plan)
                    motion['plan_sha256']=sha(dest/'plan.json')
                    write(dest/'motion/manifest.json',motion)
                    member['temporary_motion']=False
                else:
                    write(dest/'plan.json',plan)
                    member['temporary_motion']=True
                members = groups.setdefault(signature,{})
                assert token not in members
                members[token]=member
                proofs.append(dict(original_plan=str(original_path),original_plan_sha256=old_sha,
                    new_plan=str(dest/'plan.json'),new_plan_sha256=sha(dest/'plan.json'),
                    instance_token=token,kind=original['kind']))
    ordered = sorted(groups,key=lambda sig:(min(x[2] for x in sig),sig))
    bundles = [dict(members=[groups[sig][t] for t in sorted(groups[sig])]) for sig in ordered]
    result = dict(current_spec,captures=str(captures),raw='/mnt/public_data/nuScenes',bundles=bundles,
                  combination_policy='all_eligible_once')
    write(output/'manifest.json',result)
    source_time = metadata['provenance']['source']['timestamp_us']
    candidates = [(i,b) for i,b in enumerate(bundles) if any(read(m['plan'])['instance_token']==asset['instance_token'] for m in b['members'])]
    def distance(index):
        return min(abs(t-source_time) for _,_,t in ordered[index])
    chosen = {min(candidates,key=lambda pair:distance(pair[0]))[0]}
    joint = [(i,b) for i,b in candidates if len(b['members'])>1]
    if joint:
        chosen.add(min(joint,key=lambda pair:distance(pair[0]))[0])
    write(output/'pilot_manifest.json',dict(result,bundles=[bundles[i] for i in sorted(chosen)]))
    verification = dict(scene=scene,checkpoint=meta['checkpoint'],checkpoint_sha256=old_recipe['checkpoint_sha256'],
        original_obstacle_manifest=str(old),original_obstacle_manifest_sha256=sha(old),
        prior_ready_manifest=str(current),prior_ready_manifest_sha256=sha(current),
        capture_probe_sha256=sha(captures.with_suffix('').with_suffix('.json')),
        source_binding=asset['binding_receipt'],source_binding_sha256=sha(asset['binding_receipt']),
        groups=len(bundles),instances=sorted({t for members in groups.values() for t in members}),
        multi_object_groups=sum(len(b['members'])>1 for b in bundles),pilot_groups=len(chosen),
        skipped=skipped,plans=proofs,geometry_and_action_unchanged=True,
        checkpoint_changed_for_existing_scene_members=True,
        joint_insertion_review_pending=True,no_new_asset_generation=True)
    write(output/'verification.json',verification)
    write(output/'status.json',dict(state='prepared',stage='registered_checkpoint_joint_pilot_pending',
                                  planned_bundles=len(bundles),prepared_assets=len(verification['instances']),quality_certified=False))
    print(json.dumps({k:v for k,v in verification.items() if k not in ['plans','skipped']},indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True);p.add_argument('--scene',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();build(a.base,a.scene,a.output)
