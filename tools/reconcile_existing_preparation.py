"""Offline inventory reconciliation. Never enqueue, render, or alter source packages.

The result separates record aliases from physical instances and validates lightweight
dependencies. It is not a geometry approval or a substitute for render-time hashes.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.full_frame_inventory import HISTORICAL_EXCLUSIONS


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def payload_exists(path):
    p = Path(path)
    return p.is_file() or (p.is_dir() and (p/'manifest.json').is_file())


def outside_task_dataset(asset):
    # Importer collection names are not proof of a different source dataset.
    return asset.get('dataset') in {'waymo', 'web', 'emergency_traffic_signs'}


def reconcile(root, output, versions=None):
    output.mkdir(parents=True, exist_ok=False)
    coverage = read(root/'all_existing_preparation_20261126/coverage.json')
    scope = set(coverage['scope_scenes']) - set(HISTORICAL_EXCLUSIONS)
    versions = versions or root/'unified_prepared_versions_20261126'
    launch = read(versions/'launch.json')['command']
    roots = [Path(x) for x in launch[launch.index('--roots')+1:launch.index('--output')]]
    candidates = defaultdict(list)
    admissions = defaultdict(list)
    rejection = defaultdict(list)
    selected = defaultdict(list)
    instances = defaultdict(set)
    payloads = defaultdict(set)
    issues = []
    scenes = []
    for record in coverage['records']:
        a = record['asset']
        candidates[(a['kind'], a['asset_id'])].append(a)
    for base in roots:
        gate = base/'control/admission.json'
        if gate.exists():
            for row in read(gate).get('held', []):
                rejection[row['asset_id']].append(dict(evidence=str(gate), reason=row['reason']))
        inventory = base/'inventory.json'
        if inventory.exists():
            for a in read(inventory).get('assets', []):
                candidates[(a['kind'], a['asset_id'])].append(a)
        for p in (base/'scenes').glob('*/assets/*/admission.json'):
            a = read(p); asset = a['asset']; key = (asset['kind'], asset['asset_id'])
            candidates[key].append(asset)
            if a.get('prepared_groups', 0):
                admissions[key].append(str(p))
        for p in (base/'scenes').glob('*/status.json'):
            for a in read(p).get('rejected_assets', []):
                rejection[a['asset_id']].append(dict(evidence=str(p), reason=a.get('error')))

    cameras = {'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
               'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'}
    plan_count = 0
    for latest in sorted((versions/'scenes').glob('*/latest.json')):
        ref = read(latest); manifest_path = Path(ref['manifest']); manifest = read(manifest_path)
        scene = latest.parent.name
        if scene not in scope:
            continue
        evidence = read(manifest_path.parent/'evidence.json')
        errors = []; assets = {}; dependencies = {}; signatures = set(); ephemeral = 0

        def depend(path, role):
            p = Path(path)
            if str(p) not in dependencies:
                try:
                    s = p.stat()
                    if not p.is_file():
                        raise OSError('not a file')
                    dependencies[str(p)] = dict(role=role, size=s.st_size, mtime_ns=s.st_mtime_ns)
                except OSError:
                    dependencies[str(p)] = dict(role=role, missing=True)
                    errors.append(dict(reason='missing_'+role, path=str(p)))

        if digest(manifest_path) != ref['manifest_sha256']:
            errors.append(dict(reason='manifest_hash_changed', path=str(manifest_path)))
        for review in manifest.get('preparation_reviews', []):
            depend(review['path'], 'preparation_review')
            if Path(review['path']).is_file() and digest(review['path']) != review['sha256']:
                errors.append(dict(reason='preparation_review_changed', path=review['path']))
        depend(manifest['captures'], 'captures')
        meta = Path(manifest['captures']).with_suffix('').with_suffix('.json')
        depend(meta, 'capture_metadata')
        if meta.is_file():
            checkpoint = Path(read(meta)['checkpoint'])
            depend(checkpoint, 'checkpoint')
            depend(checkpoint.parent.parent/'config.yml', 'scene_config')
        for bundle in manifest['bundles']:
            bundle_signature = None; tokens = set()
            for member in bundle['members']:
                pp = Path(member['plan'])
                depend(pp, 'plan')
                if not pp.is_file():
                    continue
                plan = read(pp); plan_count += 1; ph = digest(pp)
                if evidence['plans'].get(str(pp.resolve())) != ph:
                    errors.append(dict(reason='plan_hash_changed', path=str(pp)))
                key = (member['kind'], plan['asset_id']); token = plan['instance_token']
                if token in tokens:
                    errors.append(dict(reason='duplicate_instance', path=str(pp)))
                tokens.add(token)
                rows = plan['rows']; sig = tuple(sorted((x['camera'], x['sample_data_token'], x['timestamp_us']) for x in rows))
                if len(rows) != 6 or {x['camera'] for x in rows} != cameras:
                    errors.append(dict(reason='not_six_distinct_cameras', path=str(pp)))
                if bundle_signature is not None and sig != bundle_signature:
                    errors.append(dict(reason='inconsistent_group_exposures', path=str(pp)))
                bundle_signature = sig
                if 'baked_human_binding' in plan:
                    binding_path = Path(plan['baked_human_binding']['path'])
                    depend(binding_path, 'human_binding')
                    binding = read(binding_path)
                    if digest(binding_path) != plan['baked_human_binding']['sha256']:
                        errors.append(dict(reason='human_binding_hash_changed', path=str(binding_path)))
                    asset_path = binding['runtime']
                    depend(asset_path, 'asset')
                    if binding['instance_token'] != token:
                        errors.append(dict(reason='human_binding_identity_mismatch', path=str(binding_path)))
                    if any(not 0 <= x['asset_frame'] <= binding['frame_count']-1 for x in rows):
                        errors.append(dict(reason='human_action_outside_runtime', path=str(pp)))
                else:
                    asset_path = plan['asset']
                    if Path(asset_path).is_dir():
                        package_manifest = Path(asset_path)/'manifest.json'
                        depend(package_manifest, 'asset_manifest')
                        if package_manifest.is_file():
                            for filename in read(package_manifest).get('source_hashes', {}):
                                depend(Path(asset_path)/'runtime'/filename, 'human_runtime')
                    else:
                        depend(asset_path, 'asset')
                for x in rows:
                    depend(x['source'], 'source_image')
                    if (x.get('height'), x.get('width')) != (900, 1600):
                        errors.append(dict(reason='incorrect_dimensions', path=str(pp)))
                a = assets.setdefault(key, dict(kind=key[0], asset_id=key[1], instance_token=token,
                    asset_path=asset_path, groups=0, min_timestamp_us=min(x['timestamp_us'] for x in rows),
                    max_timestamp_us=max(x['timestamp_us'] for x in rows)))
                a['groups'] += 1
                a['min_timestamp_us'] = min(a['min_timestamp_us'], min(x['timestamp_us'] for x in rows))
                a['max_timestamp_us'] = max(a['max_timestamp_us'], max(x['timestamp_us'] for x in rows))
                mp = Path(member['motion'])/'manifest.json'
                if member['kind'] == 'human' and member.get('temporary_motion'):
                    # The renderer intentionally removes transient six-exposure exports.
                    # Runtime + plan persist; absent transient NPZ is not missing preprocessing.
                    ephemeral += 1
                    continue
                depend(mp, 'motion_manifest')
                if mp.is_file():
                    motion = read(mp)
                    if motion.get('plan_sha256') != ph:
                        errors.append(dict(reason='motion_plan_mismatch', path=str(mp)))
                    mr = {x['camera']: x for x in motion['rows']}
                    if len(motion['rows']) != 6 or set(mr) != cameras:
                        errors.append(dict(reason='motion_camera_mismatch', path=str(mp)))
                    for x in rows:
                        y = mr.get(x['camera'], {})
                        if y.get('timestamp_us') != x['timestamp_us'] or y.get('asset_frame') != x['asset_frame']:
                            errors.append(dict(reason='motion_time_mismatch', path=str(mp)))
                    for x in motion['rows']:
                        depend(x['path'], 'motion_payload')
            if bundle_signature in signatures:
                errors.append(dict(reason='duplicate_capture_bundle', path=str(manifest_path)))
            signatures.add(bundle_signature)
        for k, a in assets.items():
            selected[k].append(dict(scene=scene, version=ref['version'], manifest=str(manifest_path)))
            instances[(scene, a['instance_token'])].add(k)
            payloads[str(Path(a['asset_path']).resolve())].add(k)
            candidates[k].append(dict(a, scene=scene, identity_verified=True))
        package = dict(scene=scene, source_version=ref['version'], source_manifest=str(manifest_path),
            source_manifest_sha256=ref['manifest_sha256'], assets=list(assets.values()),
            groups=len(manifest['bundles']), dependencies=dependencies, issues=errors,
            temporary_human_exports=ephemeral, state='dependencies_present' if not errors else 'repair_needed',
            validation_scope='Plan hashes, file existence/stat, six-camera geometry and motion timestamps. '
                             'No checkpoint load, payload checksum, visual or official-trajectory certification.',
            combination_policy='all_eligible_once', render_manifest_created=False,
            exclusions=sorted(HISTORICAL_EXCLUSIONS))
        write(output/'scenes'/scene/'preparation.json', package)
        scenes.append({k: package[k] for k in ['scene','source_version','groups','state','temporary_human_exports']})
        scenes[-1].update(assets=len(assets), issues=len(errors))
        issues.extend(dict(scene=scene, **e) for e in errors)

    records = []
    for key, variants in sorted(candidates.items()):
        # Prefer an extant verified payload, not whichever inventory happened to be read last.
        asset = max(variants, key=lambda a: (payload_exists(a['asset_path']), bool(a.get('identity_verified'))))
        scene = asset.get('scene'); token = asset.get('instance_token')
        same_payload = payloads.get(str(Path(asset['asset_path']).resolve()), set())
        same_instance = instances.get((scene, token), set()) if asset.get('identity_verified') and token else set()
        # Some nuScenes importers use a collection name (vehicles_json_20261105)
        # as dataset. Only explicitly unrelated datasets can be excluded here.
        if outside_task_dataset(asset): state = 'outside_task_dataset'
        elif scene in HISTORICAL_EXCLUSIONS: state = 'excluded_scene'
        elif key in selected: state = 'selected_in_scene_version'
        elif same_payload: state = 'same_payload_already_selected'
        elif scene not in scope: state = 'outside_scope_or_scene_unresolved'
        elif not payload_exists(asset['asset_path']): state = 'payload_missing'
        elif same_instance: state = 'verified_instance_already_represented'
        elif admissions.get(key): state = 'prepared_not_selected'
        elif not asset.get('identity_verified'): state = 'identity_binding_pending'
        elif rejection.get(key[1]): state = 'previous_preparation_issue'
        else: state = 'verified_needs_preparation'
        records.append(dict(asset=asset, state=state, selected=selected.get(key, []),
            existing_admissions=admissions.get(key, []), prior_issues=rejection.get(key[1], []),
            equivalent_selected_assets=[list(k) for k in sorted(same_payload | same_instance)]))
    write(output/'asset_ledger.json', dict(records=records))
    actionable = [x for x in records if x['state'] in {'prepared_not_selected', 'verified_needs_preparation', 'previous_preparation_issue'}]
    write(output/'work_queue.json', dict(records=actionable, policy='Reuse evidence; no regeneration; do not enqueue automatically'))
    summary = dict(created=time.time(), source_roots=[str(p) for p in roots],
        record_counts=dict(Counter(x['state'] for x in records)), scene_counts=dict(Counter(x['state'] for x in scenes)),
        selected_asset_records=len(selected), selected_physical_instances=len(instances), checked_plans=plan_count,
        dependency_issue_counts=dict(Counter(x['reason'] for x in issues)), scenes=scenes,
        semantics='Record aliases are not extra physical instances. Dependencies-present is not final visual approval.')
    write(output/'summary.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in {'scenes','source_roots'}}), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--versions', type=Path)
    a = p.parse_args(); reconcile(a.root, a.output, a.versions)
