"""Read-only scene planning for a new full-frame nuScenes pair release.

Reuse archived identity evidence, but recheck current payloads and official
instances. Never start training, change asset metadata, or delete checkpoints.
Checkpoint presence/configuration is not a claim of render-quality approval.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re

# Preserve explicit historical scene exclusions when proposing a new queue.
# New inventory membership alone is not approval to reintroduce old failures.
HISTORICAL_EXCLUSIONS = {
    'scene-0012': 'User excluded the scene and requested deletion of its generated assets and pairs on 2026-11-25.',
    'scene-0057': 'User excluded the blurry scene and requested its reconstruction deletion.',
    'scene-0022': 'Explicit user exclusion recorded in experiments/FINAL_DATASET.json.',
    'scene-0034': 'Explicit user exclusion recorded in experiments/FINAL_DATASET.json.',
    'scene-0049': 'Explicit user exclusion recorded in experiments/FINAL_DATASET.json.',
    'scene-0054': 'Explicit user exclusion recorded in experiments/FINAL_DATASET.json.',
}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def official_index(raw):
    root = raw / 'v1.0-trainval'
    scenes = {x['token']: x['name'] for x in read(root/'scene.json')}
    samples = {x['token']: scenes[x['scene_token']] for x in read(root/'sample.json')}
    instances = {x['token']: x for x in read(root/'instance.json')}
    annotations = read(root/'sample_annotation.json')
    per_instance = defaultdict(set)
    annotation_instances = {}
    for row in annotations:
        per_instance[row['instance_token']].add(samples[row['sample_token']])
        annotation_instances[row['token']] = row['instance_token']
    return instances, dict(per_instance), annotation_instances


def rigid_identity(asset, historical):
    """Conflicting identity declarations are held, never silently overridden."""
    p = asset.get('provenance', {})
    s = p.get('source', {})
    scene = p.get('scene_id') or s.get('scene_id') or s.get('scene_name') or s.get('scene')
    claims = []
    for value in [p.get('instance_token'), s.get('instance_token'), s.get('instance')]:
        if value:
            claims.append((value, 'direct_official_token'))
    binding = s.get('production_identity') or p.get('production_identity', {})
    parts = (binding.get('native_id') or '').split(':')
    if binding.get('status') == 'matched' and len(parts) == 3 and parts[:2] == ['nuscenes', scene]:
        claims.append((parts[2], 'current_production_identity'))
    prior = historical.get(('rigid', asset['uid']))
    if prior and prior.get('identity_verified') and prior.get('scene') == scene:
        claims.append((prior['instance_token'], 'archived_verified_identity'))
    tokens = {t for t, _ in claims}
    if len(tokens) > 1:
        return scene, None, ['identity_claim_conflict'], sorted({b for _, b in claims})
    return scene, next(iter(tokens), None), [], sorted({b for _, b in claims})


def nuscenes_source(asset):
    """A producer namespace must not override the reference's explicit dataset."""
    source=asset.get('provenance',{}).get('source',{})
    return (asset.get('dataset')=='nuscenes' or source.get('dataset')=='nuscenes'
            or source.get('source_kind')=='nuscenes_exact_instance')


def check_identity(scene, token, instances, instance_scenes):
    if token not in instances:
        return ['official_identity_unresolved']
    if instance_scenes.get(token) != {scene}:
        return ['official_scene_mismatch']
    if instances[token]['nbr_annotations'] < 2:
        return ['singleton_without_supported_motion_interval']
    return []


def checkpoint_record(path):
    config = path.parent.parent/'config.yml'
    if not config.is_file():
        return dict(path=str(path), scene=None, errors=['config_missing'])
    text = config.read_text()
    def field(name):
        match = re.search(r'^\s+' + re.escape(name) + r':\s*([^\n]+)', text, re.M)
        return match[1].strip() if match else None
    scene = field('sequence')
    step = int(path.stem.removeprefix('step-'))
    parser = field('dataparser')
    errors = []
    if step < 30000:
        errors.append('incomplete_training')
    if field('train_split_fraction') != '1.0':
        errors.append('not_full_exposure_training')
    if field('optimize_trajectories') == 'true':
        errors.append('optimized_actor_trajectories_need_validation')
    if field('use_camopt_in_eval') == 'true':
        errors.append('optimized_camera_recovery_required')
    if parser and 'TrainOnlyNuScenesConfig' in parser:
        errors.append('custom_parser_subset_requires_recovery')
    return dict(path=str(path), config=str(config), scene=scene, step=step,
                bytes=path.stat().st_size, config_sha256=sha(config),
                dataparser=parser, train_split_fraction=field('train_split_fraction'),
                optimize_trajectories=field('optimize_trajectories'),
                errors=errors, current_adapter_candidate=not errors,
                full_frame_quality_verified=False)


def build(library, raw, history_paths, checkpoint_roots, prior_records, output):
    output.mkdir(parents=True, exist_ok=True)
    histories = [read(p) for p in history_paths]
    old = {}
    for history in histories:
        for row in history['assets']:
            key = row['kind'], row['asset_id']
            if key not in old or row.get('identity_verified'):
                old[key] = row
    historical_trained = {c['scene'] for h in histories for c in h['checkpoints'] if c['step'] >= 30000}
    print('Loading official instance/scene index', flush=True)
    instances, instance_scenes, annotation_instances = official_index(raw)
    prior_counts = Counter()
    if prior_records and prior_records.is_file():
        with prior_records.open() as f:
            for line in f:
                row = json.loads(line)
                prior_counts[row['instance_token']] += 1
    catalogue_path = library/'manifests/asset_library_rigid.json'
    catalogue = read(catalogue_path)['assets']
    results = []
    for asset in catalogue:
        payload = library/asset['source_path']
        row = dict(kind='rigid', asset_id=asset['uid'], dataset=asset['dataset'],
                   category=asset['category'], asset_path=str(payload),
                   payload_present=payload.is_file(), source_revision=asset.get('canonical', {}).get('sha256'),
                   library_status=asset.get('status'), scene=None, instance_token=None,
                   identity_verified=False, planning_eligible=False, errors=[])
        if not nuscenes_source(asset):
            row['errors'].append('not_a_nuscenes_same_instance_asset')
        else:
            scene, token, errors, basis = rigid_identity(asset, old)
            errors += check_identity(scene, token, instances, instance_scenes)
            source = asset.get('provenance', {}).get('source', {})
            annotation = source.get('annotation_token') or source.get('annotation')
            if annotation and annotation_instances.get(annotation) != token:
                errors.append('annotation_identity_mismatch')
            row.update(scene=scene, instance_token=token, errors=errors,
                       identity_basis=basis, identity_verified=not errors,
                       heading_verified=asset.get('canonical', {}).get('heading_verified'),
                       source_view_count=len(asset.get('provenance', {}).get('real_images', [])),
                       prior_identity_reused='archived_verified_identity' in basis,
                       new_since_previous_inventory=('rigid', asset['uid']) not in old)
        if not payload.is_file():
            row['errors'].append('payload_missing')
        if asset.get('status') != 'keep':
            row['errors'].append('library_not_kept')
        row['planning_eligible'] = not row['errors']
        results.append(row)
    human_path = library/'human/library.json'
    human = read(human_path)
    for entry in human['assets']:
        metadata = library/'human'/entry['metadata']
        asset = read(metadata)
        aid = metadata.parent.name
        prior = old.get(('human', aid))
        scene, token = (prior.get('scene'), prior.get('instance_token')) if prior else (None, None)
        is_nusc = asset['id'].startswith('nuscenes_')
        errors = check_identity(scene, token, instances, instance_scenes) if is_nusc else ['not_a_nuscenes_same_instance_asset']
        if is_nusc and (not prior or not prior.get('identity_verified')):
            errors.append('no_verified_historical_binding')
        payload = metadata.parent/asset['payload']
        if not payload.is_file():
            errors.append('payload_missing')
        row = dict(kind='human', asset_id=aid, dataset='nuscenes' if is_nusc else 'waymo',
                   category='human', asset_path=str(payload), metadata=str(metadata),
                   payload_present=payload.is_file(), scene=scene, instance_token=token,
                   errors=errors, identity_verified=is_nusc and not check_identity(scene, token, instances, instance_scenes),
                   planning_eligible=not errors, prior_identity_reused=bool(prior and prior.get('identity_verified')),
                   new_since_previous_inventory=prior is None,
                   historical_trajectory_records=prior_counts[token], runtime_format=asset.get('format'),
                   generation_adapter_status='needs_baked_runtime_adapter_and_time_alignment',
                   duration_s=asset.get('duration_s'))
        results.append(row)
    print('Inspecting existing checkpoint paths/configs', flush=True)
    paths = set()
    for root in checkpoint_roots:
        paths.update(p.resolve() for p in root.glob('**/nerfstudio_models/step-*.ckpt') if p.is_file())
    for h in histories:
        paths.update(Path(c['path']).resolve() for c in h['checkpoints'] if Path(c['path']).is_file())
    checkpoints = [checkpoint_record(p) for p in sorted(paths)]
    by_scene = defaultdict(list)
    for c in checkpoints:
        if c.get('scene'):
            by_scene[c['scene']].append(c)
    scene_rows = []
    for scene in sorted({a['scene'] for a in results if a['scene']}):
        assets = [a for a in results if a['scene'] == scene]
        eligible = [a for a in assets if a['planning_eligible']]
        existing = by_scene[scene]
        candidates = [c for c in existing if c.get('current_adapter_candidate')]
        if not eligible:
            action = 'hold_no_verified_available_asset'
        elif candidates:
            action = 'evaluate_existing_full_frame_then_decide_finetune'
        elif existing:
            action = 'adapt_existing_checkpoint_or_retrain'
        elif scene in historical_trained:
            action = 'retrain_historical_weights_missing'
        else:
            action = 'train_new_scene'
        scene_rows.append(dict(scene=scene, rigid_assets=sum(a['kind']=='rigid' for a in eligible),
            human_assets=sum(a['kind']=='human' for a in eligible),
            unique_instances=len({a['instance_token'] for a in eligible}),
            unresolved_or_held_assets=len(assets)-len(eligible),
            previously_trained=scene in historical_trained,
            new_to_previous_training_inventory=scene not in historical_trained,
            automatic_queue_allowed=bool(eligible) and scene not in HISTORICAL_EXCLUSIONS,
            historical_exclusion=HISTORICAL_EXCLUSIONS.get(scene),
            existing_checkpoints=len(existing), current_adapter_candidates=len(candidates),
            proposed_action=action, full_frame_reuse_approved=False,
            existing_paths=[c['path'] for c in existing],
            candidate_paths=[c['path'] for c in candidates],
            asset_ids=[a['asset_id'] for a in eligible]))
    scoped = [s for s in scene_rows if s['rigid_assets']+s['human_assets']]
    queued = [s for s in scoped if s['automatic_queue_allowed']]
    summary = dict(rigid_catalogue_records=len(catalogue), human_library_records=len(human['assets']),
        rigid_sources=dict(Counter(a['dataset'] for a in catalogue)),
        human_sources=dict(Counter(a['dataset'] for a in results if a['kind']=='human')),
        planning_eligible_assets=dict(Counter(a['kind'] for a in results if a['planning_eligible'])),
        reused_verified_bindings=dict(Counter(a['kind'] for a in results if a.get('prior_identity_reused') and a['planning_eligible'])),
        errors=dict(Counter(e for a in results for e in set(a['errors']))),
        target_scenes=len(scoped), target_instances=len({a['instance_token'] for a in results if a['planning_eligible']}),
        automatic_queue_scenes=len(queued),
        historical_scene_exclusions={s['scene']:s['historical_exclusion'] for s in scoped if s['historical_exclusion']},
        automatic_queue_action_counts=dict(Counter(s['proposed_action'] for s in queued)),
        previous_training_scenes=len(historical_trained),
        new_to_previous_training_scenes=[s['scene'] for s in scoped if s['new_to_previous_training_inventory']],
        proposed_action_counts=dict(Counter(s['proposed_action'] for s in scoped)),
        full_frame_approved_scenes=0, checkpoint_files=len(checkpoints),
        unresolved_only_scenes=[s['scene'] for s in scene_rows if not s['unique_instances']],
        scope='Planning eligibility is official identity plus present current payload; rendering still needs ownership, source alignment, temporal support and final-image review.',
        training_started=False, generation_started=False,
        human_note='Current minimal human packages contain baked runtime arrays; reuse historical identity/trajectory records, adapt once-only interpolation without looping or extrapolation before generation.')
    evidence=dict(library=str(library), raw=str(raw), historical_inventories=[dict(path=str(p),sha256=sha(p)) for p in history_paths],
        rigid_catalogue_sha256=sha(catalogue_path), human_library_sha256=sha(human_path),
        checkpoint_roots=[str(p) for p in checkpoint_roots], prior_records=str(prior_records),
        identity_policy='Reuse consistent historical official bindings; revalidate token and scene against official metadata; conflicting claims are held.')
    value=dict(summary=summary, evidence=evidence, scenes=scene_rows, assets=results, checkpoints=checkpoints)
    (output/'inventory.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    columns=[k for k in scene_rows[0] if k not in ['existing_paths','candidate_paths','asset_ids']]
    with (output/'scenes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        writer.writerows({k:s[k] for k in columns} for s in scene_rows)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return value


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library',type=Path,required=True)
    p.add_argument('--raw',type=Path,required=True)
    p.add_argument('--history',type=Path,action='append',required=True)
    p.add_argument('--checkpoint-root',type=Path,action='append',required=True)
    p.add_argument('--prior-records',type=Path)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    build(a.library,a.raw,a.history,a.checkpoint_root,a.prior_records,a.output)
