"""Verify frozen insertion templates and bind them to explicit degraded checkpoints.

The prepare subcommand performs CPU-only source verification. The manifest
subcommand reuses complete groups and motion payloads, adapting only camera
coordinates when a verified new model uses a different training frame.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HANDOFF = ROOT.parent / 'dataset/new/records/degraded_splatad_handoff_20261201'
DEFAULT_WORK = ROOT / 'experiments/degraded_splatad_20261201'
CAMERAS = {'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
           'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def read_jsonl(path):
    with gzip.open(path, 'rt') if str(path).endswith('.gz') else Path(path).open() as handle:
        return [json.loads(line) for line in handle]


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with gzip.open(temporary, 'wt') as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
    temporary.replace(path)


def signature(rows):
    result = sorted((r['camera'], r['sample_data_token'], int(r['timestamp_us'])) for r in rows)
    if len(result) != 6 or {r[0] for r in result} != CAMERAS:
        raise ValueError('Expected exactly six distinct physical cameras')
    return result


def require(condition, message):
    if not condition:
        raise ValueError(message)


def immutable_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == data, 'Existing immutable file differs: ' + str(path))
    else:
        with path.open('xb') as handle:
            handle.write(data)


def verify_files(expected, workers):
    """Hash each resolved file once while checking every declared reference."""
    by_resolved = defaultdict(list)
    for path, digest in expected.items():
        p = Path(path)
        require(p.is_file(), 'Missing source file: ' + path)
        by_resolved[str(p.resolve())].append((path, digest))
    def check(item):
        resolved, refs = item
        digest = sha(resolved)
        for path, expected_digest in refs:
            require(expected_digest is None or digest == expected_digest, 'Source SHA mismatch: ' + path)
        return resolved, digest, Path(resolved).stat().st_size
    with ThreadPoolExecutor(max_workers=workers) as pool:
        checked = list(pool.map(check, by_resolved.items()))
    return {path: dict(sha256=digest, bytes=size) for path, digest, size in checked}


def prepare(args):
    h, out = args.handoff.resolve(), args.work.resolve() / 'template_preparation'
    snapshot = h / 'template_snapshot'
    checksums = json.loads((snapshot / 'checksums.json').read_text())
    for name, info in checksums.items():
        path = snapshot / name
        require(path.stat().st_size == info['bytes'] and sha(path) == info['sha256'],
                'Frozen snapshot changed: ' + name)
    print('Frozen snapshot checksums verified', flush=True)
    summary = json.loads((snapshot / 'snapshot_summary.json').read_text())
    templates = read_jsonl(snapshot / 'insertion_templates.jsonl.gz')
    windows = read_jsonl(snapshot / 'source_windows.jsonl.gz')
    sequences = read_jsonl(snapshot / 'source_sequences.jsonl.gz')
    require(len(templates) == 2925 and len(windows) == 1081 and len(sequences) == 744,
            'Frozen template/window counts changed')
    template_by_id = {t['source_group_id']: t for t in templates}
    require(len(template_by_id) == len(templates), 'Duplicate source_group_id')
    require(len({(t['scene'], tuple(signature(t['views']))) for t in templates}) == len(templates),
            'Duplicate six-camera signature; requires explicit variant support')
    window_by_id = {w['window_id']: w for w in windows}
    require({w['window_id'] for w in sequences} == {w['window_id'] for w in windows if w['length'] > 1},
            'Sequence subset differs from original windows')
    window_groups = []
    for w in windows:
        require(w['length'] == len(w['group_ids']) and 1 <= w['length'] <= 10, 'Bad original window length')
        bindings = None
        for index, group_id in enumerate(w['group_ids']):
            t = template_by_id[group_id]
            require(t['frozen_window'] == dict(window_id=w['window_id'], frame_index=index, length=w['length']),
                    'Original window order mismatch: ' + group_id)
            require(t['scene'] == w['scene'] and t['split'] == w['split'] and
                    set(t['instance_tokens']) == set(w['instance_tokens']), 'Window identity mismatch: ' + group_id)
            current = sorted((m['instance_token'], m['asset_id']) for m in t['members'])
            require(bindings is None or bindings == current, 'Asset binding changes within frozen window')
            bindings = current
            window_groups.append(group_id)
    require(len(window_groups) == 2793 and len(set(window_groups)) == 2793, 'Fresh window coverage mismatch')
    motions_path = h / 'motion_reuse_map.jsonl.gz'
    motion_summary = json.loads((h / 'motion_reuse_summary.json').read_text())
    require(sha(motions_path) == motion_summary['map_sha256'], 'Motion mapping changed')
    motions = {m['plan_sha256']: m for m in read_jsonl(motions_path)}
    plans_needed = {m['plan_sha256']: m for t in templates for m in t['members']}
    require(len(plans_needed) == 7734 and set(plans_needed) == set(motions), 'Plan/motion coverage mismatch')
    plans, plan_paths = {}, {}
    with tarfile.open(snapshot / 'source_plans.tar.gz') as archive:
        for digest, member in plans_needed.items():
            info = archive.getmember(member['frozen_plan_member'])
            require(info.isfile(), 'Frozen plan is not an ordinary archive file')
            data = archive.extractfile(info).read()
            require(hashlib.sha256(data).hexdigest() == digest, 'Archived plan checksum mismatch')
            destination = out / 'plans' / (digest + '.json')
            immutable_bytes(destination, data)
            plans[digest], plan_paths[digest] = json.loads(data), str(destination)
    print('7734 frozen plan bytes verified and materialized', flush=True)
    inventory = json.loads((h / 'checkpoint_inventory.json').read_text())
    runs = {(r['scene'], r['config_sha256']): r for r in inventory['model_runs']}
    cache_origins = {str(Path(c['native_capture_cache']).resolve()): c for c in inventory['capture_to_model_mapping']}
    # Exact cache identity recovers retained groups whose template cache field is null.
    cache_hashes = defaultdict(list)
    for cache_path, origin in cache_origins.items():
        cache_hashes[(origin['scene'], sha(cache_path))].append(origin)
    file_expectations, resolved_motions, asset_paths = {}, {}, {}
    for digest, member in plans_needed.items():
        plan, mapping = plans[digest], motions[digest]
        require(mapping['status'] == 'MATCHED', 'Unresolved original motion: ' + digest)
        match = mapping['matches'][mapping['preferred_match_index']]
        motion_path = Path(match['motion_manifest_path'])
        file_expectations[str(motion_path)] = member['motion_sha256']
        motion = json.loads(motion_path.read_text())
        require(motion['plan_sha256'] == digest and len(motion['rows']) == 6, 'Wrong original motion plan')
        require(plan['instance_token'] == member['instance_token'] and
                plan.get('asset_id') == member['asset_id'], 'Wrong original asset binding')
        rows_by_camera = {r['camera']: r for r in motion['rows']}
        require(set(rows_by_camera) == CAMERAS, 'Wrong motion camera coverage')
        for row in plan['rows']:
            motion_row = rows_by_camera[row['camera']]
            require(motion_row['timestamp_us'] == row['timestamp_us'] and
                    abs(motion_row['asset_frame'] - row['asset_frame']) < 1e-7, 'Motion exposure mismatch')
            p, d = motion_row['path'], motion_row['sha256']
            require(p not in file_expectations or file_expectations[p] == d, 'Payload SHA reference conflict')
            file_expectations[p] = d
        asset = Path(plan['asset'])
        require(asset.is_file(), 'Original asset path unavailable: ' + str(asset))
        asset_paths[str(asset)] = str(asset.resolve())
        resolved_motions[digest] = dict(plan=plan_paths[digest], motion=str(motion_path.parent),
            source_plan_sha256=digest, source_motion_sha256=member['motion_sha256'],
            source_plan_path=member['source_plan_path'], original_motion_plan_path=match['source_plan_path'])
    gt_paths = {}
    enriched, batches = [], defaultdict(list)
    retained = defaultdict(list)
    for t in templates:
        group_id, sig = t['source_group_id'], signature(t['views'])
        require(len(t['members']) >= 2 and set(t['instance_tokens']) == {m['instance_token'] for m in t['members']},
                'Wrong complete member set: ' + group_id)
        audit_path = Path(t['source_audit_path'])
        require(sha(audit_path) == t['source_audit_sha256'], 'Source audit changed: ' + group_id)
        audit = json.loads(audit_path.read_text())
        require(signature(audit['views']) == sig and set(audit['instance_tokens']) == set(t['instance_tokens']),
                'Source audit exposure/member mismatch: ' + group_id)
        identity = audit['recipe']['scene_identity']
        run = runs.get((t['scene'], identity['config_sha256']))
        require(run is not None, 'Model source outside known compatible runs: ' + group_id)
        origins = cache_hashes.get((t['scene'], identity['captures_sha256']), [])
        original_cache = t['native_capture_cache_reference_only']
        if original_cache is None:
            require(bool(origins), 'Cannot recover exact retained capture cache: ' + group_id)
            original_cache = origins[0]['native_capture_cache']
        origin = cache_origins[str(Path(original_cache).resolve())]
        require(origin['run_directory'] == run['run_directory'], 'Model run mismatch: ' + group_id)
        spec_ref = t['original_input_spec']
        if spec_ref is not None:
            require(isinstance(spec_ref, dict) and sha(spec_ref['path']) == spec_ref['sha256'],
                    'Original input_spec reference changed: ' + group_id)
        for view in t['views']:
            gt = view['source_files']['gt']
            require(gt['path'] not in gt_paths or gt_paths[gt['path']] == gt['sha256'], 'GT reference conflict')
            gt_paths[gt['path']] = gt['sha256']
        members = []
        for member in t['members']:
            plan = plans[member['plan_sha256']]
            require(signature(plan['rows']) == sig, 'Plan/template physical exposure mismatch: ' + group_id)
            members.append(dict(kind='rigid', temporary_motion=False,
                instance_token=member['instance_token'], asset_id=member['asset_id'],
                resolved_asset_path=asset_paths[plan['asset']], **resolved_motions[member['plan_sha256']]))
        row = dict(t)
        row.update(resolved_members=members, source_run_directory=run['run_directory'],
            source_checkpoint=run['referenced_checkpoint'], source_config=run['config'],
            source_config_sha256=run['config_sha256'], source_scene_identity=identity,
            resolved_source_capture_cache=original_cache)
        enriched.append(row)
        batches[(t['scene'], run['run_directory'])].append(group_id)
        if t['frozen_window'] is None:
            retained[(t['scene'], t['source_group_temporal']['segment_id'])].append(t)
    print('Template exposures, original windows, assets and model origins verified', flush=True)
    file_expectations.update(gt_paths)
    print(f'Hashing {len(gt_paths)} GT references and unique reused motion payloads', flush=True)
    verified_files = verify_files(file_expectations, args.hash_workers)
    for path in gt_paths:
        with Path(path).open('rb') as handle:
            header = handle.read(24)
        require(header[:8] == b'\x89PNG\r\n\x1a\n' and struct.unpack('>II', header[16:24]) == (1600, 900),
                'Wrong GT image geometry: ' + path)
    retained_rows = []
    for (scene, segment_id), members in retained.items():
        members.sort(key=lambda t: t['source_group_temporal']['frame_index'])
        retained_rows.append(dict(scene=scene, source_segment_id=segment_id,
            source_group_ids=[t['source_group_id'] for t in members],
            source_temporal=[t['source_group_temporal'] for t in members],
            relation='Original retained temporal records; do not reinterpret as fresh windows'))
    source_batches = [dict(scene=scene, source_run_directory=run, source_group_ids=ids,
                          templates=len(ids)) for (scene, run), ids in sorted(batches.items())]
    write_jsonl(out / 'templates.jsonl.gz', enriched)
    write_jsonl(out / 'windows.jsonl.gz', windows)
    write_jsonl(out / 'retained_temporal.jsonl.gz', retained_rows)
    write_json(out / 'source_batches.json', source_batches)
    write_json(out / 'asset_path_resolution.json', asset_paths)
    write_json(out / 'verified_files.json', verified_files)
    with sqlite3.connect(out / 'ledger.sqlite3') as db:
        db.execute('CREATE TABLE IF NOT EXISTS templates (source_group_id TEXT PRIMARY KEY, scene TEXT NOT NULL, '
                   'source_subset TEXT NOT NULL, source_run_directory TEXT NOT NULL, template_sha256 TEXT NOT NULL, '
                   'status TEXT NOT NULL DEFAULT \'pending_checkpoint\')')
        db.execute('CREATE TABLE IF NOT EXISTS stage_results (stage_id TEXT NOT NULL, source_group_id TEXT NOT NULL, '
                   'checkpoint_sha256 TEXT, render_recipe_sha256 TEXT, status TEXT NOT NULL, output_path TEXT, '
                   'reason TEXT, updated_utc TEXT, PRIMARY KEY (stage_id, source_group_id))')
        for t in enriched:
            digest = canonical(t)
            old = db.execute('SELECT template_sha256 FROM templates WHERE source_group_id=?', (t['source_group_id'],)).fetchone()
            require(old is None or old[0] == digest, 'Prepared template identity changed on resume')
            db.execute('INSERT OR IGNORE INTO templates VALUES (?,?,?,?,?,?)',
                       (t['source_group_id'], t['scene'], t['source_subset'], t['source_run_directory'], digest, 'pending_checkpoint'))
            for stage in args.stage_id:
                db.execute('INSERT OR IGNORE INTO stage_results (stage_id,source_group_id,status) VALUES (?,?,?)',
                           (stage, t['source_group_id'], 'pending_checkpoint'))
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), status='cpu_source_verification_passed',
        source_version=summary['source_root'], template_count=len(templates), unique_plans=len(plans),
        fresh_windows=len(windows), fresh_sequences=len(sequences), fresh_single_frame_windows=sum(w['length'] == 1 for w in windows),
        source_subset_counts=dict(Counter(t['source_subset'] for t in templates)),
        retained_original_segments=len(retained_rows), scene_model_batches=len(source_batches),
        six_view_signatures_unique=True, gt_references_sha256_verified=len(gt_paths),
        unique_source_exposure_ids=len({v['source_exposure_id'] for t in templates for v in t['views']}),
        verified_unique_resolved_files=len(verified_files), verified_source_bytes=sum(v['bytes'] for v in verified_files.values()),
        asset_reference_count=len(asset_paths), all_asset_paths_accessible=True,
        payload_sha256_recomputed=True, gpu_or_training_started=False, generated_groups=0,
        inputs={str(snapshot / 'checksums.json'): sha(snapshot / 'checksums.json'), str(motions_path): sha(motions_path)},
        prepared_templates_sha256=sha(out / 'templates.jsonl.gz'))
    write_json(out / 'verification_report.json', report)
    print(json.dumps(report, indent=2), flush=True)


def manifest(args):
    """Make a renderer manifest without changing physical poses or source files."""
    sys.path.insert(0, str(args.source.resolve()))
    import numpy as np
    import torch
    torch.set_num_threads(4)
    prepared = args.work.resolve() / 'template_preparation'
    templates = read_jsonl(prepared / 'templates.jsonl.gz')
    selected = [t for t in templates if t['scene'] == args.scene]
    if args.source_group_id:
        wanted = set(args.source_group_id)
        selected = [t for t in selected if t['source_group_id'] in wanted]
        require({t['source_group_id'] for t in selected} == wanted, 'Unknown requested source group')
    if args.window_id:
        selected = [t for t in selected if t['frozen_window'] and t['frozen_window']['window_id'] == args.window_id]
    require(bool(selected), 'No templates selected')
    require(len({t['source_run_directory'] for t in selected}) == 1, 'Mixed original model runs')
    checkpoint, captures = args.checkpoint.resolve(), args.captures.resolve()
    config = checkpoint.parent.parent / 'config.yml'
    checkpoint_hash = sha(checkpoint)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    require(int(saved['step']) == args.expected_step and 0 < args.expected_step < 30000,
            'Checkpoint is not the requested genuine intermediate step')
    del saved
    cache = torch.load(captures, map_location='cpu', weights_only=False)
    meta = cache['result']
    recorded_checkpoint = Path(meta['checkpoint'])
    if not recorded_checkpoint.is_absolute():
        recorded_checkpoint = ROOT / recorded_checkpoint
    require(recorded_checkpoint.resolve() == checkpoint and int(meta['step']) == args.expected_step,
            'Cache belongs to another checkpoint')
    require(meta['scene'] == args.scene, 'Wrong cache scene')
    checkpoint_info = dict(path=str(checkpoint), sha256=checkpoint_hash, step=args.expected_step,
                           config_path=str(config), config_sha256=sha(config))
    cache_by_name = defaultdict(list)
    for i, path in enumerate(cache['images']):
        cache_by_name[Path(path).name].append(i)
    old_caches = {}
    bundles = []
    derivatives = args.work.resolve() / 'derived_plans' / args.stage_id / checkpoint_hash
    for t in selected:
        original_path = t['resolved_source_capture_cache']
        if original_path not in old_caches:
            old_caches[original_path] = torch.load(original_path, map_location='cpu', weights_only=False)
        original = old_caches[original_path]
        require([a['instance_token'] for a in original['result']['actors']] == [a['instance_token'] for a in meta['actors']],
                'Actor registration/order changed; requires explicit model compatibility review')
        world_to_new = np.asarray(meta['train_from_world'])
        old_to_world = np.linalg.inv(np.asarray(original['result']['train_from_world']))
        coordinate_change = world_to_new @ old_to_world
        members = []
        for source in t['resolved_members']:
            plan = json.loads(Path(source['plan']).read_text())
            adapted = json.loads(json.dumps(plan))
            changed = False
            for row in adapted['rows']:
                physical = cache['rows'][row['sample_data_token']]
                require(physical['channel'] == row['camera'] and physical['timestamp'] == row['timestamp_us'],
                        'New cache physical exposure mismatch')
                require(cache['capture_groups'][plan['capture_group_key']][row['camera']] == row['sample_data_token'],
                        'New cache capture grouping changed')
                indexes = cache_by_name[Path(row['source']).name]
                require(len(indexes) == 1, 'Missing or ambiguous physical camera in cache')
                camera = cache['cameras'][indexes[0]:indexes[0]+1]
                matrix = camera.camera_to_worlds.cpu().numpy()
                intrinsics = camera.get_intrinsics_matrices().cpu().numpy()
                np.testing.assert_allclose(intrinsics, row['K'], atol=1e-4, rtol=0)
                homogeneous = np.eye(4)
                homogeneous[:3] = np.asarray(row['model_camera_to_world'])[0]
                expected = (coordinate_change @ homogeneous)[:3][None]
                np.testing.assert_allclose(matrix, expected, atol=2e-4, rtol=0)
                if not np.allclose(matrix, row['model_camera_to_world'], atol=1e-5, rtol=0):
                    row['model_camera_to_world'] = matrix.tolist()
                    changed = True
            member = dict(source)
            if changed:
                data = (json.dumps(adapted, indent=2) + '\n').encode()
                digest = hashlib.sha256(data).hexdigest()
                plan_path = derivatives / (digest + '.json')
                immutable_bytes(plan_path, data)
                motion = json.loads((Path(source['motion']) / 'manifest.json').read_text())
                motion['plan_sha256'] = digest
                motion['source_plan_sha256'] = source['source_plan_sha256']
                motion['source_motion_sha256'] = source['source_motion_sha256']
                motion_dir = derivatives / (digest + '_motion')
                immutable_bytes(motion_dir / 'manifest.json', (json.dumps(motion, indent=2) + '\n').encode())
                member.update(plan=str(plan_path), motion=str(motion_dir),
                    derived_plan_sha256=digest, derived_motion_sha256=sha(motion_dir / 'manifest.json'))
            members.append(member)
        fw, temporal = t['frozen_window'], t['source_group_temporal']
        bundles.append(dict(source_group_id=t['source_group_id'], source_subset=t['source_subset'],
            source_window_id=fw['window_id'] if fw else temporal['segment_id'],
            source_window_order=fw['frame_index'] if fw else temporal['frame_index'],
            source_group_temporal=temporal, frozen_window=fw, members=members,
            source_views=t['views'], requested_subsets=[t['instance_tokens']],
            source_capture_cache=original_path, source_scene_identity=t['source_scene_identity']))
    spec = dict(degraded_contract_version=1, scene=args.scene, split=selected[0]['split'],
        stage_id=args.stage_id, source_version=selected[0]['source_version'],
        checkpoint=checkpoint_info, captures=str(captures), captures_sha256=sha(captures), raw=str(args.raw.resolve()),
        combination_policy='all_eligible_once', independent_capture_contracts=True,
        source_run_directory=selected[0]['source_run_directory'], source_checkpoint=selected[0]['source_checkpoint'],
        source_config_sha256=selected[0]['source_config_sha256'], bundles=bundles,
        source_template_preparation_sha256=sha(prepared / 'templates.jsonl.gz'))
    output = args.output.resolve() if args.output else args.work.resolve() / 'manifests' / args.stage_id / args.scene / (canonical(spec) + '.json')
    immutable_bytes(output, (json.dumps(spec, indent=2) + '\n').encode())
    with sqlite3.connect(prepared / 'ledger.sqlite3') as db:
        for t in selected:
            previous = db.execute('SELECT checkpoint_sha256,status FROM stage_results WHERE stage_id=? AND source_group_id=?',
                                  (args.stage_id, t['source_group_id'])).fetchone()
            require(previous is None or previous[0] in (None, checkpoint_hash), 'Stage identity already bound to another checkpoint')
            db.execute('INSERT INTO stage_results (stage_id,source_group_id,checkpoint_sha256,status,updated_utc) '
                       'VALUES (?,?,?,?,?) ON CONFLICT(stage_id,source_group_id) DO UPDATE SET '
                       'checkpoint_sha256=excluded.checkpoint_sha256,status=CASE WHEN stage_results.status=\'pending_checkpoint\' '
                       'THEN \'ready\' ELSE stage_results.status END,updated_utc=excluded.updated_utc',
                       (args.stage_id, t['source_group_id'], checkpoint_hash, 'ready', datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(manifest=str(output), manifest_sha256=sha(output), templates=len(selected), checkpoint=checkpoint_info), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--handoff', type=Path, default=DEFAULT_HANDOFF)
    p.add_argument('--work', type=Path, default=DEFAULT_WORK)
    p.add_argument('--hash-workers', type=int, default=6)
    p.add_argument('--stage-id', action='append', default=[])
    p.set_defaults(func=prepare)
    p = sub.add_parser('manifest')
    p.add_argument('--work', type=Path, default=DEFAULT_WORK)
    p.add_argument('--scene', required=True)
    p.add_argument('--stage-id', required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--expected-step', type=int, required=True)
    p.add_argument('--captures', type=Path, required=True)
    p.add_argument('--source', type=Path, default=ROOT / 'experiments/full_frame_20261124/source')
    p.add_argument('--raw', type=Path, default=Path('/mnt/public_data/nuScenes'))
    p.add_argument('--source-group-id', action='append')
    p.add_argument('--window-id')
    p.add_argument('--output', type=Path)
    p.set_defaults(func=manifest)
    args = parser.parse_args()
    args.func(args)


if __name__ == '__main__':
    main()
