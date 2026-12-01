"""Validate and publish checkpoint variants against the frozen source templates.

This publisher only writes below dataset/degraded. Source PNGs, templates, plans,
and motions remain immutable; shared images are hardlinked, never rewritten.
"""
import argparse
from collections import Counter, defaultdict
import errno
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT.parent/'dataset/new/records/degraded_splatad_handoff_20261201'
DATASET = ROOT.parent/'dataset/degraded'
CAMERAS = {'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
           'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'}
ROLES = {'input': 'input', 'target': 'target', 'gt': 'gt', 'alpha': 'mask'}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def jsonl(path, values):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        for value in values:
            f.write(json.dumps(value, ensure_ascii=False) + '\n')
    tmp.replace(path)


def templates(handoff):
    with gzip.open(handoff/'template_snapshot/insertion_templates.jsonl.gz', 'rt') as f:
        return {r['source_group_id']: r for r in map(json.loads, f)}


def exposure_signature(rows):
    return sorted((v['camera'], v['sample_data_token'], v['timestamp_us']) for v in rows)


class Verifier:
    def __init__(self):
        self.checked = set()

    def check(self, path, digest, image=False):
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError('Expected regular file: ' + str(path))
        st = path.stat()
        key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, digest, image)
        if key in self.checked:
            return
        if sha(path) != digest:
            raise ValueError('SHA256 mismatch: ' + str(path))
        if image:
            from PIL import Image
            with Image.open(path) as im:
                if im.size != (1600, 900):
                    raise ValueError('Expected full 1600x900 image: ' + str(path))
                im.verify()
        after = path.stat()
        if (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != (
                after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError('File changed during verification: ' + str(path))
        self.checked.add(key)


def link(source, dest, digest, verifier):
    verifier.check(source, digest, image=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        try:
            os.link(source, dest)
        except OSError as error:
            if error.errno not in (errno.EMLINK, errno.EXDEV):
                raise
            with open(source, 'rb') as src, dest.open('xb') as dst:
                shutil.copyfileobj(src, dst)
    verifier.check(dest, digest, image=True)


def validate_identity(template, audit):
    if template['scene'] != audit['scene'] or template['split'] != audit['split']:
        raise ValueError('Scene/split changed')
    if (len(audit['views']) != 6 or {v['camera'] for v in audit['views']} != CAMERAS
            or exposure_signature(template['views']) != exposure_signature(audit['views'])):
        raise ValueError('Frozen six-camera exposure membership changed')
    if sorted(template['instance_tokens']) != sorted(audit['instance_tokens']):
        raise ValueError('Frozen complete object combination changed')
    if sorted(audit['recipe']['members']) != sorted(template['instance_tokens']):
        raise ValueError('Recipe membership differs from frozen source')
    # Derived coordinate plans are allowed only with an explicit original link.
    for member in template['members']:
        actual = audit['recipe']['members'][member['instance_token']]
        if actual.get('source_plan_sha256', actual['plan_sha256']) != member['plan_sha256']:
            raise ValueError('Source plan identity changed')
        if actual.get('source_motion_sha256', actual['motion_sha256']) != member['motion_sha256']:
            raise ValueError('Source motion identity changed')
    if audit.get('signal', {}).get('disposition') != 'keep':
        raise ValueError('Complete capture is held by visibility policy')


def save_group(template, audit_path, version, stage_id, checkpoint, verifier):
    audit = read(audit_path)
    validate_identity(template, audit)
    identity = audit['recipe']['scene_identity']
    for key in ('checkpoint_sha256', 'config_sha256'):
        if identity[key] != checkpoint[key]:
            raise ValueError('Audit/checkpoint fingerprint mismatch')
    if checkpoint['step'] >= 30000 or checkpoint['step'] <= 0:
        raise ValueError('Expected an actual intermediate training checkpoint')
    if audit['recipe'].get('source_group_id', audit.get('source_group_id')) != template['source_group_id']:
        raise ValueError('Missing or different source_group_id')
    recipe_sha = canonical(identity)
    group_id = canonical(dict(source_group_id=template['source_group_id'],
                              checkpoint_sha256=checkpoint['checkpoint_sha256'],
                              render_recipe_sha256=recipe_sha))
    old = version/'metadata/group_records'/(group_id+'.json')
    source_views = {v['camera']: v for v in template['views']}
    views = []
    for view in audit['views']:
        if view['restoration_max_error'] != 0 or sorted(view['instance_tokens']) != sorted(template['instance_tokens']):
            raise ValueError('Restoration or per-camera member contract failed')
        src = source_views[view['camera']]
        pair_id = canonical(dict(source_exposure_id=src['source_exposure_id'],
                                 checkpoint_sha256=checkpoint['checkpoint_sha256'],
                                 render_recipe_sha256=recipe_sha))[:32]
        files = {}
        for role, entry in view['files'].items():
            if Path(entry['path']).name != entry['path']:
                raise ValueError('Image path escapes rendered group')
            image_path = audit_path.parent/entry['path']
            verifier.check(image_path, entry['sha256'], image=True)
            if role == 'gt':
                original = src['source_files']['gt']
                verifier.check(original['path'], original['sha256'], image=True)
                if original['sha256'] != entry['sha256']:
                    raise ValueError('GT PNG differs from original published exposure')
                image_path = Path(original['path'])
            if role in ROLES:
                rel = f"{template['split']}/{ROLES[role]}/{pair_id}.png"
            else:
                rel = f'metadata/masks/{group_id}/{entry["path"]}'
            link(image_path, version/rel, entry['sha256'], verifier)
            files[ROLES.get(role, role)] = dict(path=rel, sha256=entry['sha256'])
        if not set(ROLES.values()) <= files.keys():
            raise ValueError('Missing input, target, gt or recomputed mask')
        # Check stored PNGs outside the union of removal and insertion support.
        # Imperfect scene reconstruction is deliberately retained there.
        if 'edit_envelope' not in view['files']:
            raise ValueError('Local editing envelope evidence is missing')
        import numpy as np
        from PIL import Image
        def pixels(role):
            with Image.open(audit_path.parent/view['files'][role]['path']) as im:
                return np.asarray(im)
        outside = (pixels('edit_envelope') == 0) & (pixels('alpha') == 0)
        difference = np.abs(pixels('input').astype(np.int16) - pixels('target').astype(np.int16))
        # Sub-byte floating alpha can round to zero; allow one quantization unit.
        max_error = int(difference[outside].max(initial=0))
        if max_error > 1:
            raise ValueError('Rendered input changed outside edit support')
        views.append(dict(camera=view['camera'], sample_data_token=view['sample_data_token'],
                          timestamp_us=view['timestamp_us'], source_exposure_id=src['source_exposure_id'],
                          variant_pair_id=pair_id, files=files,
                          object_visibility=view.get('object_visibility', []),
                          outside_edit_support_png_max_error=max_error))
    record = dict(stage_id=stage_id, variant_group_id=group_id,
                  source_group_id=template['source_group_id'], source_version=template['source_version'],
                  source_subset=template['source_subset'], scene=template['scene'], split=template['split'],
                  frozen_window=template.get('frozen_window'),
                  source_group_temporal=template.get('source_group_temporal'),
                  instance_tokens=template['instance_tokens'], members=template['members'],
                  checkpoint=checkpoint, render_recipe_sha256=recipe_sha, render_identity=identity,
                  source_audit=dict(path=str(audit_path), sha256=sha(audit_path)), views=views,
                  checks=dict(six_cameras=True, frozen_members=True, source_gt_exact=True,
                              full_frame_1600x900=True, recomputed_masks=True), state='saved')
    if old.exists() and read(old) != record:
        raise ValueError('Variant group already exists with different evidence')
    write(old, record)
    return record


def coverage(version, source_templates, stage_id):
    groups = [read(p) for p in sorted((version/'metadata/group_records').glob('*.json'))]
    saved = {g['source_group_id']: g for g in groups}
    if len(saved) != len(groups):
        raise ValueError('Two checkpoints/recipes for one source in a single stage')
    holds = {r['source_group_id']: r for p in (version/'metadata/held').glob('*.json') for r in [read(p)]}
    pairs = {}
    for g in groups:
        for v in g['views']:
            row = dict(stage_id=stage_id, scene=g['scene'], split=g['split'],
                       checkpoint=g['checkpoint'], render_recipe_sha256=g['render_recipe_sha256'], **v)
            key = row['variant_pair_id']
            if key in pairs and pairs[key] != row:
                raise ValueError('Repeated source exposure rendered inconsistently')
            pairs[key] = row
    windows = defaultdict(list)
    historical = defaultdict(list)
    for t in source_templates.values():
        if t.get('frozen_window'):
            windows[t['frozen_window']['window_id']].append(t)
        elif t.get('source_group_temporal'):
            historical[t['source_group_temporal']['segment_id']].append(t)
    sequences = []
    for wid, ts in sorted(windows.items()):
        ts.sort(key=lambda t: t['frozen_window']['frame_index'])
        expected = ts[0]['frozen_window']['length']
        if len(ts) != expected or [t['frozen_window']['frame_index'] for t in ts] != list(range(expected)):
            raise ValueError('Frozen source window is incomplete')
        generated = [saved[t['source_group_id']] for t in ts if t['source_group_id'] in saved]
        checkpoint_shas = {g['checkpoint']['checkpoint_sha256'] for g in generated}
        if len(checkpoint_shas) > 1:
            raise ValueError('Sequence switches checkpoint')
        sequences.append(dict(source_window_id=wid, length=expected,
                              source_group_ids=[t['source_group_id'] for t in ts],
                              variant_group_ids=[saved[t['source_group_id']]['variant_group_id']
                                                 if t['source_group_id'] in saved else None for t in ts],
                              complete=len(generated) == expected,
                              checkpoint_sha256=next(iter(checkpoint_shas), None)))
    statuses = []
    for gid, t in source_templates.items():
        state = 'saved' if gid in saved else 'held' if gid in holds else 'pending'
        statuses.append(dict(source_group_id=gid, scene=t['scene'], source_subset=t['source_subset'],
                             state=state, reason=holds.get(gid, {}).get('reason') if state == 'held' else None))
    report = dict(stage_id=stage_id, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  templates=len(source_templates), counts=dict(Counter(r['state'] for r in statuses)),
                  saved_groups=len(groups), unique_pairs=len(pairs), six_camera_rows=len(groups)*6,
                  saved_by_source_subset=dict(Counter(g['source_subset'] for g in groups)),
                  saved_by_scene=dict(Counter(g['scene'] for g in groups)),
                  saved_member_count_distribution=dict(Counter(len(g['instance_tokens']) for g in groups)),
                  fresh_multiframe_sequences=sum(s['length'] > 1 for s in sequences),
                  complete_fresh_multiframe_sequences=sum(s['length'] > 1 and s['complete'] for s in sequences),
                  fresh_single_windows=sum(s['length'] == 1 for s in sequences),
                  complete_single_windows=sum(s['length'] == 1 and s['complete'] for s in sequences),
                  retained_historical_temporal_segments=len(historical),
                  generated_images_verified=True, all_templates_saved=len(saved) == len(source_templates))
    jsonl(version/'metadata/groups.jsonl', groups)
    jsonl(version/'metadata/exposures.jsonl', list(pairs.values()))
    jsonl(version/'metadata/windows.jsonl', sequences)
    jsonl(version/'metadata/ledger.jsonl', statuses)
    write(version/'metadata/coverage.json', report)
    return report


def publish(manifest_path, render, stage_root, handoff=HANDOFF):
    stage_root = Path(stage_root).resolve()
    if not stage_root.is_relative_to(DATASET.resolve()) or stage_root == DATASET.resolve():
        raise ValueError('Stage output must be a child of dataset/degraded')
    stage_root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(stage_root).free < 5 * 2**30:
        raise RuntimeError('Disk reserve below 5 GiB')
    manifest, render = read(manifest_path), Path(render).resolve()
    source_templates = templates(Path(handoff))
    # The renderer records selected checkpoint provenance in its recipe identity.
    metadata = read(render/'recipe.json')
    checkpoint_path = Path(manifest['checkpoint'])
    config_path = checkpoint_path.parent.parent/'config.yml'
    import torch
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    checkpoint = dict(path=str(checkpoint_path), step=int(saved['step']),
                      checkpoint_sha256=sha(checkpoint_path), config_path=str(config_path),
                      config_sha256=sha(config_path), source_run=str(checkpoint_path.parent.parent))
    del saved
    for key in ('checkpoint_sha256', 'config_sha256'):
        if metadata[key] != checkpoint[key]:
            raise ValueError('Render recipe fingerprint changed')
    version = stage_root/'versions/replay_v1'
    (version/'metadata/group_records').mkdir(parents=True, exist_ok=True)
    (version/'metadata/held').mkdir(parents=True, exist_ok=True)
    verifier = Verifier()
    with (stage_root/'.save.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX)
        # A new scene may have a distinct checkpoint, but one stage has one code recipe.
        stage_config = dict(stage_id=stage_root.name, source_version=next(iter(source_templates.values()))['source_version'],
                            code_sha256=metadata['code_sha256'], local_edit_envelope=metadata['local_edit_envelope'])
        config_file = version/'metadata/stage.json'
        if config_file.exists() and read(config_file) != stage_config:
            raise ValueError('Code/recipe changed; use a new stage directory')
        write(config_file, stage_config)
        expected = {b['source_group_id'] for b in manifest['bundles']}
        seen = set()
        for path in sorted((render/'groups').glob('*/audit.json')):
            audit = read(path)
            gid = audit.get('source_group_id', audit['recipe'].get('source_group_id'))
            if gid not in expected or gid in seen:
                raise ValueError('Unexpected or duplicate source group')
            seen.add(gid)
            try:
                save_group(source_templates[gid], path, version, stage_root.name, checkpoint, verifier)
            except (ValueError, OSError, KeyError) as error:
                write(version/'metadata/held'/(gid+'.json'), dict(source_group_id=gid, checkpoint=checkpoint,
                      state='held', reason=f'{type(error).__name__}: {error}', audit_path=str(path)))
        # Explicitly account for missing groups, preserving renderer evidence.
        for gid in expected - seen:
            write(version/'metadata/held'/(gid+'.json'), dict(source_group_id=gid, checkpoint=checkpoint,
                  state='held', reason='renderer_did_not_produce_accepted_complete_group', render=str(render)))
        report = coverage(version, source_templates, stage_root.name)
        current = stage_root/'current'
        if current.exists() or current.is_symlink():
            if not current.is_symlink() or current.resolve() != version.resolve():
                raise ValueError('Refuse to replace unrelated current')
        else:
            current.symlink_to('versions/replay_v1', target_is_directory=True)
        write(render/'save_receipt.json', dict(stage_root=str(stage_root), version=str(version),
                    manifest_path=str(Path(manifest_path).resolve()), manifest_sha256=sha(manifest_path),
                    expected_groups=len(expected), audited_groups=len(seen), coverage=report))
        return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--render', type=Path, required=True)
    p.add_argument('--stage-root', type=Path, required=True)
    p.add_argument('--handoff', type=Path, default=HANDOFF)
    a = p.parse_args()
    print(json.dumps(publish(a.manifest, a.render, a.stage_root, a.handoff), indent=2))
