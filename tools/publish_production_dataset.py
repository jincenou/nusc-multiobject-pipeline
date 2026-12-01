"""Publish a frozen, audited production snapshot under a final-input review policy.

New generation may continue concurrently: only snapshot-bound groups enter this
version. Visual sampling is explicitly distinguished from per-image certification.
"""
import argparse
import errno
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from capture_groups import CAMERAS
from tools.index_object_visibility import build as build_visibility
from tools import insertion_signal_policy
from tools.retired_group import retirement
from tools.scene_exclusions import excluded_scenes as global_scene_exclusions

VALID_STATUSES = {'hold_off_object_removal', 'hold_off_object_insertion',
                  'locality_pass_only_pending_other_reviews', 'final_input_evidence_pass_pending_visual_review'}
ROLES = {'input': 'input', 'target': 'target', 'gt': 'gt', 'alpha': 'mask'}
# Reuse only image bytes already verified in this publisher process. Dataset
# images are immutable hardlinks; every lookup still binds inode/size/mtime and
# the expected SHA256. New or changed files are always read in full.
_VERIFIED_IMAGE_INODES = {}

def link_image(source, destination):
    """Copy only when an otherwise reusable inode reaches its hardlink limit."""
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno != errno.EMLINK:
            raise
        # Caller verifies the destination SHA256 before accepting it.
        with open(source, 'rb') as src, open(destination, 'xb') as dst:
            shutil.copyfileobj(src, dst)


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class FileVerifier:
    """Read a shared image inode once, invalidating on size/mtime changes."""
    def __init__(self):
        self.cache = {}
        self.hash_reads = 0
        self.image_cache_hits = 0

    def check(self, path, expected):
        path = Path(path)
        if path.is_symlink() or not path.is_file():
            raise ValueError('Expected regular file: ' + str(path))
        st = path.stat()
        key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
        cache = _VERIFIED_IMAGE_INODES if path.suffix.lower()=='.png' else self.cache
        actual = cache.get(key)
        if actual is None:
            actual = digest(path)
            self.hash_reads += 1
            after = path.stat()
            if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != key:
                raise ValueError('File changed while hashing: ' + str(path))
            cache[key] = actual
        elif path.suffix.lower()=='.png':
            self.image_cache_hits += 1
        if actual != expected:
            raise ValueError('Hash mismatch: ' + str(path))


def validate_group(audit, evidence, official):
    if evidence['status'] not in VALID_STATUSES:
        raise ValueError('Invalid or unknown evidence status')
    if audit['split'] not in ('train', 'val') or audit['scene'] not in official[audit['split']]:
        raise ValueError('Incorrect official scene split')
    views = audit['views']
    if len(views) != 6 or {v['camera'] for v in views} != set(CAMERAS):
        raise ValueError('Incomplete six-camera group')
    if len({v['sample_data_token'] for v in views}) != 6:
        raise ValueError('Repeated physical exposure')
    tokens = sorted(audit['instance_tokens'])
    if not tokens or len(tokens) != len(set(tokens)):
        raise ValueError('Invalid instance selection')
    signature = sorted([v['camera'], v['sample_data_token'], v['timestamp_us']] for v in views)
    checked = sorted([v['camera'], v['sample_data_token'], v['timestamp_us']] for v in evidence['views'])
    if signature != checked or signature != sorted(audit['recipe']['exposures']):
        raise ValueError('Exposure evidence mismatch')
    if audit['recipe']['scene'] != audit['scene'] or sorted(audit['recipe']['members']) != tokens:
        raise ValueError('Recipe identity mismatch')
    for v in views:
        if sorted(v['instance_tokens']) != tokens or v['restoration_max_error'] != 0:
            raise ValueError('Selection/restoration mismatch')
        for role in ROLES:
            name = v['files'][role]['path']
            if Path(name).name != name:
                raise ValueError('Image path escapes group')


def exposure_key(audit, view):
    # One physical exposure and instance subset, independent of capture-group reuse.
    return ':'.join([audit['scene'], view['sample_data_token'], ','.join(sorted(audit['instance_tokens']))])


def add_unique(unique, key, value):
    if key in unique and unique[key] != value:
        raise ValueError('Conflicting repeated exposure: ' + key)
    unique[key] = value


def link_auxiliary_masks(audit, directory, staging, group_id, verify):
    """Keep renderer mask meanings and paths inspectable after export."""
    exported = {}
    for view in audit['views']:
        entries = {}
        for role, entry in view['files'].items():
            if role in ROLES or role == 'removed':
                continue
            if Path(entry['path']).name != entry['path']:
                raise ValueError('Auxiliary mask path escapes group')
            source = directory / entry['path']
            verify.check(source, entry['sha256'])
            relative = f"metadata/masks/{group_id}/{entry['path']}"
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                link_image(source, destination)
            verify.check(destination, entry['sha256'])
            entries[role] = dict(path=relative, sha256=entry['sha256'])
        exported[view['camera']] = entries
    return exported


def validate_retained_clip_contract(accepted, config, verify):
    """Optional rebuilt-dataset contract; legacy snapshots remain unchanged.

    Publication must match the reviewed global physical-instance allocation.
    Never turn a reviewed clip into an unrecorded shorter subset by silently
    dropping one of its groups at publication time.
    """
    link = config.get('retained_times_ledger')
    if link is None:
        return None
    from tools.source_screening_state import validate_plan, capture_identity
    verify.check(link['path'], link['sha256'])
    ledger = read(link['path'])
    result = validate_plan(ledger['clips'])
    if (result['counts'] != ledger['counts'] or
            result['captures'] != ledger['captures'] or
            result['identity_aliases_sha256'] != ledger['identity_aliases_sha256']):
        raise ValueError('Retained ledger identity/count evidence changed')
    expected = {capture_identity(frame): frame for clip in ledger['clips'] for frame in clip['captures']}
    used = set()
    for _, _, audit, _ in accepted:
        frame = dict(scene=audit['scene'], exposures=audit['views'])
        key = capture_identity(frame)
        if key not in expected or key in used:
            raise ValueError('Published capture is unallocated or duplicated')
        selected = expected[key]
        signature = lambda rows: sorted((r['camera'], r['sample_data_token'], r['timestamp_us']) for r in rows)
        if (signature(audit['views']) != signature(selected['exposures']) or
                set(audit['instance_tokens']) != set(selected['eligible_instances'])):
            raise ValueError('Published exposures/members differ from reviewed retained clip')
        used.add(key)
    for clip in ledger['clips']:
        captures = {capture_identity(frame) for frame in clip['captures']}
        if captures & used and not captures <= used:
            raise ValueError('Publication would silently drop part of a retained clip')
    return dict(path=link['path'], sha256=link['sha256'],
                published_clip_ids=[c['clip_id'] for c in ledger['clips']
                    if any(capture_identity(f) in used for f in c['captures'])],
                published_captures=len(used), physical_instance_counts=result['counts'])


def save_without_new_visual_review(config, policy, scene_record):
    """Honor explicit completed-output saving; retain all integrity checks."""
    if scene_record.get('decision') != 'save_completed_without_new_visual_review':
        return False
    if (config.get('completed_output_mode') != 'save_without_per_clip_visual_review'
            or policy.get('visual_review_required') is not False):
        raise ValueError('Automatic saving requires the explicit completed-output policy')
    return True


def publish(run, audit_root, review_path, output, official):
    run, audit_root, review_path, output = map(Path, (run, audit_root, review_path, output))
    snapshot = read(audit_root / 'snapshot.json')
    state = read(audit_root / 'status.json')
    review = read(review_path)
    config = read(run / 'control/config.json')
    scene_holds = set(config.get('excluded_scenes', [])) | set(review['scene_exclusions']) | set(global_scene_exclusions())
    policy_path = run / 'control/final_input_quality_policy.json'
    if state['state'] not in ('completed', 'completed_with_audit_failures'):
        raise ValueError('Full snapshot audit is still running')
    if str(run.resolve()) != snapshot['root']:
        raise ValueError('Wrong production root')
    verify = FileVerifier()
    verify.check(audit_root / 'snapshot.json', review['snapshot_sha256'])
    verify.check(policy_path, review['policy_sha256'])
    output_policy = read(policy_path)
    verify.check(review_path.parent / 'selection.json', review['selection_sha256'])
    selection = read(review_path.parent / 'selection.json')['rows']
    reviewed = {r['scene']: r for r in review['scenes']}
    tasks = {t['scene']: t for t in snapshot['tasks']}
    if len(reviewed) != len(review['scenes']) or set(tasks) != set(reviewed):
        raise ValueError('Incomplete or duplicate scene visual reviews')
    for scene, row in reviewed.items():
        if scene in scene_holds:
            continue
        if save_without_new_visual_review(config, output_policy, row):
            continue
        verify.check(review_path.parent / row['sheet'], row['sheet_sha256'])
        samples = [r for r in selection if r['scene'] == scene]
        if not samples or sorted(r['audit_sha256'] for r in samples) != sorted(row['sample_audits']):
            raise ValueError('Unbound visual review')
        expected = dict(tasks[scene]['audits'])
        for sample in samples:
            if expected.get(sample['audit']) != sample['audit_sha256']:
                raise ValueError('Visual sample outside snapshot')
            verify.check(sample['audit'], sample['audit_sha256'])
    reports = {r['scene']: r for r in state['results']}
    if len(reports) != len(state['results']) or set(reports) != set(tasks):
        raise ValueError('Incomplete or duplicate scene audit results')
    exclusions = {(r['scene'], r['instance_token']): r['reason'] for r in review['instance_exclusions']}
    snapshot_groups = {(scene, digest): path for scene, task in tasks.items()
                       for path, digest in task['audits']}
    group_exclusions = {}
    for row in review.get('group_exclusions', []):
        key = (row['scene'], row['audit_sha256'])
        if key not in snapshot_groups or not row.get('reason'):
            raise ValueError('Group exclusion is not bound to this snapshot')
        if key in group_exclusions:
            raise ValueError('Duplicate group exclusion')
        group_exclusions[key] = row['reason']
    excluded_scenes = scene_holds
    accepted, held, plans = [], [], {}
    observed = defaultdict(dict)
    for scene, task in sorted(tasks.items()):
        if scene in excluded_scenes:
            held.extend(dict(scene=scene, audit=p, reason='explicit_scene_exclusion') for p, _ in task['audits'])
            continue
        record = reports[scene]
        if record['state'] != 'checked':
            held.extend(dict(scene=scene, audit=p, reason='scene_audit_failed') for p, _ in task['audits'])
            continue
        verify.check(record['output'], record['output_sha256'])
        report = read(record['output'])
        verify.check(task['manifest'], report['manifest_sha256'])
        results = {r['audit']: r for r in report['results']}
        if len(results) != len(report['results']) or set(results) != {p for p, _ in task['audits']}:
            raise ValueError('Audit coverage differs from snapshot')
        for bundle in read(task['manifest'])['bundles']:
            for member in bundle['members']:
                path = Path(member['plan'])
                sha = digest(path)
                plans[sha] = (path, member['kind'])
        for file, expected in task['audits']:
            evidence = results[file]
            if evidence['audit_sha256'] != expected:
                raise ValueError('Group audit is not bound to snapshot')
            verify.check(file, expected)
            audit = read(file)
            if audit['scene'] != scene:
                raise ValueError('Group scene mismatch')
            for view in audit['views']:
                track = scene + ':' + ','.join(sorted(audit['instance_tokens'])) + ':' + view['camera']
                observed[track][exposure_key(audit, view)] = view['timestamp_us']
            reason = None
            if scene in excluded_scenes:
                reason = review['scene_exclusions'].get(scene, 'explicit_scene_exclusion')
            elif any((scene, t) in exclusions for t in audit['instance_tokens']):
                reason = '; '.join(exclusions[(scene, t)] for t in audit['instance_tokens'] if (scene, t) in exclusions)
            elif (scene, expected) in group_exclusions:
                reason = group_exclusions[(scene, expected)]
            elif evidence['status'] not in VALID_STATUSES:
                reason = 'invalid_evidence: ' + evidence.get('error', evidence['status'])
            if reason:
                held.append(dict(scene=scene, audit=file, reason=reason))
                continue
            retired = retirement(file)
            if retired is not None:
                held.append(dict(scene=scene, audit=file,
                    reason='retired_redundant_combination', retirement=retired))
                continue
            validate_group(audit, evidence, official)
            for token, member in audit['recipe']['members'].items():
                if member['plan_sha256'] not in plans:
                    raise ValueError('Missing immutable plan')
                if read(plans[member['plan_sha256']][0])['instance_token'] != token:
                    raise ValueError('Plan instance mismatch')
            signal = insertion_signal_policy.assess(audit['views'], {
                token: plans[member['plan_sha256']][1]
                for token, member in audit['recipe']['members'].items()})
            if signal['disposition'] != 'keep':
                held.append(dict(scene=scene, audit=file,
                                 reason='insertion_signal_' + signal['disposition'], signal=signal))
                continue
            accepted.append((Path(file), expected, audit, evidence['status']))
    combination_policy = config.get('combination_policy', 'legacy_subsets')
    if combination_policy not in ('legacy_subsets', 'all_eligible_once'):
        raise ValueError('Unknown publication combination policy')
    combination_evidence = {}
    if combination_policy == 'all_eligible_once':
        from tools import one_group_per_capture
        accepted, redundant = one_group_per_capture.select(accepted)
        held.extend(redundant)
        combination_evidence = dict(policy=one_group_per_capture.POLICY,
                                    code_sha256=digest(one_group_per_capture.__file__))
    if not accepted:
        raise ValueError('No accepted complete groups')
    retained_contract = validate_retained_clip_contract(accepted, config, verify)
    recipe = dict(snapshot_sha256=digest(audit_root / 'snapshot.json'), status_sha256=digest(audit_root / 'status.json'),
                  review_sha256=digest(review_path), policy_sha256=digest(policy_path), publisher_sha256=digest(__file__),
                  config_sha256=digest(run / 'control/config.json'), included_audit_hashes=[a[1] for a in accepted],
                  insertion_signal_policy=insertion_signal_policy.POLICY,
                  insertion_signal_code_sha256=digest(insertion_signal_policy.__file__),
                  combination_policy=combination_policy, combination_evidence=combination_evidence)
    if retained_contract is not None:
        recipe['retained_clip_contract'] = retained_contract
    version = 'production_' + hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]
    versions = output / 'versions'
    versions.mkdir(parents=True, exist_ok=True)
    destination = versions / version
    staging = versions / (version + '.staging')
    if destination.exists() or staging.exists():
        raise ValueError('Version already exists; do not overwrite')
    staging.mkdir()
    unique, groups, metadata_hashes = {}, [], {}

    def copy_evidence(source, relative, expected=None):
        target = staging / relative
        if target.exists():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        sha = expected or digest(source)
        verify.check(target, sha)
        metadata_hashes[relative] = sha

    for i, (file, sha, audit, status) in enumerate(accepted):
        gid = file.parent.name
        group = dict(group_id=gid, scene=audit['scene'], split=audit['split'], instance_tokens=audit['instance_tokens'],
                     audit=f'metadata/audits/{gid}.json', audit_sha256=sha, locality_diagnostic=status,
                     visual_review_scope='representative_scene_sampling', views=[], members={})
        if save_without_new_visual_review(config, output_policy, reviewed[audit['scene']]):
            group['visual_review_scope'] = 'saved_completed_output_without_new_visual_review'
        group['temporal'] = audit['recipe'].get('temporal')
        group['supervision'] = audit.get('supervision', {
            'primary': 'target', 'meaning': 'Legacy unedited reconstruction supervision',
            'gt': 'Original physical exposure RGB'})
        group['auxiliary_masks'] = link_auxiliary_masks(audit, file.parent, staging, gid, verify)
        if all('object_visibility' in v for v in audit['views']):
            visibility = build_visibility(audit, file)
            group['visibility'] = {k: visibility[k] for k in (
                'same_instance_multiview', 'multiview_instances', 'multi_object',
                'visible_instances', 'multi_object_cameras', 'minimum_visible_pixels',
                'same_camera_does_not_imply_mutual_occlusion')}
            # Full per-object exposure evidence remains in the copied audit.
            group['object_visibility_evidence'] = group['audit']
        copy_evidence(file, group['audit'], sha)
        for token, member in audit['recipe']['members'].items():
            plan_sha = member['plan_sha256']; path, kind = plans[plan_sha]
            relative = f'metadata/plans/{plan_sha}.json'
            copy_evidence(path, relative, plan_sha)
            group['members'][token] = dict(kind=kind, plan=relative, plan_sha256=plan_sha, motion_sha256=member['motion_sha256'])
        for view in sorted(audit['views'], key=lambda v: CAMERAS.index(v['camera'])):
            key = exposure_key(audit, view)
            eid = hashlib.sha256(key.encode()).hexdigest()[:32]
            row = dict(key=key, exposure_id=eid, scene=audit['scene'], split=audit['split'],
                       instance_tokens=audit['instance_tokens'], camera=view['camera'],
                       sample_data_token=view['sample_data_token'], timestamp_us=view['timestamp_us'],
                       edited=view['files']['input']['sha256'] != view['files']['target']['sha256'], files={})
            for role, folder in ROLES.items():
                entry = view['files'][role]; source = file.parent / entry['path']
                verify.check(source, entry['sha256'])
                relative = f"{audit['split']}/{folder}/{eid}.png"; target = staging / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    link_image(source, target)
                verify.check(target, entry['sha256'])
                row['files'][folder] = dict(path=relative, sha256=entry['sha256'])
            add_unique(unique, key, row)
            group['views'].append(row)
        group['anchor_timestamp_us'] = next(v['timestamp_us'] for v in group['views'] if v['camera'] == 'CAM_FRONT')
        groups.append(group)
        if i % 100 == 0:
            print(json.dumps(dict(stage='linking', groups=i + 1, total=len(accepted), unique_pairs=len(unique))), flush=True)
    groups.sort(key=lambda g: (g['split'], g['scene'], g['anchor_timestamp_us'], g['group_id']))
    rows = sorted(unique.values(), key=lambda r: (r['split'], r['scene'], r['timestamp_us'], r['key']))
    sequences = []
    for track, values in sorted(observed.items()):
        segment, previous = [], None
        for key, timestamp in sorted(values.items(), key=lambda v: v[1]):
            if key not in unique or (previous is not None and timestamp - previous > 200000):
                if segment:
                    sequences.append(dict(track=track, exposure_ids=segment))
                segment = []
            if key in unique:
                segment.append(unique[key]['exposure_id'])
            previous = timestamp
        if segment:
            sequences.append(dict(track=track, exposure_ids=segment))
    if retained_contract is not None:
        from tools.rigid_episode_index import build_episode_index
        episode_index = build_episode_index(read(retained_contract['path']), groups)
        if episode_index['episodes']:
            episode_path = staging / 'metadata/rigid_episodes.json'
            write(episode_path, episode_index)
            metadata_hashes[str(episode_path.relative_to(staging))] = digest(episode_path)
    for name, items in [('groups', groups), ('exposures', rows), ('edited_pairs', [r for r in rows if r['edited']])]:
        path = staging / f'metadata/{name}.jsonl'
        path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in items))
        metadata_hashes[str(path.relative_to(staging))] = digest(path)
    write(staging / 'metadata/temporal_sequences.json', dict(max_gap_us=200000, break_on_rejected_exposure=True, sequences=sequences))
    write(staging / 'metadata/held_groups.json', held)
    write(staging / 'metadata/recipe.json', recipe)
    for source, relative in [(policy_path, 'metadata/quality_policy.json'), (review_path, 'metadata/review/decisions.json'),
                             (review_path.parent / 'selection.json', 'metadata/review/selection.json'),
                             (audit_root / 'snapshot.json', 'metadata/evidence/snapshot.json'),
                             (audit_root / 'status.json', 'metadata/evidence/status.json')]:
        copy_evidence(source, relative)
    if retained_contract is not None:
        copy_evidence(retained_contract['path'], 'metadata/retained_clips.json', retained_contract['sha256'])
    for row in review['scenes']:
        if row.get('sheet'):
            copy_evidence(review_path.parent / row['sheet'], 'metadata/review/' + row['sheet'], row['sheet_sha256'])
    for record in state['results']:
        if record['state'] == 'checked':
            copy_evidence(record['output'], f"metadata/evidence/{record['scene']}.json", record['output_sha256'])
    previous = os.readlink(output / 'current') if (output / 'current').is_symlink() else None
    summary = dict(version=version, created=time.time(), state='ready_under_final_input_policy',
                   groups=len(groups), unique_exposure_pairs=len(rows), triplet_rgb_images=3 * len(rows), masks=len(rows),
                   group_splits=dict(Counter(g['split'] for g in groups)), pair_splits=dict(Counter(r['split'] for r in rows)),
                   scenes=len({g['scene'] for g in groups}), instances=len({(g['scene'], t) for g in groups for t in g['instance_tokens']}),
                   edited_exposure_pairs=sum(r['edited'] for r in rows), held_groups=len(held), snapshot_groups=sum(len(t['audits']) for t in tasks.values()),
                   prior_exclusions=snapshot['excluded'], incomplete_groups=len(snapshot['incomplete']), previous_current=previous,
                   visual_review_scenes=sum(bool(r.get('sheet')) for r in reviewed.values()),
                   completed_output_save_scenes=sum(save_without_new_visual_review(config, output_policy, r) for r in reviewed.values()),
                   visual_review_samples=len(selection), exhaustive_visual_review=False,
                   scope='This frozen production batch only; previous published version retained separately. Later generation is not automatically accepted.',
                   supervision='Per-group supervision contract in metadata/groups.jsonl; gt is the original physical camera image; target is the unedited reconstruction reference', storage='hardlinked images; edit neither source nor published PNGs in place')
    write(staging / 'metadata/publication.json', summary)
    (staging / 'README.txt').write_text(
        'DriveHarm SplatAD production dataset\n\n'
        f"{summary['groups']} complete six-camera groups; {summary['unique_exposure_pairs']} unique exposure pairs.\n"
        'train/{input,target,gt,mask}/ and val/{input,target,gt,mask}/ use matching PNG basenames.\n'
        'Use each group supervision.primary field: new renders specify gt; legacy records may specify target.\n'
        'target is retained as the unedited same-exposure SplatAD reconstruction reference.\n'
        'gt is the original physical-camera image. mask is the inserted asset alpha.\n'
        'metadata/groups.jsonl preserves all six real asynchronous camera exposures per group.\n'
        'metadata/exposures.jsonl is the deduplicated training index; edited_pairs.jsonl is optional.\n'
        'Use official scene train/val splits. Do not randomly split frames from a scene.\n'
        f'Quality: full automatic evidence checks plus {len(selection)} representative final-image samples across {len(reviewed)} scenes.\n'
        'Hidden intermediate removal remnants alone do not reject a sample. No exhaustive visual certification.\n'
        'Excluded groups/reasons, source audits, camera/pose plans and review evidence are in metadata/.\n'
        'Images are hardlinks: read-only use; never modify PNGs in place. Previous versions are retained.\n')
    # Check group completeness, split isolation, counts, and every exported image again
    # through the inode cache before atomically exposing the new version.
    scene_splits = defaultdict(set)
    for group in groups:
        scene_splits[group['scene']].add(group['split'])
        if len(group['views']) != 6 or {v['camera'] for v in group['views']} != set(CAMERAS):
            raise ValueError('Broken published group')
    if any(len(s) != 1 for s in scene_splits.values()) or len(groups) + len(held) != summary['snapshot_groups']:
        raise ValueError('Split leakage or lost snapshot groups')
    for row in rows:
        for entry in row['files'].values():
            verify.check(staging / entry['path'], entry['sha256'])
    for path in (staging / 'metadata').rglob('*'):
        if path.is_file():
            metadata_hashes[str(path.relative_to(staging))] = digest(path)
    write(staging / 'checksums.json', dict(metadata=metadata_hashes, images='Per-file SHA256 in metadata/exposures.jsonl'))
    if digest(audit_root / 'status.json') != recipe['status_sha256'] or digest(review_path) != recipe['review_sha256']:
        raise ValueError('Audit/review changed during publication')
    if digest(run / 'control/config.json') != recipe['config_sha256']:
        raise ValueError('Production policy changed during publication')
    staging.rename(destination)
    temporary = output / ('current.next.' + str(os.getpid()))
    temporary.symlink_to(Path('versions') / version)
    temporary.replace(output / 'current')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--audit-root', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    from nuscenes.utils.splits import create_splits_scenes
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / '.publish.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = publish(args.run_root, args.audit_root, args.review, args.output_root, create_splits_scenes())
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
