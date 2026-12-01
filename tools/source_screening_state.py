"""Content-addressed evidence and a transactional true-instance time budget.

This module has no GPU or model dependency. Source reviews, segmentation and
rendering have separate fingerprints so changing a prompt does not redo SAM.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.real_instance_identity import identity_aliases, canonical_instance, related_instances

CAMERAS = {'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
           'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'}
MINIMUM_CENTER_MEMBERS = 3  # Immutable legacy v1 receipts.
RIGID_V2_MINIMUM_CENTER_MEMBERS = 2


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def reserve(path, minimum_gib=5):
    p = Path(path).resolve()
    while not p.exists():
        p = p.parent
    if shutil.disk_usage(p).free < minimum_gib * 1024**3:
        raise RuntimeError('5 GiB disk reserve reached')


def write(path, value):
    path = Path(path)
    reserve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write('\n')
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def segmentation_key(row, view, model_revision):
    # Deliberately excludes clip names, review IDs and VLM policy/prompt.
    payload = dict(protocol='sam_native_mask_v2', scene=row['scene'],
                       instance_token=row['instance_token'],
                       token=view['sample_data_token'], bbox=view['bbox_xyxy'],
                       source_sha256=sha(view['source']), model_revision=model_revision)
    # Explicit segmentation corrections change mask content. Keep the original
    # key for ordinary box-only jobs, but never reuse it for a corrected mask.
    for key in ('sam_prompt', 'mask_postprocess'):
        if view.get(key):payload[key] = view[key]
    return digest(payload)


def partition_generation_registry(routes, registry, batch):
    """Caller holds the shared generation lock; unfinished work is not novelty."""
    novel,pending=[],[]
    aliases=identity_aliases();seen={};batch=str(Path(batch).resolve())
    for route in routes:
        token=route['source']['instance_token']
        physical=canonical_instance(token,aliases)
        receipts=[Path(registry)/(t+'.json') for t in related_instances(token,aliases)]
        previous_entries=[(p,read(p)) for p in receipts if p.exists()]
        if physical in seen:
            pending.append(dict(obj_id=route['obj_id'],instance_token=token,physical_instance_token=physical,
                action='reuse_primary_physical_instance_route',original_batch=batch,
                primary_obj_id=seen[physical],state='waiting_for_primary_instance_route'))
            continue
        seen[physical]=route['obj_id']
        previous=previous_entries[0][1] if previous_entries else None
        if previous and (len(previous_entries)>1 or previous['batch']!=batch
                         or previous.get('obj_id',route['obj_id'])!=route['obj_id']):
            pending.append(dict(obj_id=route['obj_id'],instance_token=token,physical_instance_token=physical,
                action='resume_or_reuse_existing_generation',registry_receipts=[str(p) for p,_ in previous_entries],
                original_batch=previous['batch'],generation_receipt=previous['generation_receipt'],state=previous['state']))
        else:novel.append(route)
    return novel,pending


def valid_segment(view):
    """Never reuse an RGBA file with stale pixels or a missing native mask."""
    try:
        from PIL import Image
        import numpy as np
        for p, h in [('source', 'source_sha256'), ('rgba_path', 'sha256'),
                     ('mask_path', 'mask_sha256')]:
            if sha(view[p]) != view[h]:
                return False
        if not Path(view['anchor']).is_file():
            return False
        if view.get('anchor_sha256') and sha(view['anchor']) != view['anchor_sha256']:
            return False
        mask = Image.open(view['mask_path']).convert('L')
        rgba = Image.open(view['rgba_path'])
        if mask.size != (1600, 900) or rgba.mode != 'RGBA':
            return False
        return bool(np.array_equal(np.asarray(mask.crop(view['crop_box'])),
                                   np.asarray(rgba.getchannel('A'))))
    except (KeyError, OSError, ValueError):
        return False


def capture_identity(capture):
    exposures = capture['exposures']
    if len(exposures) != 6 or {e['camera'] for e in exposures} != CAMERAS:
        raise ValueError('Exactly six distinct real cameras required')
    if len({e['sample_data_token'] for e in exposures}) != 6:
        raise ValueError('Duplicated exposure token')
    times = [e['timestamp_us'] for e in exposures]
    if any(not isinstance(t, int) for t in times) or max(times)-min(times) > 60000:
        raise ValueError('Invalid or unsynchronized real exposure timestamps')
    front = next(e for e in exposures if e['camera'] == 'CAM_FRONT')
    return capture['scene'] + ':' + front['sample_data_token']


def qualified_center_humans(frame):
    """Count human exceptions only from completed, capture-bound input reviews.

    Source-sequence triage does not qualify. The human pipeline's final review
    receipt binds the official identity, category and accepted real captures;
    the plan stores its path and hash, not an unverified `human=True` label.
    This validates review provenance, not the image/pose quality itself.
    """
    qualified = set()
    for token, evidence in frame.get('human_input_reviews', {}).items():
        try:
            receipt = read(evidence['path'])
            valid = (token in frame['members']
                     and sha(evidence['path']) == evidence['sha256']
                     and receipt['scene'] == frame['scene']
                     and receipt['instance_token'] == token
                     and receipt['category'].startswith('human.')
                     and receipt['identity_mask_pose_final_approval'] is True
                     and capture_identity(frame) in receipt['approved_capture_ids'])
        except (KeyError, TypeError, AttributeError, OSError, ValueError):
            valid = False
        if not valid:
            raise ValueError('Human exception requires matching completed input review for this capture')
        qualified.add(token)
    return qualified


def validate_plan(clips):
    """Reject a conflicting plan as a whole; never silently drop members/times.

    Caller supplies reviewed per-time membership. This validates bookkeeping,
    not image quality. Multi-time sampling needs a recorded validation result.
    """
    counts, captures, instances, clip_ids = {}, {}, {}, set()
    windows, episode_scenes = {}, {}
    aliases=identity_aliases()
    for clip in clips:
        cid = clip['clip_id']
        if cid in clip_ids:
            raise ValueError('Duplicate clip ID')
        clip_ids.add(cid)
        version = clip.get('temporal_contract_version', 1)
        if type(version) is not int or version not in (1, 2):
            raise ValueError('Unknown temporal contract version')
        frames = clip['captures']
        if not 1 <= len(frames) <= 10:
            raise ValueError('A clip must have 1..10 real captures')
        times = [f['timestamp_us'] for f in frames]
        if times != sorted(set(times)):
            raise ValueError('Captures must be unique and time ordered')
        if version == 2:
            if clip.get('source_track') != 'rigid':
                raise ValueError('Temporal v2 is the rigid-only workflow')
            scenes = {f['scene'] for f in frames}
            episode = clip.get('episode_id')
            if len(scenes) != 1 or not isinstance(episode, str) or not episode:
                raise ValueError('A rigid episode requires one scene and a stable episode ID')
            scene = next(iter(scenes))
            if episode_scenes.setdefault(episode, scene) != scene:
                raise ValueError('An episode cannot cross scenes')
            categories = clip.get('instance_categories', {})
            for token in {t for f in frames for t in f['members']}:
                category = categories.get(token)
                if not isinstance(category, str) or not category or category == 'human' or category.startswith('human.'):
                    raise ValueError('Temporal v2 requires a rigid source category for every instance')
            for frame in frames:
                front = next(e for e in frame['exposures'] if e['camera'] == 'CAM_FRONT')
                if frame['timestamp_us'] != front['timestamp_us']:
                    raise ValueError('Capture anchor must equal the actual front exposure timestamp')
            uniqueness = clip.get('capture_uniqueness_policy', 'nonoverlapping_windows')
            if uniqueness == 'physical_capture_once':
                if len(frames) != 1:
                    raise ValueError('Physical-capture-only policy requires a single real capture')
            elif uniqueness == 'nonoverlapping_windows':
                windows.setdefault(scene, []).append((times[0], times[-1], cid))
            else:
                raise ValueError('Unknown capture uniqueness policy')
        center = clip['center_capture_id']
        center_index = [capture_identity(f) for f in frames].index(center)
        if center_index not in {(len(frames)-1)//2, len(frames)//2}:
            raise ValueError('Reference must be a middle capture')
        center_frame = frames[center_index]
        center_count = len({canonical_instance(t,aliases) for t in center_frame['members']})
        if version == 2:
            if center_count < RIGID_V2_MINIMUM_CENTER_MEMBERS:
                raise ValueError('Center must contain at least two real rigid instances')
        else:
            center_humans = qualified_center_humans(center_frame)
            if center_count < MINIMUM_CENTER_MEMBERS and not center_humans:
                raise ValueError('Center must contain at least three real instances or one qualified human')
        if len(frames) > 1:
            sampling = clip['sampling_validation']
            if sampling.get('status') != 'validated' or not sampling.get('evidence'):
                raise ValueError('Sampling interval not yet validated')
            if not isinstance(sampling.get('maximum_gap_us'), int) or sampling['maximum_gap_us'] <= 0:
                raise ValueError('Sampling maximum gap must be a positive integer')
            if any(b-a > sampling['maximum_gap_us'] for a, b in zip(times, times[1:])):
                raise ValueError('Distant times cannot be spliced into a short clip')
        for frame in frames:
            key = capture_identity(frame)
            members = frame['members']
            if len(members) != len(set(members)) or not members:
                raise ValueError('Members must be nonempty distinct real instances')
            if len({canonical_instance(t,aliases) for t in members}) != len(members):
                raise ValueError('Two annotation aliases cannot count as two real instances')
            if set(members) != set(frame['eligible_instances']):
                raise ValueError('Must insert all eligible instances exactly once')
            if key in captures:
                raise ValueError('One physical capture cannot have two combinations/clips')
            captures[key] = digest(dict(exposures=sorted(frame['exposures'], key=lambda e:e['camera']),
                                       members=sorted(members)))
            for token in members:
                if len(token) != 32 or any(c not in '0123456789abcdef' for c in token):
                    raise ValueError('Use the official instance token, never an asset/version ID')
                physical=canonical_instance(token,aliases)
                # Preserve legacy validation while allowing the same physical
                # object in any number of new, distinct v2 time windows.
                if version == 1:
                    owner = instances.setdefault(physical, cid)
                    if owner != cid:
                        raise ValueError('Instance overlaps clips; choose one short process first')
                counts.setdefault(physical, set()).add(key)
    for intervals in windows.values():
        ordered = sorted(intervals)
        if any(b[0] <= a[1] for a, b in zip(ordered, ordered[1:])):
            raise ValueError('Production windows must not overlap in time')
    return dict(counts={k: len(v) for k,v in counts.items()}, captures=captures,
                identity_aliases_sha256=digest(aliases))


def commit_clips(ledger, new_clips):
    """Atomic/idempotent reservation; replacing rendered membership is disallowed."""
    ledger = Path(ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with ledger.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = read(ledger) if ledger.exists() else {'clips': []}
        merged = {c['clip_id']: c for c in old['clips']}
        for clip in new_clips:
            if clip['clip_id'] in merged and digest(merged[clip['clip_id']]) != digest(clip):
                raise ValueError('Changed actual membership/times requires a new render revision')
            merged[clip['clip_id']] = clip
        evidence = validate_plan(list(merged.values()))
        has_v2 = any(c.get('temporal_contract_version', 1) == 2 for c in merged.values())
        result = dict(schema_version=2 if has_v2 else 1, clips=list(merged.values()),
                      minimum_qualified_objects_at_reference=RIGID_V2_MINIMUM_CENTER_MEMBERS if has_v2 else MINIMUM_CENTER_MEMBERS,
                      minimum_qualified_humans_for_reference_exception=None if has_v2 else 1,
                      human_singleton_exception=not has_v2, **evidence)
        if has_v2:
            result.update(maximum_times_per_clip=10, maximum_retained_times_per_real_instance=None,
                          instance_can_span_multiple_clips=True, legacy_clips_preserved=True)
        write(ledger, result)
        return result


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True,help='JSON list of reviewed clips')
    parser.add_argument('--ledger',type=Path,help='Commit to the shared new-dataset ledger; omit for validation only')
    args=parser.parse_args()
    clips=read(args.plan)
    result=commit_clips(args.ledger,clips) if args.ledger else validate_plan(clips)
    print(json.dumps(dict(instances=len(result['counts']),captures=len(result['captures']),committed=bool(args.ledger))))
