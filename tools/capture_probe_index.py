"""Recover exact capture identities for legacy visibility probe directories.

The directory is the hash of the full render recipe. Rebuild that recipe from
the unchanged manifest, motion receipts and recorded temporal plan; never use a
track-level rejection at another time as evidence for this capture.
"""
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def recover(manifest, render):
    manifest, render = Path(manifest), Path(render)
    if not (render/'recipe.json').exists() or not (render/'temporal_plan.json').exists():
        return []
    identity, temporal = read(render/'recipe.json'), read(render/'temporal_plan.json')
    if sha(manifest) != identity['manifest_sha256']:
        raise ValueError('Changed probe source manifest')
    scene = temporal['scene']
    frames = {row['capture_id']: row for row in temporal['captures']}
    render_identity = {key: identity[key] for key in
        ['captures_sha256', 'checkpoint_sha256', 'config_sha256', 'code_sha256', 'local_edit_envelope']}
    records = []
    for bundle in read(manifest)['bundles']:
        members = {}; exposures = None; ready = True
        for member in bundle['members']:
            plan = read(member['plan'])
            current = sorted([r['camera'], r['sample_data_token'], r['timestamp_us']] for r in plan['rows'])
            if exposures is not None and exposures != current:
                raise ValueError('Mismatched physical captures')
            exposures = current
            motion_path = Path(member['motion'])/'manifest.json'
            if not motion_path.exists():
                ready = False; break
            plan_hash = sha(member['plan'])
            if read(motion_path)['plan_sha256'] != plan_hash:
                raise ValueError('Changed motion plan')
            members[plan['instance_token']] = dict(plan_sha256=plan_hash, motion_sha256=sha(motion_path))
        if not ready:
            continue
        frame = frames[canonical(dict(scene=scene, exposures=exposures))]
        subset = sorted(members)
        for _ in range(len(subset)+1):
            recipe = dict(scene_identity=render_identity, scene=scene, exposures=exposures,
                temporal=dict(segment_id=frame['segment_id'], frame_index=frame['frame_index'],
                    timestamp_us=frame['timestamp_us'], instance_tokens=subset,
                    temporal_variant_id=canonical([frame['segment_id'], subset])),
                members={token: members[token] for token in subset})
            probe = render/'visibility_probes'/canonical(recipe)/'signal.json'
            if not probe.exists():
                break
            signal = read(probe)
            if set(signal['members']) != set(subset):
                raise ValueError('Probe members disagree with hashed recipe')
            eligible = sorted(token for token, row in signal['members'].items() if row['eligible'])
            if eligible != sorted(signal['eligible_instances']) or not set(eligible) < set(subset):
                raise ValueError('Invalid visibility retry chain')
            records.append(dict(scene=scene, exposures=exposures, probe=str(probe.resolve()),
                probe_sha256=sha(probe), recipe=recipe, signal=signal))
            if not eligible:
                break
            subset = eligible
    return records
