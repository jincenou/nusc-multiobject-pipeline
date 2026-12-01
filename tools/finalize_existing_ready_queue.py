"""Resolve representative checks without treating valid visibility skips as failures."""
import json
import hashlib
from pathlib import Path


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def visibility_resolution(record, plan_hashes):
    """A hashed rejection resolves this probe, not the asset's visual quality."""
    if record.get('state') != 'omitted_by_visibility_at_selected_capture':
        return None
    capture = record.get('capture_probe')
    if not capture or record.get('plan_sha256') not in plan_hashes:
        return None
    plan_path = record['plan']
    if sha(plan_path) != record['plan_sha256']:
        raise ValueError('Changed visibility-probe plan')
    plan = read(plan_path)
    token = record['instance_token']
    if plan['instance_token'] != token or plan['asset_id'] != record['asset_id']:
        raise ValueError('Visibility-probe asset identity mismatch')
    probe = Path(capture['probe'])
    if sha(probe) != capture['probe_sha256']:
        raise ValueError('Changed visibility-probe signal')
    recipe = capture['recipe']
    digest = hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if digest != probe.parent.name:
        raise ValueError('Visibility probe is not bound to its render recipe')
    exposures = sorted([r['camera'], r['sample_data_token'], r['timestamp_us']] for r in plan['rows'])
    if recipe['scene'] != record['scene'] or sorted(recipe['exposures']) != exposures:
        raise ValueError('Visibility-probe physical exposure mismatch')
    if recipe['members'][token]['plan_sha256'] != record['plan_sha256']:
        raise ValueError('Visibility-probe recipe uses another plan')
    signal = read(probe)
    member = signal['members'].get(token, {})
    if member.get('eligible') is not False or member.get('human_exempt') is not False:
        return None
    if token not in signal['omitted_instances'] or token in signal['eligible_instances']:
        raise ValueError('Inconsistent visibility omission')
    return dict(scene=record['scene'], asset_id=record['asset_id'], instance_token=token,
        plan=str(plan_path), plan_sha256=record['plan_sha256'], probe=str(probe),
        probe_sha256=capture['probe_sha256'], reason=member.get('reason'),
        visual_approval=False, disposition='resolve_selected_probe_only_keep_other_supported_times',
        policy='Final joint render must still apply per-object visibility filtering. No asset-wide rejection or approval.')


def build(packages, rollup, pilot_roots, visibility_indexes=(), output_name='ready_queue.json'):
    if Path(output_name).name != output_name:
        raise ValueError('Ready queue output must be a filename')
    requested = set()
    for root in pilot_roots:
        for p in (root/'scenes').glob('*/selection.json'):
            for a in read(p)['requested_new_assets']:
                requested.add((p.parent.name, a['asset_id'], a['instance_token']))
    reviewed = read(rollup)
    for evidence in reviewed['sources']:
        assert sha(evidence['path']) == evidence['sha256']
    accepted = {(r['scene'], r['asset_id'], r['instance_token']) for r in reviewed['assets']
                if r['decision'] in {'accepted', 'representative_accepted', 'corrected_preparation_accepted',
                                     'omit_selected_capture_severe_occlusion'}}
    held = {(r['scene'], r['asset_id'], r['instance_token']) for r in reviewed['assets']
            if str(r['decision']).startswith('hold')}
    visibility_records = {}; visibility_sources = []
    for index in visibility_indexes:
        visibility_sources.append(dict(path=str(index), sha256=sha(index)))
        for record in read(index).get('records', []):
            if record.get('state') == 'omitted_by_visibility_at_selected_capture' and record.get('capture_probe'):
                key = (record['scene'], record['asset_id'], record['instance_token'])
                visibility_records.setdefault(key, []).append(record)
    queue = read(packages/'queue.json'); ready = []; pending = []; resolved_visibility = []
    for row in queue['scenes']:
        assert sha(row['manifest']) == row['manifest_sha256']
        current = set(); current_plans = {}
        for group in read(row['manifest'])['bundles']:
            for member in group['members']:
                plan = read(member['plan'])
                key = (row['scene'], plan['asset_id'], plan['instance_token'])
                current.add(key)
                current_plans.setdefault(key, set()).add(sha(member['plan']))
        missing = (current & requested) - accepted
        for key in sorted(missing - held):
            for record in visibility_records.get(key, []):
                resolved = visibility_resolution(record, current_plans[key])
                if resolved:
                    resolved_visibility.append(resolved)
                    missing.remove(key)
                    break
        missing = sorted(missing)
        if missing:
            pending.append(dict(scene=row['scene'], assets=[dict(asset_id=a, instance_token=t) for _,a,t in missing]))
        else:
            ready.append(row)
    result = dict(scenes=ready, awaiting_representatives=pending, source_queue=str(packages/'queue.json'),
        source_queue_sha256=sha(packages/'queue.json'), reviews=str(rollup), reviews_sha256=sha(rollup),
        visibility_index_sources=visibility_sources, visibility_filtered_representatives=resolved_visibility,
        combination_policy='all_eligible_once', minimum_free_gib=20, new_asset_generation=False,
        policy='Frozen for delta planning; no formal production submitted and no exhaustive frame certification.')
    path = packages/output_name
    assert not path.exists(), 'Ready queues are immutable; use a new package version.'
    path.write_text(json.dumps(result, indent=2)+'\n')
    return result
