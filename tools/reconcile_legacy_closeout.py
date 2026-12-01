"""Join legacy source dispositions to immutable ready packages, without admitting assets.

An already prepared counterpart can cover a candidate instance without proving the
identity of an unbound historical payload. Keep those two facts separate.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def build(base, output):
    if output.exists():
        raise ValueError('Use a fresh closeout output directory')
    legacy = base.parent/'all_existing_preparation_20261126/legacy_identity_reaudit_20261126'
    contract = read(base/'execution_contract.json')
    ready_path = Path(contract['ready_queue'])
    assert sha(ready_path) == contract['ready_queue_sha256']
    ready = read(ready_path)
    inputs = [ready_path, base/'final_dependency_audit_v4/asset_ledger.json',
              legacy/'bounded_identity_work_queue.json',
              legacy/'exposure_recovery_v3/final_candidate_actions.json',
              legacy/'exposure_recovery_v3/final_visual_review/review_decisions.json',
              base/'legacy_counterpart_review_v1/decisions.json']
    indexed = {}
    plans_seen = 0
    for scene_index, entry in enumerate(ready['scenes'], 1):
        manifest_path = Path(entry['manifest'])
        assert sha(manifest_path) == entry['manifest_sha256']
        evidence = read(manifest_path.with_name('evidence.json'))
        assert evidence['manifest_sha256'] == entry['manifest_sha256']
        manifest = read(manifest_path)
        assert manifest['combination_policy'] == 'all_eligible_once'
        for bundle in manifest['bundles']:
            seen = set()
            for member in bundle['members']:
                path = Path(member['plan'])
                raw = path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
                assert digest == evidence['plans'][str(path.resolve())]
                plan = json.loads(raw)
                token = plan['instance_token']
                assert token not in seen
                seen.add(token)
                key = (entry['scene'], token)
                rows = plan['rows']
                low, high = min(r['timestamp_us'] for r in rows), max(r['timestamp_us'] for r in rows)
                record = indexed.setdefault(key, dict(scene=entry['scene'], instance_token=token,
                    kind=member['kind'], asset_id=plan['asset_id'], representative_plan=str(path),
                    representative_plan_sha256=digest, candidate_times=0, first_exposure_us=low,
                    last_exposure_us=high, package_manifest=str(manifest_path),
                    package_manifest_sha256=entry['manifest_sha256']))
                assert record['asset_id'] == plan['asset_id']
                record['candidate_times'] += 1
                record['first_exposure_us'] = min(record['first_exposure_us'], low)
                record['last_exposure_us'] = max(record['last_exposure_us'], high)
                plans_seen += 1
        if scene_index % 30 == 0:
            print(f'Indexed {scene_index}/{len(ready["scenes"])} scenes, {len(indexed)} instances', flush=True)
    physical = read(contract['physical_contract']['path'])
    assert len(indexed) == physical['unique_instances'] and plans_seen == physical['plans_checked']
    selected_ids = {(a['scene'], a['asset_id']): a for a in indexed.values()}
    pending = [r for r in read(inputs[1])['records'] if r['state'] == 'identity_binding_pending']
    bounded = {r['asset_id']: r for r in read(inputs[2])['records']}
    actions = {r['asset_id']: r for r in read(inputs[3])['records']}
    final_reviews = {r['asset_id']: r for r in read(inputs[4])}
    counterpart_reviews = {r['asset_id']: r for r in read(inputs[5])['records']}
    records = []
    for original in pending:
        a = original['asset']; aid = a['asset_id']; scene = a.get('scene')
        action = actions.get(aid, {})
        final = final_reviews.get(aid, {})
        source_review = counterpart_reviews.get(aid, {})
        old = bounded.get(aid, {})
        token = a.get('instance_token') or action.get('candidate_instance')
        counterpart = indexed.get((scene, token))
        same_asset = selected_ids.get((scene, aid))
        rejected = action.get('state') == 'excluded_by_user' or final.get('state') == 'excluded_by_user'
        # These are scheduling dispositions, not a new identity judgement.
        if rejected:
            disposition = 'explicit_user_exclusion'
        elif same_asset:
            disposition = 'same_asset_in_current_ready_package'
        elif counterpart:
            disposition = 'candidate_instance_covered_by_ready_counterpart'
        elif final.get('state') in {'deferred_ambiguous_partial_vehicle', 'deferred_partial_asset_source', 'rejected_wrong_instance'}:
            disposition = final['state']
        elif source_review.get('action') == 'defer_no_repeated_attempt':
            disposition = 'closed_lower_yield_source_review'
        elif action.get('state') == 'defer_no_editable_native_owner':
            disposition = 'deferred_no_editable_native_owner'
        elif old.get('state') == 'defer_low_evidence_no_per_asset_retries':
            disposition = 'closed_low_identity_evidence_no_repeated_retry'
        elif 'singleton_without_supported_motion_interval' in a.get('errors', []):
            disposition = 'deferred_no_supported_sixcam_time_interval'
        else:
            disposition = 'bounded_followup_needed'
        records.append(dict(asset_id=aid, scene=scene, category=a.get('category'),
            asset_path=a['asset_path'], payload_exists=Path(a['asset_path']).is_file(),
            candidate_instance_token=token, historical_identity_verified=a.get('identity_verified', False),
            original_state=original['state'], disposition=disposition,
            alias_identity_certified=False, ready_counterpart=counterpart,
            historical_action=action.get('state'), historical_review=final or source_review,
            old_errors=a.get('errors', [])))
    summary = dict(updated=time.time(), prepared_scenes=len(ready['scenes']),
        prepared_instances=len(indexed), kinds=dict(Counter(a['kind'] for a in indexed.values())),
        candidate_captures=sum(r['groups'] for r in ready['scenes']), plan_memberships=plans_seen,
        legacy_pending_source_records=len(records), dispositions=dict(Counter(r['disposition'] for r in records)),
        sources=[dict(path=str(p), sha256=sha(p)) for p in inputs],
        scope='Scheduling reconciliation only. A ready counterpart does not certify an unbound alias; deferred records are not usable assets. No new generation, bindings or production launches.')
    output.mkdir(parents=True)
    write(output/'ready_assets.json', dict(ready_queue=str(ready_path), ready_queue_sha256=sha(ready_path), assets=list(indexed.values())))
    write(output/'ledger.json', dict(summary=summary, records=records))
    write(output/'followup.json', dict(records=[r for r in records if r['disposition']=='bounded_followup_needed']))
    write(output/'summary.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k!='sources'}, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.base, args.output)
