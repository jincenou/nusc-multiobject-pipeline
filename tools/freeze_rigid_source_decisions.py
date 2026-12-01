"""Turn explicit GT source decisions into immutable complete-member input specs.

This does not judge images. Missing assets hold a whole window; they never
silently remove source-qualified members from the requested combination.
"""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.source_screening_state import read, write, sha, capture_identity, validate_plan


def memberships(index, decision):
    names = index['names']
    accept, reject = decision['accept'], decision['reject']
    if set(accept) & set(reject) or set(accept) | set(reject) != set(names.values()):
        raise ValueError('Every proposed instance needs exactly one source decision')
    count = len(index['frames'])
    for frames in accept.values():
        if not isinstance(frames, list) or not frames or any(type(i) is not int or not 0 <= i < count for i in frames):
            raise ValueError('Accepted frame indices must be explicit and in range')
    if not all(isinstance(reason, str) and reason.strip() for reason in reject.values()):
        raise ValueError('Source rejections require reasons')
    result = []
    for i, frame in enumerate(index['frames']):
        result.append(sorted(m['instance_token'] for m in frame['members']
            if names[m['instance_token']] in accept and i in accept[names[m['instance_token']]]))
    return result


def freeze(config):
    handoff = {a['instance_token']: a for a in read(config['asset_handoff'])['objects']}
    ledger = read(config['retained_times_ledger'])
    contracts, results = [], []
    policy = dict(path=config['source_track_policy'], sha256=sha(config['source_track_policy']))
    if read(policy['path'])['active_source_track'] != 'rigid':
        raise ValueError('Expected active rigid source policy')
    for item in config['windows']:
        folder = Path(item['output']).resolve()
        index_path = Path(item['index']).resolve()
        index = read(index_path)
        packet = read(index['packet'])
        if sha(index['packet']) != index['packet_sha256']:
            raise ValueError('Source packet changed')
        if any(sha(p) != h for p, h in index['source_hashes'].items()):
            raise ValueError('GT source changed')
        members = memberships(index, item)
        frames = []
        for i, (frame, tokens) in enumerate(zip(index['frames'], members)):
            frames.append(dict(frame_index=i, capture_group_key=frame['capture_group_key'],
                timestamp_us=frame['anchor_timestamp_us'], exposures=frame['exposures'],
                source_qualified_instances=tokens))
        tokens = {t for frame in members for t in frame}
        categories = {m['instance_token']: m['category'] for f in index['frames'] for m in f['members']}
        if any(categories[t].startswith('human.') for t in tokens):
            raise ValueError('Human members require their separate pipeline')
        viewed = []
        allowed = {p['path']: p for p in index['panels']}
        for path in item['viewed_panels']:
            evidence = allowed[path]
            if sha(path) != evidence['sha256']:
                raise ValueError('Viewed source panel changed')
            viewed.append(evidence)
        if not viewed:
            raise ValueError('Explicit GT viewing evidence is required')
        review = dict(scene=item['scene'], candidate=item['clip_id'],
            method='explicit_GT_decisions_with_all_time_metadata_no_qwen',
            source_track='rigid', source_track_policy=policy,
            index=str(index_path), index_sha256=sha(index_path), viewed_panels=viewed,
            visual_frame_indices=index['visual_frame_indices'], frames=frames,
            source_membership_review_complete=True, decisions=dict(accept=item['accept'], reject=item['reject']),
            context_notes=item.get('context_notes', []))
        review_path = folder/'source_review.json'
        if review_path.exists() and read(review_path) != review:
            raise ValueError('Existing source decisions changed; use a new revision directory')
        write(review_path, review)
        link = dict(path=str(review_path), sha256=sha(review_path))
        captures = [dict(scene=item['scene'], timestamp_us=f['timestamp_us'], exposures=f['exposures'],
            members=f['source_qualified_instances'], eligible_instances=f['source_qualified_instances']) for f in frames]
        center = item.get('center_index', (len(captures)-1)//2)
        contract = dict(clip_id=item['clip_id'], temporal_contract_version=2, source_track='rigid',
            episode_id=packet['window']['episode_id'], captures=captures,
            instance_categories={t: categories[t] for t in sorted(tokens)},
            center_capture_id=capture_identity(captures[center]), source_review=link,
            sampling_validation=dict(status='validated', maximum_gap_us=item['maximum_gap_us'],
                evidence=link, basis=item['sampling_basis']))
        old = next((c for c in ledger['clips'] if c['clip_id'] == contract['clip_id']), None)
        if old and any(old.get(k) != v for k, v in contract.items()):
            raise ValueError('Existing retained window changed')
        validate_plan(ledger['clips'] + contracts + ([] if old else [contract]))
        missing = sorted(t for t in tokens if t not in handoff)
        if missing:
            result = dict(clip_id=item['clip_id'], state='pending_assets', missing_instances=missing,
                source_review=link, source_member_counts=list(map(len, members)))
        else:
            spec = dict(retained_times_ledger=config['retained_times_ledger'], captures=item['captures'],
                raw=config['raw'], plyfile_module=config['plyfile_module'], gpu=item['gpu'],
                source_track='rigid', source_review=link, assets=[handoff[t] for t in sorted(tokens)],
                temporal_contract=contract)
            path = folder/'input_spec.json'
            if path.exists() and read(path) != spec:
                raise ValueError('Existing input spec changed')
            write(path, spec)
            if not old:
                contracts.append(contract)
            result = dict(clip_id=item['clip_id'], state='ready_for_preparation', gpu=item['gpu'],
                spec=str(path), spec_sha256=sha(path), output=str(folder),
                source_member_counts=list(map(len, members)))
        write(folder/'source_freeze_status.json', result)
        results.append(result)
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--decisions', type=Path, required=True)
    p.add_argument('--result', type=Path, required=True)
    a = p.parse_args()
    result = freeze(read(a.decisions))
    write(a.result, result)
    print(result)
