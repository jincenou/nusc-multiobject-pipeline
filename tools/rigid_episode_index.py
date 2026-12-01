"""Index retained rigid windows without splitting on natural member changes."""
from collections import defaultdict

from tools.source_screening_state import capture_identity, validate_plan


def build_episode_index(ledger, groups):
    validate_plan(ledger['clips'])
    by_capture = {}
    for group in groups:
        key = capture_identity(dict(scene=group['scene'], exposures=group['views']))
        if key in by_capture:
            raise ValueError('Duplicate published physical capture')
        by_capture[key] = group
    episodes = defaultdict(list)
    for clip in ledger['clips']:
        if clip.get('temporal_contract_version', 1) != 2:
            continue
        keys = [capture_identity(f) for f in clip['captures']]
        if not any(k in by_capture for k in keys):
            continue
        if not all(k in by_capture for k in keys):
            raise ValueError('Cannot index an incomplete retained window')
        captures = []
        splits = set()
        for frame, key in zip(clip['captures'], keys):
            group = by_capture[key]
            if set(group['instance_tokens']) != set(frame['members']):
                raise ValueError('Published membership differs from retained window')
            signature = lambda rows: sorted((r['camera'], r['sample_data_token'], r['timestamp_us']) for r in rows)
            if signature(group['views']) != signature(frame['exposures']):
                raise ValueError('Published exposures differ from retained window')
            splits.add(group['split'])
            group['retained_window'] = dict(temporal_contract_version=2,
                episode_id=clip['episode_id'], clip_id=clip['clip_id'], capture_id=key)
            captures.append(dict(capture_id=key, group_id=group['group_id'],
                timestamp_us=frame['timestamp_us'], instance_tokens=frame['members'],
                exposures=[{k:v[k] for k in ('camera', 'sample_data_token', 'timestamp_us', 'exposure_id')}
                           for v in group['views']]))
        if len(splits) != 1:
            raise ValueError('A retained window cannot cross dataset splits')
        episodes[clip['episode_id']].append(dict(clip_id=clip['clip_id'],
            scene=clip['captures'][0]['scene'], split=next(iter(splits)), captures=captures,
            sampling_validation=clip.get('sampling_validation'), center_capture_id=clip['center_capture_id']))
    result = []
    for episode_id, windows in sorted(episodes.items()):
        windows.sort(key=lambda w:w['captures'][0]['timestamp_us'])
        if len({(w['scene'], w['split']) for w in windows}) != 1:
            raise ValueError('An episode cannot cross scenes or dataset splits')
        for i, window in enumerate(windows):
            window['previous_clip_id'] = windows[i-1]['clip_id'] if i else None
            window['next_clip_id'] = windows[i+1]['clip_id'] if i+1<len(windows) else None
            window['gap_from_previous_us'] = (window['captures'][0]['timestamp_us']-
                windows[i-1]['captures'][-1]['timestamp_us']) if i else None
        result.append(dict(episode_id=episode_id, scene=windows[0]['scene'],
            split=windows[0]['split'], windows=windows))
    return dict(schema_version=2, membership_mode='per_capture_all_eligible_rigid',
        duplicate_image_storage=False, episodes=result)
