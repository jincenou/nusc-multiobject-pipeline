"""Group real asynchronous exposures without synthesizing timestamps."""
from bisect import bisect_left
from pathlib import Path

CAMERAS = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']


def build_capture_groups(rows, images, official_groups, max_offset_us=50000, max_span_us=60000):
    available = {Path(path).name for path in images}
    channels = {name: sorted([r for r in rows.values() if r['channel'] == name and Path(r['filename']).name in available], key=lambda r:r['timestamp']) for name in CAMERAS}
    times = {name: [r['timestamp'] for r in channel] for name, channel in channels.items()}
    groups, descriptions = {}, {}
    seen = set()
    for anchor in channels['CAM_FRONT']:
        if anchor['is_key_frame']:
            group = {name: official_groups[anchor['sample_token']][name] for name in CAMERAS}
            if any(Path(rows[token]['filename']).name not in available for token in group.values()):
                continue
            key = anchor['sample_token']
            mode = 'official_keyframe'
        else:
            group = {}
            for name in CAMERAS:
                index = bisect_left(times[name], anchor['timestamp'])
                nearby = channels[name][max(0, index - 1):index + 1]
                if not nearby:
                    break
                candidate = min(nearby, key=lambda r:abs(r['timestamp'] - anchor['timestamp']))
                if abs(candidate['timestamp'] - anchor['timestamp']) > max_offset_us:
                    break
                group[name] = candidate['token']
            if len(group) != 6:
                continue
            key = 'capture_' + anchor['token']
            mode = 'nearest_real_exposures'
        stamps = [rows[token]['timestamp'] for token in group.values()]
        signature = tuple(group[name] for name in CAMERAS)
        if max(stamps) - min(stamps) > max_span_us or signature in seen:
            continue
        seen.add(signature)
        groups[key] = group
        descriptions[key] = dict(mode=mode, anchor_sample_data_token=anchor['token'],
            anchor_timestamp_us=anchor['timestamp'], exposure_span_us=max(stamps)-min(stamps),
            official_sample_token=anchor['sample_token'] if anchor['is_key_frame'] else None)
    return groups, descriptions
