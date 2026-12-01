"""Choose an existing six-camera exposure bundle within both trajectory intervals."""
CAMERAS = frozenset(('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
                     'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'))


def select_supported_capture(candidates, source_timestamp_us, native_interval, official_interval_us):
    valid = []
    for key, rows in candidates:
        if len(rows) != 6 or {r['camera'] for r in rows} != CAMERAS:
            continue
        if any(not native_interval[0] <= r['native_time'] <= native_interval[1]
               or not official_interval_us[0] <= r['timestamp_us'] <= official_interval_us[1]
               for r in rows):
            continue
        distance = min(abs(r['timestamp_us'] - source_timestamp_us) for r in rows)
        valid.append((distance, min(r['timestamp_us'] for r in rows), key, rows))
    if not valid:
        raise ValueError('No complete physical capture inside both recorded trajectory intervals')
    distance, _, key, rows = min(valid, key=lambda r: r[:3])
    return key, dict(capture_group_key=key, source_timestamp_us=source_timestamp_us,
        distance_us=distance, exposures=rows, native_interval=list(native_interval),
        official_interval_us=list(official_interval_us), policy='Existing exposures only; no retiming or extrapolation')
