"""Check a frozen release's split isolation and exposure/temporal correspondence."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path


def array_records(path):
    """Stream a JSON array without loading nuScenes' 1.3 GB sample_data table."""
    decoder = json.JSONDecoder()
    with path.open() as stream:
        buffer = stream.read(4 * 1024 * 1024).lstrip()
        if not buffer.startswith('['):
            raise ValueError('Expected JSON array')
        position = 1
        while True:
            while position < len(buffer) and buffer[position] in ' \r\n\t,':
                position += 1
            if position < len(buffer) and buffer[position] == ']':
                return
            try:
                row, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                chunk = stream.read(4 * 1024 * 1024)
                if not chunk:
                    raise ValueError('Truncated JSON array')
                buffer = buffer[position:] + chunk
                position = 0
                continue
            yield row
            position = end


def audit(dataset, raw):
    dataset = dataset.resolve()
    read = lambda p: json.loads(p.read_text())
    lines = lambda p: [json.loads(x) for x in p.read_text().splitlines()]
    groups_path = dataset/'metadata/groups.jsonl'
    groups = lines(groups_path)
    exposures = {x['exposure_id']: x for x in lines(dataset/'metadata/exposures.jsonl')}
    splits = {k: defaultdict(set) for k in ['scene', 'instance', 'asset_id', 'physical_exposure', 'segment']}
    errors, plans, expected = [], {}, {}
    for g in groups:
        split = g['split']
        splits['scene'][g['scene']].add(split)
        t = g.get('temporal')
        if t:
            splits['segment'][g['scene']+':'+t['segment_id']].add(split)
        for token, m in g['members'].items():
            splits['instance'][token].add(split)
            if m['plan'] not in plans:
                path = dataset/m['plan']
                if hashlib.sha256(path.read_bytes()).hexdigest() != m['plan_sha256']:
                    errors.append(['plan_hash', m['plan']])
                plans[m['plan']] = read(path)
            plan = plans[m['plan']]
            if plan['instance_token'] != token:
                errors.append(['plan_instance', g['group_id'], token])
            splits['asset_id'][plan['asset_id']].add(split)
            planned = {(x['camera'], x['sample_data_token'], x['timestamp_us']) for x in plan['rows']}
            actual = {(x['camera'], x['sample_data_token'], x['timestamp_us']) for x in g['views']}
            if planned != actual:
                errors.append(['plan_exposure_set', g['group_id'], token])
        for v in g['views']:
            if exposures.get(v['exposure_id']) != v:
                errors.append(['exposure_index', g['group_id'], v['exposure_id']])
            splits['physical_exposure'][v['sample_data_token']].add(split)
            value = (g['scene'], v['camera'], v['timestamp_us'])
            previous = expected.setdefault(v['sample_data_token'], value)
            if previous != value:
                errors.append(['conflicting_exposure', v['sample_data_token']])
    scenes = {x['token']: x['name'] for x in read(raw/'scene.json')}
    samples = {x['token']: scenes[x['scene_token']] for x in read(raw/'sample.json')}
    sensors = {x['token']: x['channel'] for x in read(raw/'sensor.json')}
    calibration = {x['token']: sensors[x['sensor_token']] for x in read(raw/'calibrated_sensor.json')}
    checked = set()
    for x in array_records(raw/'sample_data.json'):
        if x['token'] not in expected:
            continue
        checked.add(x['token'])
        if (samples[x['sample_token']], calibration[x['calibrated_sensor_token']], x['timestamp']) != expected[x['token']]:
            errors.append(['official_exposure_mismatch', x['token']])
    for token in expected.keys()-checked:
        errors.append(['official_exposure_missing', token])
    temporal = read(dataset/'metadata/temporal_sequences.json')
    for sequence in temporal['sequences']:
        rows = [exposures[x] for x in sequence['exposure_ids']]
        identities = {(x['scene'], x['split'], x['camera'], tuple(sorted(x['instance_tokens']))) for x in rows}
        if len(identities) != 1:
            errors.append(['sequence_membership_or_split', sequence['track']])
        gaps = [b['timestamp_us']-a['timestamp_us'] for a, b in zip(rows, rows[1:])]
        if any(g <= 0 or g > temporal['max_gap_us'] for g in gaps):
            errors.append(['sequence_gap', sequence['track']])
    leaks = {kind: {key: sorted(value) for key, value in values.items() if len(value)>1}
             for kind, values in splits.items()}
    return dict(dataset=str(dataset), groups_sha256=hashlib.sha256(groups_path.read_bytes()).hexdigest(),
                groups=len(groups), unique_exposure_pairs=len(exposures), official_exposures_checked=len(checked),
                plans_checked=len(plans), camera_sequences_checked=len(temporal['sequences']),
                identity_counts={k: len(v) for k,v in splits.items()}, split_leaks=leaks, errors=errors,
                passed=not errors and not any(leaks.values()),
                scope='All published metadata and original nuScenes exposure records. Does not certify geometry, action appearance, or asset-payload identity across different IDs.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--raw', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.dataset, args.raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
