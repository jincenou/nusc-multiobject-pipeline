"""Optional training selectors; never filter or modify published examples."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


def classify(observations, minimum_pixels):
    by_object, by_camera = defaultdict(set), defaultdict(set)
    for row in observations:
        if row['visible_pixels'] >= minimum_pixels:
            by_object[row['instance_token']].add(row['camera'])
            by_camera[row['camera']].add(row['instance_token'])
    return dict(same_instance_multiview=any(len(v) >= 2 for v in by_object.values()),
                multiview_instances=sorted(k for k, v in by_object.items() if len(v) >= 2),
                multi_object=len(by_object) >= 2,
                same_camera_multi_object=any(len(v) >= 2 for v in by_camera.values()),
                visible_cameras_by_instance={k: sorted(v) for k, v in by_object.items()})


def build(dataset, output):
    dataset, output = Path(dataset).resolve(), Path(output)
    if output.exists():
        raise ValueError('Choose a new index directory')
    source = dataset/'metadata/groups.jsonl'
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    groups = [json.loads(line) for line in source.read_text().splitlines()]
    entries, sequences, totals = [], defaultdict(list), Counter()
    for group in groups:
        evidence = dataset/group['object_visibility_evidence']
        if hashlib.sha256(evidence.read_bytes()).hexdigest() != group['audit_sha256']:
            raise ValueError('Published visibility evidence changed')
        audit = json.loads(evidence.read_text())
        exposures = {v['camera']: v for v in group['views']}
        observations = []
        for view in audit['views']:
            physical = exposures[view['camera']]
            if (physical['sample_data_token'], physical['timestamp_us']) != (view['sample_data_token'], view['timestamp_us']):
                raise ValueError('Visibility/exposure mismatch')
            for obj in view['object_visibility']:
                if obj['instance_token'] not in group['members']:
                    raise ValueError('Visibility references an absent member')
                observations.append({**obj, 'exposure_id': physical['exposure_id']})
        selectors = {str(n): classify(observations, n) for n in (1, 100, 1000)}
        for n, selection in selectors.items():
            for flag in ('same_instance_multiview', 'multi_object', 'same_camera_multi_object'):
                totals[n+'px_'+flag] += int(selection[flag])
        temporal = group.get('temporal')
        entry = dict(group_id=group['group_id'], scene=group['scene'], split=group['split'],
                     members=group['members'], observations=observations, selectors=selectors,
                     temporal=temporal, audit_sha256=group['audit_sha256'])
        entries.append(entry)
        if temporal:
            key = (group['scene'], group['split'], temporal['segment_id'],
                   temporal['temporal_variant_id'], tuple(sorted(group['instance_tokens'])))
            sequences[key].append(dict(group_id=group['group_id'], frame_index=temporal['frame_index'],
                                      timestamp_us=temporal['timestamp_us'],
                                      camera_exposures=[dict(camera=v['camera'], timestamp_us=v['timestamp_us'],
                                                            exposure_id=v['exposure_id']) for v in group['views']]))
    tracks = []
    for key, frames in sorted(sequences.items()):
        frames.sort(key=lambda f: (f['timestamp_us'], f['frame_index']))
        tracks.append(dict(scene=key[0], split=key[1], segment_id=key[2], temporal_variant_id=key[3],
                           instance_tokens=list(key[4]), frames=frames,
                           frame_index_gaps=[b['frame_index']-a['frame_index'] for a, b in zip(frames, frames[1:])],
                           time_gaps_us=[b['timestamp_us']-a['timestamp_us'] for a, b in zip(frames, frames[1:])]))
    output.mkdir(parents=True)
    (output/'groups.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in entries))
    (output/'temporal_group_tracks.json').write_text(json.dumps(tracks, indent=2)+'\n')
    summary = dict(dataset=str(dataset), groups_sha256=digest, groups=len(entries), selectors=dict(totals),
                   temporal_tracks=len(tracks), tracks_with_multiple_groups=sum(len(t['frames'])>1 for t in tracks),
                   policy='Optional selectors only, not admission gates. Thresholds count visible rendered pixels. '
                          'Same-camera membership does not prove mutual occlusion. Temporal gaps are explicit; '
                          'no interpolation, looping or extrapolation is introduced.')
    (output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.dataset, args.output), indent=2))
