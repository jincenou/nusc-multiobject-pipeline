"""Index same-instance cross-camera visibility separately from multi-object groups."""
import argparse
import hashlib
import json
from pathlib import Path


def classify(objects, minimum_pixels=1):
    if minimum_pixels < 1:
        raise ValueError('Minimum visible pixels must be positive')
    by_camera = {}
    multiview = []
    visible = []
    for obj in objects:
        token = obj['instance_token']
        cameras = {v['camera'] for v in obj['observations'] if v['visible_pixels'] >= minimum_pixels}
        if cameras:
            visible.append(token)
        if len(cameras) >= 2:
            multiview.append(token)
        for camera in cameras:
            by_camera.setdefault(camera, []).append(token)
    return dict(same_instance_multiview=bool(multiview), multiview_instances=sorted(multiview),
        multi_object=len(visible) >= 2, visible_instances=sorted(visible),
        multi_object_cameras={camera: sorted(tokens) for camera, tokens in by_camera.items() if len(tokens) >= 2},
        minimum_visible_pixels=minimum_pixels,
        same_camera_does_not_imply_mutual_occlusion=True)


def build(audit, path, minimum_pixels=1):
    tokens = audit['instance_tokens']
    objects = {t: dict(instance_token=t, asset_id=None, observations=[]) for t in tokens}
    cameras = set()
    for view in audit['views']:
        if view['camera'] in cameras:
            raise ValueError('Duplicate physical camera within group')
        cameras.add(view['camera'])
        observations = view['object_visibility']
        if len(observations) != len(tokens) or {o['instance_token'] for o in observations} != set(tokens):
            raise ValueError('Missing or duplicate per-instance observation')
        for observation in observations:
            for field in ['camera', 'sample_data_token', 'timestamp_us']:
                if observation[field] != view[field]:
                    raise ValueError('Per-instance physical exposure differs from view')
            if observation['visible_pixels'] < 0 or observation['unoccluded_in_frame_pixels'] < 0:
                raise ValueError('Negative pixel counts')
            obj = objects[observation['instance_token']]
            if obj['asset_id'] not in (None, observation['asset_id']):
                raise ValueError('Asset identity changes within capture group')
            obj['asset_id'] = observation['asset_id']
            obj['observations'].append(observation)
    values = list(objects.values())
    exposure_id = hashlib.sha256(json.dumps(audit['recipe']['exposures'], separators=(',', ':')).encode()).hexdigest()
    tags = classify(values, minimum_pixels)
    return dict(scene= audit['scene'], split=audit['split'], group_id=path.parent.name,
        temporal=audit['recipe'].get('temporal'),
        physical_capture_group_id=exposure_id, audit=str(path.resolve()),
        audit_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), objects=values, **tags,
        training_quality_certified=audit['training_quality_certified'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--render', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--minimum-pixels', type=int, default=1)
    a = p.parse_args()
    rows = [build(json.loads(path.read_text()), path, a.minimum_pixels)
            for path in sorted(a.render.glob('groups/*/audit.json'))]
    if not rows:
        raise ValueError('No rendered groups with per-instance visibility')
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output/'groups.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    summary = dict(groups=len(rows), physical_capture_groups=len({x['physical_capture_group_id'] for x in rows}),
        same_instance_multiview_groups=sum(x['same_instance_multiview'] for x in rows),
        multi_object_groups=sum(x['multi_object'] for x in rows),
        same_camera_multi_object_groups=sum(bool(x['multi_object_cameras']) for x in rows),
        minimum_visible_pixels=a.minimum_pixels, quality_approval_not_inferred=True)
    (a.output/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    main()
