"""CPU-only deduplication proposals and source review for the frozen 84-scene run.

Does not mutate the library, training registries or queue. Projected boxes are
identity screening evidence only, not placement at asynchronous camera times.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.spatial.transform import Rotation


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rot(q):
    return Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]]).as_matrix()


def iou(a, b):
    a, b = np.asarray(a), np.asarray(b)
    area = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return float(area / max(1, np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - area))


def project(ann, calibration, pose, width, height):
    w, length, h = ann['size']
    corners = np.asarray(list(itertools.product([-length/2, length/2], [-w/2, w/2], [-h/2, h/2])))
    world = corners @ rot(ann['rotation']).T + ann['translation']
    rotation = rot(pose['rotation']) @ rot(calibration['rotation'])
    translation = rot(pose['rotation']) @ np.asarray(calibration['translation']) + pose['translation']
    camera = (world - translation) @ rotation
    if (camera[:, 2] <= .2).any():
        return None
    projected = camera @ np.asarray(calibration['camera_intrinsic']).T
    uv = projected[:, :2] / projected[:, 2:]
    lo, hi = np.maximum(uv.min(0), [0, 0]), np.minimum(uv.max(0), [width, height])
    return [*lo.tolist(), *hi.tolist()] if (hi > lo).all() else None


def dedup(run, library, output, manifest_names):
    inventory = read(run/'inventory/inventory.json')['assets']
    jobs = [job for name in manifest_names for job in read(run/name)['jobs']]
    if len({j['scene'] for j in jobs}) != len(jobs):
        raise ValueError('Overlapping scene manifests')
    scenes = {j['scene']: j for j in jobs}
    existing = [x for x in inventory if x['scene'] in scenes]
    unresolved_all = [x for x in existing if 'official_identity_unresolved' in x['errors']]
    vehicles = {'car', 'truck', 'van', 'bus', 'vehicle', 'suv', 'sedan', 'trailer', 'pickup'}
    obstacles = {'cone': 'movable_object.trafficcone', 'barrier': 'movable_object.barrier'}
    unresolved = [x for x in unresolved_all if x['category'] in vehicles | set(obstacles)]
    catalogue = {x['uid']: x for x in read(library/'manifests/asset_library_rigid.json')['assets']}
    grouped = defaultdict(list)
    for row in unresolved:
        grouped[row['scene']].append(row)
    proposals = []
    for scene, assets in grouped.items():
        prepared = read(scenes[scene]['prepared'])
        meta = Path(prepared['data'])/'v1.0-trainval'
        samples = {x['token']: x for x in read(meta/'sample.json')}
        exposures = {Path(x['filename']).name: x for x in read(meta/'sample_data.json')}
        calibrations = {x['token']: x for x in read(meta/'calibrated_sensor.json')}
        poses = {x['token']: x for x in read(meta/'ego_pose.json')}
        categories = {x['token']: x['name'] for x in read(meta/'category.json')}
        instances = {x['token']: categories[x['category_token']] for x in read(meta/'instance.json')}
        annotations = defaultdict(list)
        for ann in read(meta/'sample_annotation.json'):
            annotations[ann['sample_token']].append(ann)
        for asset in assets:
            source = catalogue[asset['asset_id']].get('provenance', {}).get('source', {})
            exposure = exposures.get(Path(source.get('source_image', '')).name)
            record = dict(asset_id=asset['asset_id'], scene=scene, source=source,
                          source_payload_sha256=asset['source_revision'], candidates=[],
                          status='unresolved', identity_verified=False)
            if exposure and source.get('bbox_xyxy'):
                calibration = calibrations[exposure['calibrated_sensor_token']]
                pose = poses[exposure['ego_pose_token']]
                for ann in annotations[exposure['sample_token']]:
                    category = instances[ann['instance_token']]
                    compatible = category.startswith('vehicle.') if asset['category'] in vehicles else category == obstacles[asset['category']]
                    if not compatible:
                        continue
                    box = project(ann, calibration, pose, exposure['width'], exposure['height'])
                    overlap = iou(source['bbox_xyxy'], box) if box else 0
                    if overlap >= .05:
                        record['candidates'].append(dict(instance_token=ann['instance_token'],
                            annotation_token=ann['token'], category=category, bbox_xyxy=box,
                            iou=overlap, sample_data_token=exposure['token'],
                            timestamp_us=exposure['timestamp'],
                            keyframe_time_delta_us=exposure['timestamp']-samples[ann['sample_token']]['timestamp']))
                record['candidates'].sort(key=lambda x: -x['iou'])
                record['candidates'] = record['candidates'][:3]
                if record['candidates']:
                    record['status'] = 'geometric_proposal_requires_visual_identity_review'
            proposals.append(record)
    # Conservative duplicate hold: all plausible overlaps are held, not silently bound.
    held = {x['instance_token'] for p in proposals for x in p['candidates'] if x['iou'] >= .15}
    confirmed = {x['instance_token'] for x in existing if x['instance_token']}
    write(output/'dedup_proposals.json', proposals)
    write(output/'unresolved_all_categories.json', unresolved_all)
    write(output/'existing_assets.json', existing)
    return confirmed, held, proposals


def view_rank(view):
    x1, y1, x2, y2 = view['bbox_xyxy']
    edge = x1 <= 2 or y1 <= 2 or x2 >= 1598 or y2 >= 898
    return (view['in_frame_fraction'] >= .97 and not edge,
            view['visibility_token'] >= 3, min(view['score'], 180000))


def contact_sheets(records, output, prefix, views=False):
    """Display original image crops for review; no synthetic pixels or masks."""
    output.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(records), 12):
        sheet = Image.new('RGB', (1600, 1120), '#20242a')
        draw = ImageDraw.Draw(sheet)
        for offset, row in enumerate(records[start:start+12]):
            x, y = (offset % 4)*400, (offset // 4)*373
            view = row['selected_view']
            with Image.open(view['source']) as raw:
                a, b, c, d = view['bbox_xyxy']
                pad = max(12, .12*max(c-a, d-b))
                box = [max(0, int(a-pad)), max(0, int(b-pad)), min(raw.width, int(c+pad)), min(raw.height, int(d+pad))]
                crop = raw.crop(box).convert('RGB')
                mark = ImageDraw.Draw(crop)
                mark.rectangle([a-box[0], b-box[1], c-box[0], d-box[1]], outline='#00ff88', width=2)
                tile = ImageOps.contain(crop, (394, 300))
                sheet.paste(tile, (x+(400-tile.width)//2, y+60+(300-tile.height)//2))
            draw.text((x+5,y+4), f"{row['review_id']} {row['scene']} {row['category'].split('.')[-1]}", fill='white')
            draw.text((x+5,y+20), row['instance_token'][:16], fill='white')
            draw.text((x+5,y+36), f"{'ACTOR' if row['native_actor_expected_from_current_parser'] else 'REGISTER'} {view['camera']} {round(c-a)}x{round(d-b)}", fill='white')
        sheet.save(output/f'{prefix}_{start//12:02d}.jpg', quality=91)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--library', type=Path, default=Path('/mnt/ojc/workplace1/asset_library'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--manifests', nargs='+', default=['queue_manifest.json'])
    parser.add_argument('--candidates', type=Path, help='Override the original 84-scene candidate file')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    confirmed, held, proposals = dedup(args.run, args.library, output, args.manifests)
    candidates = read(args.candidates or args.run/'asset_supplement/candidates.json')
    groups = defaultdict(list)
    for row in candidates:
        row = dict(row)
        row['dedup_status'] = 'existing_identity' if row['instance_token'] in confirmed else 'hold_possible_existing_asset' if row['instance_token'] in held else 'no_known_duplicate'
        row['selected_view'] = max(row['source_views'], key=view_rank)
        row['source_review_status'] = 'pending_visual_review'
        row['generation_status'] = 'not_started'
        row['insertion_review_status'] = 'not_started'
        group = 'trafficcone' if row['category'].endswith('trafficcone') else row['kind']
        if row['dedup_status'] == 'no_known_duplicate':
            groups[row['scene'], group].append(row)
    shortlist = []
    for (scene, kind), rows in sorted(groups.items()):
        rows.sort(key=lambda x: (view_rank(x['selected_view']), x['native_actor_expected_from_current_parser']), reverse=True)
        shortlist.extend(rows[:2 if kind == 'vehicle' else 1])
    for idx, row in enumerate(shortlist):
        row['review_id'] = f'S{idx:04d}'
    # A small diverse pilot preview, not an automatically approved generation queue.
    pilot = []
    for kind, limit in [('vehicle', 12), ('road_obstacle', 12), ('human', 6)]:
        rows = sorted([x for x in shortlist if x['kind'] == kind], key=lambda x: (x['native_actor_expected_from_current_parser'] if kind != 'road_obstacle' else x['category'].endswith('trafficcone'), view_rank(x['selected_view'])), reverse=True)
        used = set()
        for row in rows:
            if row['scene'] in used:
                continue
            pilot.append(row); used.add(row['scene'])
            if len(used) == limit:
                break
    write(output/'scene_review_candidates.json', shortlist)
    write(output/'pilot_preview.json', pilot)
    contact_sheets(pilot, output/'pilot_sheets', 'pilot')
    contact_sheets([x for x in shortlist if x['kind'] != 'human'], output/'scene_sheets', 'rigid')
    scene_summary = []
    for job in [job for name in args.manifests for job in read(args.run/name)['jobs']]:
        scene = job['scene']; rows = [x for x in shortlist if x['scene'] == scene]
        scene_summary.append(dict(scene=scene, **dict(Counter(x['kind'] for x in rows)),
            expected_actor=sum(x['native_actor_expected_from_current_parser'] for x in rows),
            requires_registration=sum(not x['native_actor_expected_from_current_parser'] for x in rows)))
    with (output/'scene_review_counts.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['scene','vehicle','road_obstacle','human','expected_actor','requires_registration'])
        writer.writeheader(); writer.writerows(scene_summary)
    summary = dict(total_scenes=len(scene_summary), scenes_with_preview=sum(sum(x.get(k,0) for k in ['vehicle','road_obstacle','human'])>0 for x in scene_summary),
        unresolved_existing_assets=len(proposals), geometric_identity_proposals=sum(bool(x['candidates']) for x in proposals),
        possible_existing_instance_holds=len(held), preview_counts=dict(Counter(x['kind'] for x in shortlist)),
        pilot_preview_counts=dict(Counter(x['kind'] for x in pilot)),
        generated_assets=0, insertion_approved_assets=0,
        frozen_queue_sha256=sha(args.run/'queue_manifest.json'),
        manifest_sha256={name:sha(args.run/name) for name in args.manifests},
        library_sha256=sha(args.library/'manifests/asset_library_rigid.json'),
        note='Source shortlist only. No queue/library mutation; proposals are not verified bindings. Camera-time interpolation and owned Gaussians still required before insertion.')
    write(output/'summary.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
