"""Recover source inputs for the four deleted, identity-bound vehicle assets."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from prepare_asset_supplement_review import project, rot


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    a = p.parse_args()
    root = a.root.resolve()
    old = root.parent
    out = root / 'asset_recovery'
    records = read(old / 'scenes/scene-0012/prepared.json')['assets']
    removed = read(old / 'consolidated_preparation_20261128/scene1004_cleanup_v1/removed_asset_records.json')
    records += [dict(scene='scene-1004', instance_token=x['provenance']['source']['instance_token'],
                     asset_id=x['uid'], asset_path=str(Path('/mnt/ojc/workplace1/asset_library') / x['source_path'])) for x in removed]
    rows = []
    for i, record in enumerate(records):
        if Path(record['asset_path']).exists():
            raise ValueError('Original asset now exists; reuse it instead: ' + record['asset_path'])
        scene, token = record['scene'], record['instance_token']
        prepared = read(root / 'scenes' / scene / 'prepared.json')
        data = Path(prepared['data'])
        meta = data / 'v1.0-trainval'
        lookup = lambda name: {x['token']: x for x in read(meta / (name + '.json'))}
        calibration, poses, sensors = lookup('calibrated_sensor'), lookup('ego_pose'), lookup('sensor')
        scene_row = read(meta / 'scene.json')[0]
        exposures = defaultdict(list)
        for sd in read(meta / 'sample_data.json'):
            cal = calibration[sd['calibrated_sensor_token']]
            if sd['is_key_frame'] and sensors[cal['sensor_token']]['modality'] == 'camera':
                exposures[sd['sample_token']].append(sd)
        candidates = []
        for ann in read(meta / 'sample_annotation.json'):
            if ann['instance_token'] != token:
                continue
            for sd in exposures[ann['sample_token']]:
                cal, ego = calibration[sd['calibrated_sensor_token']], poses[sd['ego_pose_token']]
                box = project(ann, cal, ego, sd['width'], sd['height'])
                if box is None:
                    continue
                x1, y1, x2, y2 = box
                if x1 < 3 or y1 < 3 or x2 > sd['width'] - 3 or y2 > sd['height'] - 3:
                    continue
                if (x2-x1)*(y2-y1) < 1500 or min(x2-x1, y2-y1) < 24 or int(ann['visibility_token']) < 3:
                    continue
                camera = sensors[cal['sensor_token']]['channel']
                source = str((data / sd['filename']).resolve())
                c2w = np.eye(4)
                c2w[:3, :3] = rot(ego['rotation']) @ rot(cal['rotation'])
                c2w[:3, 3] = rot(ego['rotation']) @ np.asarray(cal['translation']) + ego['translation']
                candidates.append(dict(camera=camera, source=source, sample_data_token=sd['token'],
                    timestamp_us=sd['timestamp'], sample_token=ann['sample_token'], annotation_token=ann['token'],
                    bbox_xyxy=box, bbox_width=x2-x1, bbox_height=y2-y1,
                    visibility_token=int(ann['visibility_token']), in_frame_fraction=1.,
                    score=(x2-x1)*(y2-y1), camera_intrinsic=cal['camera_intrinsic'],
                    camera_to_world=c2w.tolist(), native_size_lwh_m=[ann['size'][1],ann['size'][0],ann['size'][2]]))
        candidates.sort(key=lambda x: (x['visibility_token'], x['score']), reverse=True)
        if not candidates:
            raise ValueError('No usable original view for ' + token)
        best = candidates[0]
        alternate = next((x for x in candidates[1:] if x['camera'] != best['camera'] and x['score'] >= best['score']*.35), None)
        if alternate is None:
            alternate = next((x for x in candidates[1:] if abs(x['timestamp_us']-best['timestamp_us']) >= 500000), None)
        views = [best] + ([alternate] if alternate else [])
        row = dict(review_id=f'RESTORE{i:02d}', scene=scene, scene_token=scene_row['token'], instance_token=token,
                   previous_asset_id=record['asset_id'], previous_deleted_payload=record['asset_path'],
                   category='vehicle.car', kind='vehicle', selected_view=best, source_views=views,
                   native_actor_expected_from_current_parser=True,
                   source_review_status='pending_visual_review',
                   source_review_note='Exact previously bound official instance; freshly checked raw views required.')
        rows.append(row)
    write(out / 'source_candidates.json', rows)
    sheet = Image.new('RGB', (1200, len(rows)*300), '#eeeeee')
    draw = ImageDraw.Draw(sheet)
    for i, row in enumerate(rows):
        for j, view in enumerate(row['source_views']):
            with Image.open(view['source']) as im:
                x1,y1,x2,y2=view['bbox_xyxy'];pad=max(20,.12*max(x2-x1,y2-y1))
                crop=im.crop((max(0,int(x1-pad)),max(0,int(y1-pad)),min(im.width,int(x2+pad)),min(im.height,int(y2+pad)))).convert('RGB')
                tile=ImageOps.contain(crop,(585,260))
                sheet.paste(tile,(j*600+(600-tile.width)//2,i*300+30+(260-tile.height)//2))
            draw.text((j*600+4,i*300+5),f"{row['review_id']} {row['scene']} {view['camera']} {round(x2-x1)}x{round(y2-y1)}",fill='black')
    sheet.save(out / 'source_review.jpg', quality=93)
    write(out / 'recovery_inventory.json', dict(assets=len(rows), scenes=sorted({x['scene'] for x in rows}),
        reuse_existing_payloads=0, reason='Deleted PLY files are unavailable; raw nuScenes images and exact instance bindings remain.',
        selected_sources=[dict(review_id=x['review_id'], scene=x['scene'], instance_token=x['instance_token'],
            source_sha256=hashlib.sha256(Path(x['selected_view']['source']).read_bytes()).hexdigest()) for x in rows]))
    print(json.dumps(dict(output=str(out), assets=len(rows))))


if __name__ == '__main__':
    main()
