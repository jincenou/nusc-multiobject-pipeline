"""Verify and expose preserved inputs for already source-selected human identities.

Reads only the selected instances' legacy records. No legacy VLM result grants
admission, no failed input is regenerated, and no asset is modified.
"""
import argparse
from collections import Counter
import json
import html
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.source_screening_state import read, write, sha, reserve
from tools.build_raw_multiobject_demo import font

WORK = Path('/mnt/ojc/workplace1/asset_work/human_nuscenes100_20261026')


def ev(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def video_samples(path, slots):
    import cv2
    from PIL import Image
    cap = cv2.VideoCapture(str(path))
    selected = {}
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if count in slots:
            selected[count] = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        count += 1
    cap.release()
    assert count == 61 and len(selected) == len(slots), (path, count)
    return selected


def prepare(handoff_path, output):
    from PIL import Image, ImageDraw, ImageOps
    import numpy as np
    output = Path(output).resolve();reserve(output);output.mkdir(parents=True, exist_ok=True)
    handoff = read(handoff_path)
    selection_path = WORK/'selection.json'
    selection = {r['instance_token']: r for r in read(selection_path)['items']}
    wanted = {r['instance_token'] for r in handoff['objects']}
    assert len(wanted) == len(handoff['objects'])
    rows = []
    slots = [0, 10, 20, 30, 40, 50, 60]
    for source in handoff['objects']:
        token = source['instance_token'];old = selection.get(token)
        row = dict(scene=source['scene'], review_id=source['review_id'], instance_token=token,
                   source_window_us=source['original_support_us'],
                   source_review=source['source_review_receipt'], history_id=old['id'] if old else None,
                   asset_matches=source['matched_existing_assets'], possible_cross_scene_assets=source['possible_cross_scene_assets'],
                   input_visual_approved=False, geometry_approved=False, insertion_ready=False,
                   state='new_identity_needs_input_preparation' if not old else 'prior_input_record_needs_lookup', evidence=[])
        if not old:
            rows.append(row);continue
        identity = old['id'];clip = WORK/'inputs'/identity/'clip0'
        row['historical_selection'] = dict(old)
        for path in [WORK/'review'/(identity+'_admission.json'), WORK/'review'/(identity+'_generation_exclusion.json'),
                     WORK/'reports'/(identity+'_input_retired.json')]:
            if path.is_file():
                row['evidence'].append(ev(path))
        required = [clip/'native.json', clip/'inputs/frame_mapping.json', clip/'inputs/main.mp4',
                    clip/'inputs/cameras.npz', clip/'segmentation/target_masks.npz', clip/'segmentation/manifest.json',
                    clip/'motion_pair/projection_comparison.mp4', clip/'motion_pair/comparison.json',
                    WORK/'review'/(identity+'_instances.json'), WORK/'temporal'/(identity+'.json')]
        row['missing_files'] = [str(p) for p in required if not p.is_file()]
        if row['missing_files']:
            row['state'] = 'prior_inputs_missing_or_retired_no_automatic_regeneration'
            rows.append(row);continue
        try:
            native = read(required[0]);mapping = read(required[1]);segmentation = read(required[5]);pose = read(required[7])
            instance = read(required[8]);temporal = read(required[9])
            for file in required:
                row['evidence'].append(ev(file))
            assert mapping['video_sha256'] == sha(required[2]) == instance['source_sha256'] == pose['input_sha256']
            assert mapping['camera_npz_sha256'] == sha(required[3])
            assert segmentation['mask_sha256'] == sha(required[4]) == instance['mask_sha256']
            assert pose['video_sha256'] == sha(required[6])
            for path, expected in temporal['source_sha256'].items():
                assert sha(path) == expected
                row['evidence'].append(ev(path))
            request = WORK/'outputs'/identity/'generation/.4danyone-request.json'
            if source['matched_existing_assets']:
                assert request.is_file()
                req = read(request)
                assert req['source']['sha256'] == sha(required[2])
                row['evidence'].append(ev(request))
            assert old['instance_token'] == token and old['scene'] == source['scene']
            with np.load(required[3], allow_pickle=False) as z:
                assert z['K_input'].shape == (61, 3, 3)
                np.testing.assert_allclose(z['source_relative_exposure_seconds'], np.arange(61)/25, atol=1e-6)
            with np.load(required[4], allow_pickle=False) as z:
                assert len(z['masks']) == 61
            row['automatic_input_evidence'] = dict(one_person_every_sample=instance['one_person_every_sample'],
                first_opaque_fraction=instance['first_opaque_fraction'], median_opaque_fraction=instance['median_opaque_fraction'],
                opacity_admission=instance['opacity_admission'], temporal_decision=temporal['diagnosis']['decision'],
                legacy_checks_do_not_replace_current_direct_review=True)
            frames = mapping['frames'];assert len(frames) == 61
            raw_frames = native['frames']
            for f in raw_frames:
                assert sha(f['raw_source_path']) == f['raw_source_sha256']
            row['legacy_source_window_us'] = [raw_frames[0]['frame_timestamp_micros'],
                raw_frames[0]['frame_timestamp_micros']+round(frames[-1]['source_relative_exposure_seconds']*1e6)]
            current = row['source_window_us'];old_range = row['legacy_source_window_us']
            row['current_review_window_overlap_us'] = max(0, min(current[1],old_range[1])-max(current[0],old_range[0]))
            inputs = video_samples(required[2], slots);projections = video_samples(required[6], slots)
            panel = Image.new('RGB', (1470, 760), '#17212b');draw = ImageDraw.Draw(panel)
            draw.text((8,5), f'{source["scene"]} {source["review_id"]} / {identity} | raw / actual input / pose overlay', font=font(20), fill='white')
            for j, slot in enumerate(slots):
                frame = frames[slot];src = raw_frames[frame['left_native_index']]
                original = Image.open(src['raw_source_path']).convert('RGB').crop(src['crop_xyxy'])
                overlay = projections[slot];overlay = overlay.crop((overlay.width//2, 0, overlay.width, overlay.height))
                for k, image in enumerate([original, inputs[slot], overlay]):
                    small = ImageOps.contain(image, (202, 225))
                    panel.paste(small, (j*210+(210-small.width)//2, 38+k*233))
                draw.text((j*210+8,738), f'{slot/25:.2f}s / f{slot}', font=font(15), fill='white')
            path = output/(identity+'.jpg');panel.save(path, quality=94)
            row['panel'] = ev(path);row['state'] = 'verified_preserved_input_pending_direct_review'
        except (AssertionError, KeyError, ValueError, OSError) as error:
            row['state'] = 'input_provenance_or_availability_problem_defer_without_repair'
            row['error'] = type(error).__name__+': '+str(error)
        rows.append(row)
        print(identity, row['state'], flush=True)
    panels = [r for r in rows if r.get('panel')]
    pages = []
    for start in range(0,len(panels),2):
        selected = panels[start:start+2];image = Image.new('RGB', (1470,len(selected)*760))
        for i,r in enumerate(selected):image.paste(Image.open(r['panel']['path']), (0,i*760))
        path = output/f'page_{start//2:02d}.jpg';image.save(path,quality=96)
        pages.append(dict(**ev(path),members=[r['history_id'] for r in selected]))
    result = dict(source_handoff=ev(handoff_path), historical_selection=ev(selection_path), objects=rows, pages=pages,
        counts=dict(Counter(r['state'] for r in rows)), all_objects=len(rows), no_qwen_used=True,
        source_selection_precedes_history_lookup=True, generation_started=False, insertion_approved=0)
    write(output/'index.json', result)
    return result['counts']


def record(output, decisions):
    output=Path(output).resolve();index_path=output/'index.json';index=read(index_path)
    available={r['history_id']:r for r in index['objects'] if r.get('panel')}
    path=output/'reviews.json'
    previous=read(path) if path.exists() else dict(index=ev(index_path),decisions=[])
    assert previous['index']['sha256']==sha(index_path)
    rows={r['history_id']:r for r in previous['decisions']}
    for identity,(decision,note) in decisions.items():
        assert identity in available and identity not in rows
        assert decision in {'proceed_to_asset_geometry_and_native_insertion_pilot','defer_current_batch_input_quality'}
        row=available[identity]
        for evidence in row['evidence']+[row['panel']]:assert sha(evidence['path'])==evidence['sha256']
        auto=row['automatic_input_evidence']
        if decision.startswith('proceed'):
            assert auto['one_person_every_sample'] and auto['opacity_admission']
            assert auto['temporal_decision']=='keep_full'
        rows[identity]=dict(history_id=identity,scene=row['scene'],review_id=row['review_id'],
            instance_token=row['instance_token'],decision=decision,note=note,panel=row['panel'],
            source_input_pose_review_passed=decision.startswith('proceed'),
            legacy_supported_window_us=row['legacy_source_window_us'],
            asset_geometry_approved=False,insertion_approved=False,retained_times_assigned=False,
            method='codex_direct_7_time_raw_input_pose_comparison_with_verified_legacy_temporal_checks_no_qwen')
    previous['decisions']=[rows[k] for k in sorted(rows)]
    previous['summary']=dict(reviewed=len(rows),input_pose_passed=sum(r['source_input_pose_review_passed'] for r in rows.values()),
        input_quality_deferred=sum(not r['source_input_pose_review_passed'] for r in rows.values()),
        pending=len(available)-len(rows),asset_geometry_approved=0,insertion_approved=0)
    write(path,previous)
    table=''.join('<tr><td><a href="'+Path(r['panel']['path']).name+'">'+r['scene']+'/'+r['review_id']+' / '+r['history_id']+'</a></td><td>'+
        ('输入与姿态检查通过，待资产与回插检查' if r['source_input_pose_review_passed'] else '本批跳过，不反复修补')+'</td><td>'+html.escape(r['note'])+'</td></tr>' for r in previous['decisions'])
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>人体已有输入复核</title>'
        '<style>body{font:16px system-ui;margin:28px;max-width:1500px}table{border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #ccc}img{max-width:100%}</style>'
        '<h1>源对象选定后的已有输入复核</h1><p>原图、实际白底分割输入、GVHMR 投影逐对象对照；没有重新调用 Qwen。此阶段不替代资产整体形状或最终回插验收。只在原始动作时间范围内安排最多 10 个真实时刻。</p>'
        '<p>'+html.escape(str(previous['summary']))+'</p><p><a href="reviews.json">审核记录</a> · <a href="index.json">79 个候选的历史匹配及文件核验</a></p>'
        '<table><tr><th>对象及对照图</th><th>结论</th><th>说明</th></tr>'+table+'</table>')
    return previous['summary']


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--handoff',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    a=parser.parse_args();print(prepare(a.handoff,a.output))
