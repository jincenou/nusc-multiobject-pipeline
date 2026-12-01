"""Verify scoped human pilots and build raw/target/input review sheets.

This does not approve a final member set, allocate retained times, or publish
training data. Visual decisions remain a separate, evidence-bound receipt.
"""
import argparse
from functools import lru_cache
from html import escape
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.source_screening_state import read, write, sha, reserve
from tools.render_object_subsets_v9 import verified
from tools.baked_human_runtime import interpolate_alignment

CAMERAS = {'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
           'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'}


def verify(root):
    root = Path(root).resolve()
    if (root / 'visual_reviews.json').exists():
        raise ValueError('This diagnostic snapshot has visual decisions; keep its evidence immutable and use a new version for changed renders')
    queue_path = root / 'queue.json'
    queue = read(queue_path)
    assert sha(queue['binding_index']['path']) == queue['binding_index']['sha256']
    bindings = {r['asset_id']: r for r in read(queue['binding_index']['path'])['objects']}
    digest = lru_cache(None)(sha)
    results, panels = [], []
    review_dir = root / 'review'
    reserve(root)
    review_dir.mkdir(exist_ok=True)
    for job in queue['jobs']:
        folder = Path(job['manifest']).parent
        result = dict(asset_id=job['asset_id'], scene=job['scene'], verified=False)
        receipt = folder / 'pilot_receipt.json'
        if not receipt.exists():
            result['state'] = 'render_pending'
            results.append(result)
            continue
        outcome = read(receipt)
        if outcome['state'] != 'finished' or outcome['candidate_groups'] != 1:
            result.update(state='defer_render_issue_no_individual_retry', receipt=read(receipt))
            results.append(result)
            continue
        try:
            manifest = read(job['manifest'])
            recipe = read(folder / 'pilot/recipe.json')
            assert recipe['manifest_sha256'] == digest(job['manifest'])
            assert manifest['final_training_group'] is False
            assert manifest['combination_policy'] == 'all_eligible_once'
            assert recipe['additional_subsets'] == 0
            assert len(manifest['bundles']) == len(manifest['bundles'][0]['members']) == 1
            member = manifest['bundles'][0]['members'][0]
            plan = read(member['plan'])
            motion_path = Path(member['motion']) / 'manifest.json'
            motion = read(motion_path)
            binding_row = bindings[job['asset_id']]
            link = plan['baked_human_binding']
            assert link == binding_row['binding']
            assert digest(link['path']) == link['sha256']
            binding = read(link['path'])
            assert digest(binding['runtime']) == binding['runtime_sha256']
            assert digest(Path(binding['asset']) / 'asset.json') == binding['metadata_sha256']
            assert plan['instance_token'] == binding_row['instance_token'] == binding['instance_token']
            assert plan['capture_group_key'] in {c['capture_group_key'] for c in binding_row['supported_real_six_camera_candidates']}
            assert digest(manifest['captures']) == recipe['captures_sha256'] == binding_row['capture_cache']['sha256']
            assert motion['plan_sha256'] == digest(member['plan'])
            assert motion['baked_binding_sha256'] == link['sha256']
            assert len(plan['rows']) == len(motion['rows']) == 6
            assert {r['camera'] for r in plan['rows']} == {r['camera'] for r in motion['rows']} == CAMERAS
            plans = {r['camera']: r for r in plan['rows']}
            for row in motion['rows']:
                p = plans[row['camera']]
                transform, slot = interpolate_alignment(binding['alignment'], p['timestamp_us'], binding['reference_from_native'], binding['frame_count'])
                assert row['timestamp_us'] == p['timestamp_us']
                assert abs(row['asset_frame'] - slot) < 1e-7 and abs(p['asset_frame'] - slot) < 1e-7
                assert np.allclose(transform, p['world_from_native'], atol=1e-7)
                assert row['looping'] is False and row['root_subtractions'] == 0
                assert digest(row['path']) == row['sha256']
            audits = list((folder / 'pilot/groups').glob('*/audit.json'))
            assert len(audits) == 1
            audit_path = audits[0]
            audit = read(audit_path)
            assert verified(audit_path.parent, audit['recipe'])
            assert audit['recipe']['members'] == {plan['instance_token']: dict(plan_sha256=digest(member['plan']), motion_sha256=digest(motion_path))}
            for key in ('captures_sha256', 'checkpoint_sha256', 'config_sha256', 'code_sha256', 'local_edit_envelope'):
                assert audit['recipe']['scene_identity'][key] == recipe[key]
            assert len(audit['views']) == 6 and {v['camera'] for v in audit['views']} == CAMERAS
            file_count = 0
            visible = []
            local_panels = []
            for view in audit['views']:
                p = plans[view['camera']]
                assert (view['width'], view['height']) == (1600, 900)
                assert view['sample_data_token'] == p['sample_data_token']
                assert view['timestamp_us'] == p['timestamp_us']
                for f in view['files'].values():
                    with Image.open(audit_path.parent / f['path']) as im:
                        assert im.size == (1600, 900)
                        im.load()
                    file_count += 1
                with Image.open(p['source']) as raw, Image.open(audit_path.parent / view['files']['gt']['path']) as gt:
                    assert raw.size == gt.size == (1600, 900)
                    assert ImageChops.difference(raw.convert('RGB'), gt.convert('RGB')).getbbox() is None
                if view['projected_visible_pixels'] >= 100:
                    visible.append(dict(camera=view['camera'], visible_pixels=view['projected_visible_pixels']))
                    with Image.open(audit_path.parent / view['files']['alpha']['path']) as a, Image.open(audit_path.parent / view['files']['native_actor_alpha']['path']) as b:
                        bbox = ImageChops.lighter(a.convert('L'), b.convert('L')).point(lambda x: 255 if x > 25 else 0).getbbox()
                    if not bbox:
                        continue
                    bbox = [max(0, bbox[0]-45), max(0, bbox[1]-45), min(1600, bbox[2]+45), min(900, bbox[3]+45)]
                    local_panels.append(dict(asset_id=job['asset_id'], scene=job['scene'], camera=view['camera'], crop=bbox,
                        audit=dict(path=str(audit_path), sha256=digest(audit_path)), files=view['files'],
                        source=dict(path=p['source'], sha256=digest(p['source'])), visible_pixels=view['projected_visible_pixels']))
            assert visible
            panels.extend(local_panels)
            result.update(verified=True, state='files_and_original_exposures_verified_visual_review_pending',
                instance_token=plan['instance_token'], capture_group_key=plan['capture_group_key'],
                audit=dict(path=str(audit_path), sha256=digest(audit_path)),
                files_verified=file_count, views_verified=6, visible_views=visible,
                original_action_no_extrapolation_verified=True, gt_equals_raw=True)
        except (OSError, AssertionError, KeyError, ValueError, TypeError) as exc:
            result.update(state='verification_failed_no_automatic_retry', error=f'{type(exc).__name__}: {exc}')
        results.append(result)
    sheets = []
    for start in range(0, len(panels), 3):
        rows = panels[start:start+3]
        image = Image.new('RGB', (1500, 370*len(rows)), '#e8e8e8')
        draw = ImageDraw.Draw(image)
        for i, row in enumerate(rows):
            for j, key in enumerate(['gt', 'target', 'input']):
                path = Path(row['audit']['path']).parent / row['files'][key]['path']
                with Image.open(path) as im:
                    tile = ImageOps.contain(im.convert('RGB').crop(row['crop']), (490, 330))
                image.paste(tile, (500*j+(490-tile.width)//2, 370*i+35))
                draw.text((500*j+8, 370*i+5), f"{row['asset_id']} {row['scene']} {row['camera']} {key}", fill='black')
            row['sheet'] = str(review_dir / f'page{start//3:02d}.jpg')
        path = review_dir / f'page{start//3:02d}.jpg'
        image.save(path, quality=94)
        sheets.append(dict(path=str(path), sha256=sha(path), assets=[r['asset_id'] for r in rows]))
    index = dict(rows=panels, sheets=sheets, columns=['raw_gt', 'native_target', 'inserted_input'],
        crop='Union of inserted and original native actor alpha, plus 45 pixels context; no image enhancement')
    write(review_dir / 'index.json', index)
    report = dict(updated=time.time(), queue=dict(path=str(queue_path), sha256=sha(queue_path)),
        verified_groups=sum(r['verified'] for r in results), planned_groups=len(results),
        verified_six_camera_views=sum(r.get('views_verified', 0) for r in results),
        verified_image_files=sum(r.get('files_verified', 0) for r in results),
        purpose='Single-capture diagnostic only; not final training combinations', final_published_groups=0,
        review_index=dict(path=str(review_dir/'index.json'), sha256=sha(review_dir/'index.json')), objects=results)
    write(root / 'verification.json', report)
    (review_dir / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>人体回插检查</title><h1>人体回插检查</h1><p>左：原始实拍；中：原重建；右：人体资产回插。裁剪同时覆盖原人与插入人位置。这里只检查单对象，不作为最终训练组合。</p>'+''.join('<p>'+escape(', '.join(s['assets']))+'</p><img style="max-width:100%" src="'+Path(s['path']).name+'">' for s in sheets))
    return {k:v for k,v in report.items() if k != 'objects'}


def record(root, decisions):
    """Bind direct visual decisions to completed, verified diagnostic images."""
    root = Path(root).resolve()
    path = root / 'visual_reviews.json'
    if path.exists():
        raise ValueError('Existing visual decisions are immutable; use a separately versioned review')
    verification = read(root / 'verification.json')
    index_link = verification['review_index']
    assert sha(index_link['path']) == index_link['sha256']
    index = read(index_link['path'])
    verified_rows = {r['asset_id']: r for r in verification['objects'] if r['verified']}
    assert set(decisions) == set(verified_rows)
    rows = []
    for asset_id, (passed, note) in decisions.items():
        assert type(passed) is bool and note.strip()
        row = verified_rows[asset_id]
        assert sha(row['audit']['path']) == row['audit']['sha256']
        views = [p for p in index['rows'] if p['asset_id'] == asset_id]
        assert {p['camera'] for p in views} == {v['camera'] for v in row['visible_views']}
        sheets = [s for s in index['sheets'] if asset_id in s['assets']]
        for sheet in sheets:
            assert sha(sheet['path']) == sheet['sha256']
        rows.append(dict(asset_id=asset_id, scene=row['scene'], instance_token=row['instance_token'],
            capture_group_key=row['capture_group_key'], audit=row['audit'], panels=sheets,
            native_placement_acceptable=passed,
            decision='continue_real_short_sequence_and_joint_membership_validation' if passed else 'defer_without_individual_repair',
            note=note, final_training_approval=False, identity_mask_pose_final_approval=False,
            retained_times_assigned=False, additional_individual_repair_attempts=0))
    result = dict(updated=time.time(), method='Codex direct raw/target/input comparison for every visible camera; no Qwen',
        verification=dict(path=str(root/'verification.json'), sha256=sha(root/'verification.json')),
        review_index=index_link, decisions=rows, reviewed=len(rows),
        placement_acceptable=sum(r['native_placement_acceptable'] for r in rows),
        deferred=sum(not r['native_placement_acceptable'] for r in rows),
        final_training_approved=0, retained_times_assigned=False)
    write(path, result)
    html_path = root / 'review/index.html'
    html = html_path.read_text()
    table = '<h2>逐对象结论</h2><p>通过只表示此诊断时刻的基本回插效果可用；仍需短时序、物理身份去重及完整成员验证。</p><table><tr><th>对象 / 场景</th><th>处理</th><th>原因</th></tr>'
    for row in rows:
        table += '<tr><td>'+escape(row['asset_id']+' / '+row['scene'])+'</td><td>'+('继续短时序验证' if row['native_placement_acceptable'] else '本批跳过，不反复修复')+'</td><td>'+escape(row['note'])+'</td></tr>'
    html_path.write_text(html.replace('<p>左：', table+'</table><p>左：', 1))
    return {k:v for k,v in result.items() if k != 'decisions'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    print(verify(args.root))
