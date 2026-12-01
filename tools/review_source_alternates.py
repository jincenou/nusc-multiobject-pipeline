"""One bounded source-image alternative pass; never allocate times or run models."""
import copy
import gzip
import json
import math
from pathlib import Path
import shutil
import time

from tools.review_full_timeline_sources import font, write_gallery_html
from tools.source_screening_state import read, write, sha, reserve
from tools.vehicle_source_scale_policy import vehicle_scale_block


def build(root, requested, dest):
    root, dest = Path(root).resolve(), Path(dest).resolve()
    if dest.exists():
        raise ValueError('Preserve existing alternative evidence; do not overwrite')
    from PIL import Image, ImageDraw, ImageOps
    reserve(root)
    dest.mkdir(parents=True)
    archive = dest / 'original_reviews'
    archive.mkdir()
    objects = []
    for scene, ids in requested.items():
        scene_dir = root / 'full_timelines/scenes' / scene
        inventory = read(scene_dir / 'source_gallery/index.json')
        live = scene_dir / 'source_gallery/source_reviews.json'
        reviews = read(live)
        original = archive / (scene + '.json')
        shutil.copy2(live, original)
        scan_path = scene_dir / 'scan.json'
        status = read(scan_path)
        assert sha(status['file']) == status['file_sha256']
        with gzip.open(status['file'], 'rt') as handle:
            scan = json.load(handle)
        for rid in ids:
            old = next(d for d in reviews['decisions'] if d['review_id'] == rid)
            if old['decision'] != 'reject_source' or old.get('alternate_source_evidence') or old.get('alternate_source_checked'):
                raise ValueError('Only previously rejected, unchecked sources may enter one pass')
            member = next(m for m in inventory['members'] if m['review_id'] == rid)
            instance = next(i for i in scan['instances'] if i['instance_token'] == member['instance_token'])
            existing = {o['selected_view']['sample_data_token'] for o in member['observations']}
            options = []
            for obs in instance['observations']:
                view = obs['selected_view']
                x1, y1, x2, y2 = view['bbox_xyxy']
                if (view['sample_data_token'] not in existing and min(x1, y1, 1600-x2, 900-y2) >= 24
                        and x2-x1 >= 300 and y2-y1 >= 170 and view['in_frame_fraction'] >= .99):
                    options.append(obs)
            options.sort(key=lambda o: o['selected_view']['score'], reverse=True)
            chosen = []
            for obs in options:
                if chosen:
                    a, b = chosen[0]['selected_view'], obs['selected_view']
                    if a['camera'] == b['camera'] and abs(a['timestamp_us']-b['timestamp_us']) < 300000:
                        continue
                chosen.append(copy.deepcopy(obs))
                if len(chosen) == 2:
                    break
            for index, obs in enumerate(chosen):
                view = obs['selected_view']
                im = Image.open(view['source']).convert('RGB')
                assert im.size == (1600, 900)
                x1, y1, x2, y2 = view['bbox_xyxy']
                box = [max(0, int(x1)-12), max(0, int(y1)-12), min(1600, int(x2)+12), min(900, int(y2)+12)]
                crop = dest / f'{scene}_{rid}_a{index}.jpg'
                im.crop(box).save(crop, quality=96)
                obs.update(source_sha256=sha(view['source']), crop=str(crop), crop_sha256=sha(crop), crop_box_xyxy=box)
            objects.append(dict(scene=scene, review_id=rid, instance_token=member['instance_token'], category=member['category'],
                original_review=str(original), original_review_sha256=sha(original), live_source_review=str(live),
                scan=str(scan_path), raw_scan_sha256=status['file_sha256'], observations=chosen,
                reason='one_bounded_alternate_source_check_for_previously_truncated_views', retained_times_assigned=False))
    panels = []
    for start in range(0, len(objects), 6):
        subset = objects[start:start+6]
        sheet = Image.new('RGB', (1440, 65+350*math.ceil(len(subset)/2)), '#17212b')
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 10), 'ONE bounded source-alternative pass | source only, not retained times', font=font(23), fill='white')
        for j, row in enumerate(subset):
            x, y = j % 2 * 720, 65+j//2*350
            draw.text((x+8, y+3), row['scene']+' / '+row['review_id']+' '+row['category'], font=font(18), fill='#ffe08c')
            if not row['observations']:
                draw.text((x+20, y+100), 'No eligible in-frame alternative in recorded observations', font=font(18), fill='white')
            for vi, obs in enumerate(row['observations']):
                crop = ImageOps.contain(Image.open(obs['crop']), (350, 240))
                sheet.paste(crop, (x+vi*360+(360-crop.width)//2, y+32+(240-crop.height)//2))
                view = obs['selected_view']; b = view['bbox_xyxy']
                draw.text((x+vi*360+5, y+275), f"a{vi} {b[2]-b[0]:.0f}x{b[3]-b[1]:.0f}px / {view['camera']}", font=font(14), fill='white')
                draw.text((x+vi*360+5, y+300), f"exposure {view['timestamp_us']} us", font=font(13), fill='white')
        path = dest / f'page_{start//6:02d}.jpg'
        sheet.save(path, quality=95)
        panels.append(dict(path=str(path), sha256=sha(path)))
    index = dict(updated=time.time(), method='raw_existing_observations_one_additional_pass_no_reconstruction_or_regeneration',
        source_images_only=True, maximum_new_views_per_instance=2, requested=requested, objects=objects, panels=panels)
    write(dest/'index.json', index)
    return dict(objects=len(objects), views=sum(len(r['observations']) for r in objects), panels=len(panels))


def record(dest, choices):
    """choices: (scene, review_id) -> (view index or None, explicit review reason)."""
    dest = Path(dest).resolve(); index_path = dest/'index.json'; inventory = read(index_path)
    assert set(choices) == {(r['scene'], r['review_id']) for r in inventory['objects']}
    if (dest/'reviews.json').exists():
        raise ValueError('Alternative pass already recorded')
    for panel in inventory['panels']:
        assert sha(panel['path']) == panel['sha256']
    updated, decisions = {}, []
    for row in inventory['objects']:
        assert sha(row['original_review']) == row['original_review_sha256']
        live = row['live_source_review']
        if live not in updated:
            assert sha(live) == row['original_review_sha256'], 'Live evidence changed after this pass was prepared'
            updated[live] = read(live)
        selected, reason = choices[(row['scene'], row['review_id'])]
        current = next(d for d in updated[live]['decisions'] if d['review_id'] == row['review_id'])
        current.setdefault('decision_history', []).append(copy.deepcopy(current))
        if selected is not None:
            obs = row['observations'][selected]; view = obs['selected_view']
            assert sha(view['source']) == obs['source_sha256'] and sha(obs['crop']) == obs['crop_sha256']
            assert view['instance_token'] == current['instance_token']
            root = Path(live).parents[4]
            assert not vehicle_scale_block(root, current['instance_token'], current['category'], view['size_wlh_m'])
            status = read(row['scan'])
            assert sha(status['file']) == row['raw_scan_sha256']
            with gzip.open(status['file'], 'rt') as handle:
                scan = json.load(handle)
            instance = next(i for i in scan['instances'] if i['instance_token'] == row['instance_token'])
            assert any(o['selected_view'] == view and o['capture_group_key'] == obs['capture_group_key'] for o in instance['observations'])
            current.update(decision='accept_source_pending_mask_dedup_and_binding', selected_observation=obs, reason=reason,
                alternate_source_evidence=dict(index=str(index_path), index_sha256=sha(index_path), observation_index=selected, additional_review_rounds=1))
        else:
            current.update(reason=reason, alternate_source_checked=dict(index=str(index_path), index_sha256=sha(index_path), additional_review_rounds=1))
        decisions.append(dict(scene=row['scene'], review_id=row['review_id'], decision='accept_alternate_source' if selected is not None else 'keep_rejected',
            selected_observation_index=selected, reason=reason))
    for live, content in updated.items():
        write(live, content)
        write_gallery_html(Path(live).parent, read(Path(live).parent/'index.json'))
    write(dest/'reviews.json', dict(method='codex_direct_visual_review_no_qwen', index=str(index_path), index_sha256=sha(index_path), panels=inventory['panels'], decisions=decisions))
    accepted = sum(d['decision']=='accept_alternate_source' for d in decisions)
    write(dest/'verification.json', dict(updated=time.time(), index_sha256=sha(index_path), reviewed=len(decisions), accepted=accepted,
        source_identity_and_exposure_verified=True, source_and_crop_hashes_verified=True, retained_times_added=0,
        asset_generation_jobs=0, full_scene_screening_complete=False))
    return dict(reviewed=len(decisions), accepted=accepted)
