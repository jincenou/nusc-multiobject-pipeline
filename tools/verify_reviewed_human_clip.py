"""Verify a bounded real human sequence and prepare every changed-view panel.

Uses the existing v9 output and original baked action binding. This does not
allocate retained times, approve images, or publish a dataset.
"""
import argparse
from functools import lru_cache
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


def verify(folder):
    folder = Path(folder).resolve()
    out = folder / 'sequence_review'
    if (out / 'decisions.json').exists():
        raise ValueError('Preserve reviewed evidence; create a new version for changes')
    reserve(folder)
    out.mkdir(exist_ok=True)
    digest = lru_cache(None)(sha)
    manifest = read(folder / 'manifest.json')
    membership = manifest['source_membership_review']
    assert digest(membership['path']) == membership['sha256']
    source = read(membership['path'])
    expected = {r['capture_group_key']: r for r in source['decisions']}
    assert 1 <= len(expected) <= 10
    assert manifest['combination_policy'] == 'all_eligible_once'
    status = read(folder / 'pilot/status.json')
    assert status['state'] == 'finished_candidates'
    assert status['counters']['failed'] == 0
    recipe = read(folder / 'pilot/recipe.json')
    assert recipe['manifest_sha256'] == digest(folder / 'manifest.json')
    assert recipe['additional_subsets'] == 0
    assert recipe['captures_sha256'] == digest(manifest['captures'])
    bundles = {}
    for bundle in manifest['bundles']:
        assert len(bundle['members']) == 1
        member = bundle['members'][0]
        plan = read(member['plan'])
        key = plan['capture_group_key']
        assert key not in bundles
        motion_path = Path(member['motion']) / 'manifest.json'
        motion = read(motion_path)
        link = plan['baked_human_binding']
        assert digest(link['path']) == link['sha256']
        binding = read(link['path'])
        assert digest(binding['runtime']) == binding['runtime_sha256']
        assert digest(Path(binding['asset']) / 'asset.json') == binding['metadata_sha256']
        assert motion['plan_sha256'] == digest(member['plan'])
        assert motion['baked_binding_sha256'] == link['sha256']
        assert motion['runtime_source_hashes']['runtime.npz'] == binding['runtime_sha256']
        assert len(plan['rows']) == len(motion['rows']) == 6
        assert [plan['instance_token']] == expected[key]['eligible_instances']
        for row in plan['rows']:
            m = next(x for x in motion['rows'] if x['camera'] == row['camera'])
            transform, slot = interpolate_alignment(binding['alignment'], row['timestamp_us'],
                binding['reference_from_native'], binding['frame_count'])
            assert m['timestamp_us'] == row['timestamp_us']
            assert abs(m['asset_frame'] - slot) < 1e-7 and abs(row['asset_frame'] - slot) < 1e-7
            assert np.allclose(transform, row['world_from_native'], atol=1e-7)
            assert m['looping'] is False and m['root_subtractions'] == 0
            # v9 releases only explicitly temporary NPZs after successful render.
            # The saved manifest hash still binds the exact rendered payloads.
            if Path(m['path']).exists():
                assert digest(m['path']) == m['sha256']
            else:
                assert member.get('temporary_motion') is True
        bundles[key] = (member, plan, motion_path)
    assert set(bundles) == set(expected)
    audits = list((folder / 'pilot/groups').glob('*/audit.json'))
    assert len(audits) == len(expected)
    panels, groups, seen = [], [], set()
    for path in audits:
        audit = read(path)
        assert verified(path.parent, audit['recipe'])
        matching = [k for k, (_, p, _) in bundles.items()
                    if sorted((v['camera'], v['sample_data_token'], v['timestamp_us']) for v in audit['views']) ==
                       sorted((v['camera'], v['sample_data_token'], v['timestamp_us']) for v in p['rows'])]
        assert len(matching) == 1
        key = matching[0]
        assert key not in seen
        seen.add(key)
        member, plan, motion_path = bundles[key]
        assert audit['instance_tokens'] == expected[key]['eligible_instances']
        assert audit['recipe']['members'] == {plan['instance_token']: dict(
            plan_sha256=digest(member['plan']), motion_sha256=digest(motion_path))}
        for field in ['captures_sha256', 'checkpoint_sha256', 'config_sha256', 'code_sha256', 'local_edit_envelope']:
            assert audit['recipe']['scene_identity'][field] == recipe[field]
        file_count = 0
        visible = []
        for view in audit['views']:
            p = next(r for r in plan['rows'] if r['camera'] == view['camera'])
            assert (view['width'], view['height']) == (1600, 900)
            for entry in view['files'].values():
                with Image.open(path.parent / entry['path']) as im:
                    assert im.size == (1600, 900)
                    im.load()
                file_count += 1
            with Image.open(p['source']) as raw, Image.open(path.parent / view['files']['gt']['path']) as gt:
                assert ImageChops.difference(raw.convert('RGB'), gt.convert('RGB')).getbbox() is None
            if view['projected_visible_pixels'] >= 100:
                visible.append(view['camera'])
                with Image.open(path.parent / view['files']['alpha']['path']) as a, Image.open(path.parent / view['files']['native_actor_alpha']['path']) as b:
                    box = ImageChops.lighter(a.convert('L'), b.convert('L')).point(lambda x: 255 if x > 25 else 0).getbbox()
                assert box
                crop = [max(0, box[0]-45), max(0, box[1]-45), min(1600, box[2]+45), min(900, box[3]+45)]
                panels.append(dict(capture_group_key=key, timestamp_us=expected[key]['timestamp_us'],
                    camera=view['camera'], crop=crop, audit=dict(path=str(path), sha256=digest(path)), files=view['files']))
        assert visible
        groups.append(dict(capture_group_key=key, timestamp_us=expected[key]['timestamp_us'],
            audit=dict(path=str(path), sha256=digest(path)), files_verified=file_count, views_verified=6,
            visible_cameras=visible, original_action_no_extrapolation_verified=True, gt_equals_raw=True))
    panels.sort(key=lambda r: (r['timestamp_us'], r['camera']))
    groups.sort(key=lambda r: r['timestamp_us'])
    sheets = []
    for start in range(0, len(panels), 4):
        rows = panels[start:start+4]
        image = Image.new('RGB', (1500, 360*len(rows)), '#eee')
        draw = ImageDraw.Draw(image)
        for i, row in enumerate(rows):
            for j, role in enumerate(['gt', 'target', 'input']):
                path = Path(row['audit']['path']).parent / row['files'][role]['path']
                with Image.open(path) as im:
                    tile = ImageOps.contain(im.convert('RGB').crop(row['crop']), (490, 320))
                image.paste(tile, (500*j+(490-tile.width)//2, 360*i+35))
                draw.text((500*j+8, 360*i+5), f"{row['timestamp_us']} {row['camera']} {role}", fill='black')
        path = out / f'page{start//4:02d}.jpg'
        image.save(path, quality=96)
        sheets.append(dict(path=str(path), sha256=digest(path)))
    order = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
    overviews = []
    for g in [groups[0], groups[len(groups)//2], groups[-1]]:
        a = read(g['audit']['path'])
        image = Image.new('RGB', (1600, 1440), 'white')
        draw = ImageDraw.Draw(image)
        for j, camera in enumerate(order):
            v = next(x for x in a['views'] if x['camera'] == camera)
            xy = (j%2*800, j//2*480)
            draw.text((xy[0]+8, xy[1]+8), f"{camera} input {v['timestamp_us']}", fill='black')
            with Image.open(Path(g['audit']['path']).parent / v['files']['input']['path']) as im:
                image.paste(im.resize((800, 450)), (xy[0], xy[1]+30))
        path = out / f"six_{g['timestamp_us']}.jpg"
        image.save(path, quality=95)
        overviews.append(dict(path=str(path), sha256=digest(path)))
    report = dict(updated=time.time(), manifest=dict(path=str(folder/'manifest.json'), sha256=digest(folder/'manifest.json')),
        source_membership=membership, groups=groups, sheets=sheets, overviews=overviews,
        verified_groups=len(groups), verified_image_files=sum(g['files_verified'] for g in groups),
        original_action_clock_verified=True, visual_review_pending=True, retained_times_assigned=False,
        worker_supervisor_exit_status_does_not_replace_file_verification=True)
    write(out/'verification.json', report)
    return {k:v for k,v in report.items() if k not in ['groups', 'sheets', 'overviews']}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--clip-root', type=Path, required=True)
    print(verify(p.parse_args().clip_root))
