"""Verify all rigid diagnostics, sample visual evidence, and record scoped reviews."""
import argparse
from collections import defaultdict
from functools import lru_cache
import math
from pathlib import Path
import random
import sys
import time

from PIL import Image, ImageChops, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.source_screening_state import read, write, sha, reserve

CAMERAS = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT',
           'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
POLICY = ROOT / 'policies/generated_dataset_visual_sampling.json'
RAW = Path('/mnt/public_data/nuScenes')


def prepare(batch):
    batch = Path(batch).resolve()
    output = batch / 'sampled_insertion_review'
    assert not (output / 'selection.json').exists(), 'Preserve issued sample and evidence'
    output.mkdir(exist_ok=True)
    reserve(output)
    policy = read(POLICY)
    audits = sorted((batch / 'insertions').glob('*/render/audit.json'))
    assert audits
    wanted = {v['sample_data_token'] for p in audits for v in read(p)['views']}
    official = {v['token']: v for v in read(RAW / 'v1.0-trainval/sample_data.json') if v['token'] in wanted}
    assert set(official) == wanted
    samples = {v['token']: v for v in read(RAW / 'v1.0-trainval/sample.json')}
    scenes = {v['token']: v['name'] for v in read(RAW / 'v1.0-trainval/scene.json')}
    digest = lru_cache(None)(sha)
    verified, failed = [], []
    for path in audits:
        try:
            audit = read(path); plan = read(audit['plan'])
            motion_path = path.parent.parent / 'motion/manifest.json'
            motion = read(motion_path)
            assert digest(audit['plan']) == audit['plan_sha256'] == motion['plan_sha256']
            assert digest(motion_path) == audit['motion_manifest_sha256']
            token = audit['instance_token']
            assert token == plan['instance_token'] == audit['actor']['instance_token']
            assert len(audit['views']) == len(plan['rows']) == len(motion['rows']) == 6
            assert {v['camera'] for v in audit['views']} == set(CAMERAS)
            plans = {v['camera']: v for v in plan['rows']}
            motions = {v['camera']: v for v in motion['rows']}
            assert set(plans) == set(motions) == set(CAMERAS)
            count = 0
            for view in audit['views']:
                p = plans[view['camera']]; m = motions[view['camera']]
                sd = official[view['sample_data_token']]
                assert view['sample_data_token'] == p['sample_data_token']
                assert view['timestamp_us'] == p['timestamp_us'] == m['timestamp_us'] == sd['timestamp']
                assert view['asset_frame'] == p['asset_frame'] == m['asset_frame']
                assert view['world_from_native'] == p['world_from_native']
                assert scenes[samples[sd['sample_token']]['scene_token']] == audit['scene']
                assert sd['filename'].split('/')[1] == view['camera']
                assert digest(m['path']) == m['sha256']
                assert view['restoration_max_error'] == 0
                assert {'input', 'target', 'gt', 'alpha', 'removed'} <= set(view['files'])
                for entry in view['files'].values():
                    file = path.parent / entry['path']
                    assert digest(file) == entry['sha256']
                    with Image.open(file) as im:
                        assert im.size == (1600, 900)
                        im.load()
                    count += 1
                with Image.open(RAW / sd['filename']) as raw, Image.open(path.parent / view['files']['gt']['path']) as gt:
                    assert ImageChops.difference(raw.convert('RGB'), gt.convert('RGB')).getbbox() is None
            verified.append(dict(asset=path.parent.parent.name, scene=audit['scene'], instance_token=token,
                capture_group_key=audit['capture_group_key'], audit=dict(path=str(path), sha256=digest(path)),
                plan=dict(path=audit['plan'], sha256=digest(audit['plan'])), files_verified=count,
                official_exposures_verified=6, raw_gt_pixels_equal=True))
        except (OSError, ValueError, KeyError, AssertionError, TypeError) as exc:
            failed.append(dict(audit=str(path), error=f'{type(exc).__name__}: {exc}', automatic_retry=False))
    groups = defaultdict(list)
    for row in verified:
        groups[row['scene']].append(row)
    sampling = policy['visual_sampling']; rng = random.Random(sampling['seed'])
    chosen = []
    panel_index = read(batch / 'insertion_review/index.json') if (batch / 'insertion_review/index.json').exists() else []
    for scene, rows in sorted(groups.items()):
        n = min(len(rows), max(sampling['minimum_groups_per_scene'], math.ceil(sampling['fraction'] * len(rows))))
        for row in sorted(rng.sample(rows, n), key=lambda x: x['asset']):
            audit = read(row['audit']['path']); views = {v['camera']: v for v in audit['views']}
            sheet = Image.new('RGB', (1600, 1030), '#eeeeee'); draw = ImageDraw.Draw(sheet)
            draw.text((8, 5), row['asset'] + ' | each row: raw GT / inserted input', fill='black')
            for i, camera in enumerate(CAMERAS):
                x = (i % 2) * 800; y = 30 + (i // 2) * 330
                draw.text((x + 5, y), camera, fill='black')
                for j, name in enumerate(['gt', 'input']):
                    with Image.open(Path(row['audit']['path']).parent / views[camera]['files'][name]['path']) as im:
                        sheet.paste(im.convert('RGB').resize((400, 225)), (x + j * 400, y + 25))
            dest = output / (row['asset'] + '_six.jpg'); sheet.save(dest, quality=94)
            panels = [dict(path=str(dest), sha256=sha(dest), scope='all_six_camera_gt_input')]
            panels += [dict(path=p['panel'], sha256=sha(p['panel']), camera=p['camera'])
                       for p in panel_index if p['asset'] == row['asset']]
            chosen.append(dict(row, panels=panels))
    result = dict(updated=time.time(), policy=dict(path=str(POLICY), sha256=sha(POLICY)),
        method='seeded_uniform_random_per_scene', seed=sampling['seed'], verified_objects=len(verified),
        verified_files=sum(r['files_verified'] for r in verified), verified_exposures=6 * len(verified),
        verified=verified, failed=failed, selected=chosen, selected_objects=len(chosen),
        visual_acceptance_complete=False, final_membership_approved=False, retained_times_assigned=False,
        published_groups_added=0)
    write(output / 'selection.json', result)
    return {k: v for k, v in result.items() if k not in ['verified', 'selected']}


def record(batch, decisions):
    output = Path(batch).resolve() / 'sampled_insertion_review'
    assert not (output / 'decisions.json').exists()
    selection_path = output / 'selection.json'; selection = read(selection_path)
    assert sha(selection['policy']['path']) == selection['policy']['sha256']
    assert set(decisions) == {r['asset'] for r in selection['selected']}
    for row in selection['selected']:
        decision = decisions[row['asset']]
        assert type(decision['acceptable']) is bool and decision['note'].strip()
        assert decision['viewed_panels'] == [p['path'] for p in row['panels']]
        assert all(sha(p['path']) == p['sha256'] for p in row['panels'])
    assert all(sha(r['audit']['path']) == r['audit']['sha256'] for r in selection['verified'])
    all_passed = all(v['acceptable'] for v in decisions.values()) and not selection['failed']
    receipt = dict(updated=time.time(), selection=dict(path=str(selection_path), sha256=sha(selection_path)),
        directly_viewed_objects=len(decisions), all_file_metadata_checks_complete=True,
        sampled_batch_acceptable_pending_joint_validation=all_passed, decisions=decisions,
        unsampled_objects_not_claimed_individually_viewed=True, expansion_required=not all_passed,
        final_membership_approved=False, retained_times_assigned=False, published_groups_added=0,
        method='random_visual_spotcheck_plus_full_deterministic_verification_no_qwen')
    write(output / 'decisions.json', receipt)
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--decisions', type=Path)
    args = parser.parse_args()
    result = record(args.batch, read(args.decisions)) if args.decisions else prepare(args.batch)
    print({k: v for k, v in result.items() if k != 'decisions'})
