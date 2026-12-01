"""Bounded replay of the historical human intake gates for raw demo instances.

Uses upstream geometry and actual-exposure resolution without running its global
ranking or modifying its work directory. A metadata pass is not input approval.
"""
import argparse
import importlib.util
from pathlib import Path
import sys
import hashlib

import numpy as np

from tools.build_raw_multiobject_demo import load_scene, read, write, RAW

HUMAN_ROOT = Path('/mnt/ojc/workplace1/human')


def upstream():
    sys.path.insert(0, str(HUMAN_ROOT))
    spec = importlib.util.spec_from_file_location('historical_human_intake', HUMAN_ROOT / 'intake.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.path.remove(str(HUMAN_ROOT))
    return module


def audit_member(scene, member, exposure_range, intake):
    idx = scene['idx']
    instance = member['instance_token']
    channel_rows = {}
    for ann in scene['tracks'][instance]:
        sample = idx['sample'][ann['sample_token']]
        world = intake.corners(ann)
        for channel, image in scene['groups'][ann['sample_token']].items():
            cs = idx['calibrated_sensor'][image['calibrated_sensor_token']]
            ep = idx['ego_pose'][image['ego_pose_token']]
            c2w = intake.rigid(ep) @ intake.rigid(cs)
            K = np.array(cs['camera_intrinsic'])
            pts = (world-c2w[:3, 3]) @ c2w[:3, :3]
            if pts[:, 2].min() <= .1:
                continue
            q = pts @ K.T
            uv = q[:, :2]/q[:, 2:]
            lo, hi = uv.min(0), uv.max(0)
            w, h = hi-lo
            if h < 100 or w < 20:
                continue
            edge = bool(lo.min() < 4 or hi[0] > image['width']-4 or hi[1] > image['height']-4)
            if lo[0] < -w*.1 or hi[0] > image['width']+w*.1 or lo[1] < -h*.05 or hi[1] > image['height']+h*.05:
                continue
            if not (RAW/image['filename']).is_file():
                continue
            channel_rows.setdefault(channel, []).append(dict(
                timestamp_s=image['timestamp']/1e6, sample_timestamp_s=sample['timestamp']/1e6,
                sample_data_token=image['token'], annotation_token=ann['token'], scene=scene['name'],
                image_path=str(RAW/image['filename']), width=image['width'], height=image['height'],
                bbox_xyxy=np.r_[lo, hi].tolist(), visibility=int(ann['visibility_token']), edge=edge,
                camera_to_world=c2w.tolist(), K=K.tolist(), category=member['category'], object_world=ann))
    windows, failures = [], []
    for channel, rows in channel_rows.items():
        rows.sort(key=lambda r: r['timestamp_s'])
        for start in range(len(rows)-6):
            window = rows[start:start+7]
            dt = np.diff([r['timestamp_s'] for r in window])
            if not ((dt > .35) & (dt < .65)).all():
                continue
            heights = np.array([r['bbox_xyxy'][3]-r['bbox_xyxy'][1] for r in window])
            visible = float(np.mean([r['visibility'] >= 3 for r in window]))
            edge = float(np.mean([r['edge'] for r in window]))
            if np.median(heights) < 140 or visible < .8 or edge > .10:
                continue
            try:
                observations = intake.dense_observations(window, idx['sample_data'], idx['calibrated_sensor'], idx['ego_pose'])
            except ValueError as error:
                failures.append(dict(camera=channel, first_sample_data_token=window[0]['sample_data_token'], reason=str(error)))
                continue
            span = [round(observations[0]['timestamp_s']*1e6), round(observations[-1]['timestamp_s']*1e6)]
            score = float(np.median(np.minimum(heights, 650))/650 + .3*visible - .5*edge - .1*np.std(heights)/np.mean(heights))
            windows.append(dict(instance_token=instance, identity_key='nuscenes:'+instance,
                scene=scene['name'], camera=channel, rank_score=score,
                height_median_px=float(np.median(heights)), visibility_hint_fraction=visible, edge_fraction=edge,
                frames=61, native_frames=len(observations), actual_support_us=span,
                covers_demo_six_exposures=span[0] <= exposure_range[0] and span[1] >= exposure_range[1],
                keyframes=window, observations=observations))
    windows.sort(key=lambda r: r['rank_score'], reverse=True)
    overlapping = [r for r in windows if r['covers_demo_six_exposures']]
    return dict(scene=scene['name'], demo_id=member['demo_id'], instance_token=instance,
                metadata_eligible_windows=len(windows), current_capture_eligible_windows=len(overlapping),
                best_supporting_window=overlapping[0] if overlapping else None,
                best_other_window=windows[0] if windows and not overlapping else None,
                dense_window_failures=failures,
                current_capture_metadata_pass=bool(overlapping),
                source_review_status='pending_human_actual_input_and_motion_review' if overlapping else 'no_historical_intake_window_supporting_demo_capture',
                generation_ready=False, insertion_ready=False,
                reason='Metadata support only; actual masked input, identity, accessories, pose and action checks remain mandatory.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    candidate = read(args.candidate)
    scene, intake = load_scene(candidate['scene']), upstream()
    exposures = [r['timestamp_us'] for r in candidate['exposures']]
    rows = [audit_member(scene, m, [min(exposures), max(exposures)], intake)
            for m in candidate['members'] if m['category'].startswith('human.')]
    result = dict(source_candidate=str(args.candidate), upstream_code=str(HUMAN_ROOT/'intake.py'),
                  upstream_sha256=hashlib.sha256((HUMAN_ROOT/'intake.py').read_bytes()).hexdigest(),
                  output_time_cap=10, asset_construction_support_not_dataset_output_times=True,
                  historical_per_scene_cap_applied=False, items=rows)
    write(args.output, result)
    for r in rows:
        w = r['best_supporting_window']
        print(r['demo_id'], r['instance_token'], r['metadata_eligible_windows'], r['current_capture_eligible_windows'],
              None if not w else (w['camera'], round(w['height_median_px']), w['native_frames']), flush=True)


if __name__ == '__main__':
    main()
