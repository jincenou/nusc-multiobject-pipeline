"""Carry source-reviewed people into the existing human pipeline without generation.

Source admission is fixed before bounded lookup of the first-50 prepared identity
bindings. Missing matches are not proof that no historical asset exists. No mask,
pose or asset-quality approval is inferred from this worklist.
"""
import argparse
from collections import Counter
import csv
import html
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.source_screening_state import read, write, sha, reserve
from tools.build_raw_multiobject_demo import load_scene, RUN


def evidence(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def prepare(root):
    root = Path(root).resolve()
    reserve(root)
    review_path = root/'source_review/reviews.json'
    reviews = read(review_path)
    assert reviews['pending'] == 0
    all_rows = {r['scene']+'/'+r['review_id']: r for r in reviews['decisions']}
    accepted = [r for r in reviews['decisions'] if r['decision'] == 'proceed_to_specialized_input_checks']
    # These are visual identity leads, not confirmed aliases. Keep the native
    # scene identities until source images, time and trajectory verify a match.
    leads = [
        ['scene-0356/H006', 'scene-0357/H006', 'scene-0358/H005'],
        ['scene-0356/H007', 'scene-0357/H005', 'scene-0358/H002'],
        ['scene-0356/H008', 'scene-0357/H001', 'scene-0358/H006'],
        ['scene-0356/H009', 'scene-0357/H002', 'scene-0358/H011'],
        ['scene-0356/H012', 'scene-0357/H004'],
        ['scene-0356/H013', 'scene-0357/H003'],
        ['scene-0356/H015', 'scene-0357/H007'],
        ['scene-0357/H013', 'scene-0358/H003'],
        ['scene-0392/H002', 'scene-0393/H001'],
    ]
    groups = [dict(group_id=f'human_identity_lead_{i+1:02d}',
                   status='pending_cross_scene_identity_verification_not_merged',
                   basis='Direct source-sequence visual resemblance in adjacent scenes; requires raw log/time/trajectory check.',
                   members=[dict(scene=all_rows[k]['scene'], review_id=all_rows[k]['review_id'],
                                 instance_token=all_rows[k]['instance_token'], source_decision=all_rows[k]['decision']) for k in keys])
              for i, keys in enumerate(leads)]
    group_by_token = {r['instance_token']: g['group_id'] for g in groups for r in g['members']}
    scope_path = root.parent.parent/'batch50/scope.json'
    binding_index = {}
    prepared_evidence = []
    wanted = {r['instance_token'] for r in reviews['decisions']}
    for name in read(scope_path)['scenes']:
        path = RUN/'scenes'/name/'prepared.json'
        if not path.is_file():
            path = RUN/'extensions/complex_environment30_20261125/scenes'/name/'prepared.json'
        data = read(path)
        prepared_evidence.append(evidence(path))
        for asset in data['assets']:
            if asset.get('instance_token') not in wanted or asset.get('kind', asset.get('category')) != 'human':
                continue
            payload = Path(asset['asset_path'])
            meta_path = Path(asset['metadata'])
            meta = read(meta_path) if meta_path.is_file() else {}
            binding_index.setdefault(asset['instance_token'], []).append(dict(
                asset_id=asset['asset_id'], asset_path=str(payload), payload_present=payload.is_file(),
                metadata=evidence(meta_path) if meta_path.is_file() else None,
                explicit_identity_binding=evidence(path), binding_record=asset,
                runtime_format=meta.get('format'), quality_approved=meta.get('quality_approved', False),
                quality_state=meta.get('quality_state'), playback=meta.get('playback'),
                duration_s=meta.get('duration_s'),
                action='complete_existing_input_quality_and_original_time_alignment',
                reuse_approved=False, original_source_clock_required=True,
                cycle_or_extrapolation_allowed=False))
    scenes = {}
    audits = {}
    objects = []
    verified_native_images = 0
    for row in accepted:
        name = row['scene']
        if name not in scenes:
            scenes[name] = load_scene(name)
            audits[name] = read(row['evidence']['audit'])
        idx = scenes[name]['idx']
        assert sha(row['evidence']['audit']) == row['evidence']['audit_sha256']
        assert sha(row['evidence']['panel']['path']) == row['evidence']['panel']['sha256']
        for image in row['evidence']['panel']['sources']:
            assert sha(image['path']) == image['sha256']
        audit = next(a for a in audits[name]['items'] if a['instance_token'] == row['instance_token'])
        window = audit['best_supporting_window'] or audit['best_other_window']
        observations = []
        for obs in window['observations']:
            sd = idx['sample_data'][obs['sample_data_token']]
            assert sd['timestamp'] == round(obs['timestamp_s']*1e6)
            assert Path(obs['image_path']).resolve() == (Path('/mnt/public_data/nuScenes')/sd['filename']).resolve()
            assert all(idx['sample_annotation'][t]['instance_token'] == row['instance_token'] for t in obs['annotation_tokens'])
            calib = idx['calibrated_sensor'][sd['calibrated_sensor_token']]
            assert idx['sensor'][calib['sensor_token']]['channel'] == window['camera']
            observations.append(dict(obs, timestamp_us=sd['timestamp'], source_sha256=sha(obs['image_path']),
                calibrated_sensor_token=sd['calibrated_sensor_token'], ego_pose_token=sd['ego_pose_token'],
                calibration=calib, ego_pose=idx['ego_pose'][sd['ego_pose_token']],
                mask_path=None, rgba_path=None))
        verified_native_images += len(observations)
        scene = next(s for s in idx['scene'].values() if s['name'] == name)
        token = row['instance_token']
        own_assets = binding_index.get(token, [])
        possible_assets = []
        if token in group_by_token:
            group = next(g for g in groups if g['group_id'] == group_by_token[token])
            possible_assets = [dict(match, annotation_instance_token=m['instance_token'], identity_confirmed=False)
                               for m in group['members'] if m['instance_token'] != token
                               for match in binding_index.get(m['instance_token'], [])]
        objects.append(dict(scene=name, scene_token=scene['token'], log=idx['log'][scene['log_token']],
            review_id=row['review_id'], category=audit['category'], instance_token=token, trajectory_id=token,
            source_review=row, source_review_receipt=evidence(review_path),
            source_window=window, native_source_observations=observations,
            annotation_trajectory=scenes[name]['tracks'][token],
            original_support_us=window['actual_support_us'], planned_retained_capture_ids=[],
            source_support_is_not_dataset_retained_times=True, minimum_objects_if_human_qualified=1,
            maximum_retained_times_per_physical_instance=10,
            matched_existing_assets=own_assets, possible_cross_scene_assets=possible_assets,
            cross_scene_identity_lead=group_by_token.get(token),
            asset_action=('complete_existing_preprocessing_or_quality_review' if own_assets else
                          'resolve_possible_cross_scene_reuse' if possible_assets else
                          'generation_candidate_pending_complete_identity_dedup'),
            dedup_scope='Exact explicit first-50 prepared bindings; cross-scene identity leads pending, not an exhaustive historical negative lookup.',
            generation_ready=False, insertion_ready=False, executable_asset_input=False,
            missing_required_inputs=['tracked_one_person_masks_and_body_accessories_review',
                                     'GVHMR_pose_motion_and_actual_input_identity_review',
                                     'original_asset_time_alignment_or_generation_dedup',
                                     'native_removal_binding_and_reviewed_short_clip_membership'],
            human_pipeline='existing_intake_inputs -> GVHMR -> 4DAnyoneTurbo -> Grid4D -> runtime_adapter',
            individual_failure_action='defer_current_batch_without_repeated_repair'))
    counts = dict(raw_source_reviewed=reviews['reviewed'], source_proceed=len(objects),
        source_rejected=reviews['source_sequences_rejected'], source_pending=reviews['pending'],
        source_proceed_scene_count=len(scenes), verified_native_source_observations=verified_native_images,
        existing_exact_asset_matches=sum(bool(r['matched_existing_assets']) for r in objects),
        asset_actions=dict(Counter(r['asset_action'] for r in objects)),
        pending_cross_scene_identity_groups=len(groups), unique_physical_people_count=None,
        executable_asset_inputs=0, generation_approved=0, insertion_approved=0,
        retained_times_assigned=False, human_singleton_allowed=True)
    write(root/'source_review/handoff.json', dict(summary=counts, objects=objects, identity_leads=groups,
        source_review=evidence(review_path), first50_prepared_identity_evidence=prepared_evidence))
    write(root/'source_review/handoff_summary.json', counts)
    fields=['scene', 'review_id', 'instance_token', 'category', 'asset_action', 'cross_scene_identity_lead',
            'generation_ready', 'insertion_ready', 'executable_asset_input']
    with (root/'source_review/objects.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k:r[k] for k in fields} for r in objects)
    return counts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    print(prepare(parser.parse_args().root))
