"""Join completed direct source reviews to all real captures of the fixed 50 scenes.

This is a review worklist, never an allocation, asset generation approval or
dataset. Source/instance decisions precede asset lookup. Overlapping proposals
retain ALL admitted source instances: the later allocator must resolve conflicts
without silently dropping an already-budgeted member from a capture.
"""
import argparse
from collections import Counter
import copy
import csv
import gzip
import html
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.source_screening_state import read, write, sha, reserve
from tools.real_instance_identity import identity_aliases, canonical_instance, related_instances, POLICY_PATH as ID_POLICY
from tools.raw_source_candidate_policy import size_rejection, reviewed_rejection
from tools.vehicle_source_scale_policy import vehicle_scale_block
from tools.build_raw_multiobject_demo import load_scene
from tools.build_screened_asset_batch import historical_index, disposition
from tools.supplement_library_dedup import library_index
from tools.asset_version_exclusions import excluded_version
from tools.source_track_policy import policy as track_policy

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT/'experiments/full_frame_20261124'


def evidence(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def valid_source(scene, token, view):
    idx = scene['idx']
    sd = idx['sample_data'][view['sample_data_token']]
    ann = idx['sample_annotation'][view['annotation_token']]
    calib = idx['calibrated_sensor'][sd['calibrated_sensor_token']]
    assert ann['instance_token'] == token == view['instance_token']
    assert view['timestamp_us'] == sd['timestamp']
    assert Path(view['source']).resolve() == (Path('/mnt/public_data/nuScenes')/sd['filename']).resolve()
    assert view['camera'] == idx['sensor'][calib['sensor_token']]['channel']
    assert view['calibrated_sensor_token'] == sd['calibrated_sensor_token']
    assert view['ego_pose_token'] == sd['ego_pose_token']
    assert view['sample_token'] == ann['sample_token']
    assert not size_rejection(view['category'], view['bbox_xyxy'])
    assert not reviewed_rejection(scene['name'], token, view['sample_token'], sd['token'])
    result = copy.deepcopy(view)
    result.update(camera_intrinsic=calib['camera_intrinsic'], sensor_to_ego=calib,
                  ego_to_world=idx['ego_pose'][sd['ego_pose_token']])
    return result


def review_centers(captures, aliases):
    """Schedule coverage reviews; not final clip/member selection or time budget."""
    candidates = [c for c in captures if c['source_admitted_physical_count'] >= track_policy()['minimum_rigid_objects_at_reference']]
    covered, chosen = set(), []
    while candidates:
        def rank(c):
            new = [m for m in c['members'] if canonical_instance(m['instance_token'], aliases) not in covered]
            # Quality is bounded per object; giant projected boxes cannot dominate.
            quality = sum(min(1., m['selected_view']['projected_area_pixels']/60000)
                          * m['selected_view']['in_frame_fraction']
                          * m['selected_view']['visibility_token']/4 for m in new)
            return quality, -c['anchor_timestamp_us']
        center = max(candidates, key=rank)
        ids = {canonical_instance(m['instance_token'], aliases) for m in center['members']}
        if not ids-covered:
            break
        chosen.append(center['capture_group_key'])
        covered |= ids
        candidates.remove(center)
    return sorted(chosen, key=lambda key: next(c['anchor_timestamp_us'] for c in captures if c['capture_group_key']==key))


def adjacent_window(captures, index):
    """One provisional native-adjacent window, <=5 real times, no distant splice."""
    lo = hi = index
    while lo > max(0, index-2) and captures[lo]['anchor_timestamp_us']-captures[lo-1]['anchor_timestamp_us'] <= 200000:
        lo -= 1
    while hi < min(len(captures)-1, index+2) and captures[hi+1]['anchor_timestamp_us']-captures[hi]['anchor_timestamp_us'] <= 200000:
        hi += 1
    # Keep the requested high-quality reference in the middle, including edges.
    radius = min(index-lo, hi-index)
    return captures[index-radius:index+radius+1]


def assemble(root, output):
    root, output = Path(root).resolve(), Path(output).resolve()
    reserve(output); output.mkdir(parents=True, exist_ok=True)
    full = root/'full_timelines'
    scope = read(root/'batch50/scope.json')['scenes']
    contract = read(root.parent.parent/'execution_contract.json')
    assert len(scope) == 50 and len(set(scope)) == 50
    excluded = {r if isinstance(r, str) else r['scene'] for r in contract['excluded_scenes']}
    assert not set(scope)&excluded
    aliases = identity_aliases()
    old_path = root/'batch50/objects.json'
    old = read(old_path)
    batches = {p: {r['instance_token']: r for r in read(Path(p)/'selected.json')}
               for p in sorted({o['preparation_batch'] for o in old})}
    reconstruction = {r['scene']:r for r in read(root.parent/'scope_scan_v1/scope_manifest.json')['records']}
    scan_receipt = {r['scene']:r for r in read(full/'scan_verification.json')['records']}
    cohort, scene_summaries, proposals, input_evidence, newer_exclusions = [], [], [], [], []
    for name in scope:
        reserve(output)
        scene = load_scene(name)
        native_scene = next(s for s in scene['idx']['scene'].values() if s['name']==name)
        log = scene['idx']['log'][native_scene['log_token']]
        old_scene = [o for o in old if o['scene']==name]
        checkpoint = reconstruction[name]['checkpoint']
        assert Path(checkpoint).is_file()
        native_options = [Path(p)/'ownership'/name/'native.json' for p in batches]
        native_path = next((p for p in native_options if p.is_file()),native_options[0])
        native = read(native_path) if native_path.is_file() else {}
        native_valid = (native.get('checkpoint')==checkpoint and Path(checkpoint).stat().st_mtime_ns<=native_path.stat().st_mtime_ns
                        and native.get('actor_position_max_error_m', 1)<1e-5
                        and native.get('actor_rotation_max_error', 1)<1e-5) if native else False
        actors = {a['instance_token']:a for a in native.get('actors',[]) if a['gaussians']>0} if native_valid else {}
        raw_path = full/'scenes'/name/'raw_full_timeline.json.gz'
        assert sha(raw_path) == scan_receipt[name]['payload_sha256']
        raw = json.loads(gzip.decompress(raw_path.read_bytes()))
        review_path = full/'scenes'/name/'source_gallery/source_reviews.json'
        reviews = read(review_path)
        assert reviews['method']=='codex_direct_visual_review_no_qwen'
        assert sha(reviews['inventory'])==reviews['inventory_sha256']
        assert all(sha(p['path'])==p['sha256'] for p in reviews['panels'])
        reviewed = {}
        for decision in reviews['decisions']:
            if decision['decision'] != 'accept_source_pending_mask_dedup_and_binding':
                continue
            obs = decision['selected_observation']
            view = obs['selected_view']
            assert sha(view['source'])==obs['source_sha256']
            assert sha(obs['crop'])==obs['crop_sha256']
            view = dict(view, source_sha256=obs['source_sha256'])
            reviewed[decision['instance_token']] = dict(
                source_origin='additional_full_timeline_source_review', display_id=decision['review_id'],
                selected_view=view, source_views=[view], source_review_evidence=evidence(review_path),
                source_decision=decision, obstacle_subtype=decision.get('obstacle_subtype'), preprocessing_status='segmentation_pending',
                raw_crop_path=obs['crop'], raw_crop_box_xyxy=obs['crop_box_xyxy'])
        for obj in old_scene:
            if obj['batch_disposition'] != 'continue_required_validation':
                continue
            token = obj['instance_token']
            assert token not in reviewed, 'New gallery duplicated an old selected identity'
            selected = batches[obj['preparation_batch']][token]
            sv = selected['selected_view']
            block = vehicle_scale_block(root,token,sv['category'],sv['size_wlh_m'])
            if block:
                newer_exclusions.append(dict(scene=name,instance_token=token,reason=block))
                continue
            reviewed[token] = dict(source_origin='existing_reviewed_center_reused', display_id=obj['demo_id'],
                selected_view=selected['selected_view'], source_views=selected['source_views'],
                source_review_evidence=evidence(Path(obj['preparation_batch'])/'selected.json'),
                existing_work=obj, preprocessing_status='reuse_existing_preprocessing',
                raw_crop_path=selected.get('raw_crop_path'), raw_crop_box_xyxy=selected.get('raw_crop_box_xyxy'))
        for token, row in reviewed.items():
            row['selected_view'] = valid_source(scene, token, row['selected_view'])
            v = row['selected_view']
            assert sha(v['source'])==v['source_sha256']
            assert not vehicle_scale_block(root, token, v['category'], v['size_wlh_m']), (name, token)
            track = scene['tracks'][token]
            times = [scene['idx']['sample'][a['sample_token']]['timestamp'] for a in track]
            actor = actors.get(token)
            row.update(scene=name, scene_token=native_scene['token'], log=log, instance_token=token,
                       physical_instance_token=canonical_instance(token, aliases), track_id=token,
                       category=v['category'], review_id=name+'_'+token, checkpoint=checkpoint,
                       prepared=str(scene['prepared']), metadata=str(scene['meta']),
                       trajectory_support_us=[min(times),max(times)],
                       official_annotation_tokens=[a['token'] for a in track],
                       source_review_status='accepted_for_segmentation_pilot',
                       source_review_note='Direct source review only; capture membership, masks, geometry and joint insertion remain separate.',
                       native_actor_expected_from_current_parser=bool(actor),
                       removal_status=('native_actor_mapping_found_pending_capture_removal_validation' if actor
                                       else 'binding_lookup_pending_not_proof_of_nonremovability'),
                       native_ownership_evidence=evidence(native_path) if native_valid else None,
                       native_actor=None if not actor else {k:actor[k] for k in ['actor_id','instance_token','category','gaussians']},
                       native_trajectory_support_s=[actor['timestamps'][0],actor['timestamps'][-1]] if actor else None,
                       source_only=True, generation_ready=False, insertion_ready=False, retained_times_assigned=False)
            cohort.append(row)
        captures = []
        for original in raw['captures']:
            c = {k:original[k] for k in ['capture_group_key','mode','anchor_sample_data_token','anchor_timestamp_us',
                                        'exposure_span_us','official_sample_token','exposures']}
            assert len(c['exposures'])==6 and len({e['camera'] for e in c['exposures']})==6
            members, unsupported = [], []
            for m in original['members']:
                token = m['instance_token']
                if token not in reviewed:
                    continue
                row = reviewed[token]
                views = [v for v in m['source_views'] if not size_rejection(m['category'],v['bbox_xyxy'])
                         and not reviewed_rejection(name,token,v['sample_token'],v['sample_data_token'])]
                if not views:
                    continue
                support = row['trajectory_support_us']
                if not all(support[0]<=e['timestamp_us']<=support[1] for e in c['exposures']):
                    unsupported.append(token)
                    continue
                views.sort(key=lambda v:v['score'],reverse=True)
                members.append(dict(instance_token=token,physical_instance_token=row['physical_instance_token'],
                                    display_id=row['display_id'],category=m['category'],selected_view=views[0],
                                    source_views=views,capture_visual_decision='pending'))
            c.update(members=members,source_admitted_physical_count=len({m['physical_instance_token'] for m in members}),
                     source_admitted_without_full_exposure_support=unsupported,
                     pending_human_instances=[m['instance_token'] for m in original['members'] if m['category'].startswith('human.')],
                     source_rejected_or_deferred_instances=[m['instance_token'] for m in original['members']
                         if not m['category'].startswith('human.') and m['instance_token'] not in reviewed],
                     final_membership_ready=False,retained=False)
            captures.append(c)
        captures.sort(key=lambda c:c['anchor_timestamp_us'])
        centers = review_centers(captures, aliases)
        indexed = {c['capture_group_key']:i for i,c in enumerate(captures)}
        for center in centers:
            index = indexed[center]; window = adjacent_window(captures,index)
            proposals.append(dict(scene=name,proposal_id=name+':'+center,center_capture_group_key=center,
                center_timestamp_us=captures[index]['anchor_timestamp_us'],
                center_source_admitted_count=captures[index]['source_admitted_physical_count'],
                extra_quality_review_required=captures[index]['source_admitted_physical_count']>6,
                capture_group_keys=[c['capture_group_key'] for c in window],
                actual_anchor_timestamps_us=[c['anchor_timestamp_us'] for c in window],
                physical_instances=sorted({m['physical_instance_token'] for c in window for m in c['members']}),
                overlap_resolution_pending=True, sampling_status='unvalidated_native_adjacent_review_proposal',
                sampling_default_hz=None,retained_times_assigned=False))
        out = output/'scenes'/name/'captures.json.gz';out.parent.mkdir(parents=True,exist_ok=True)
        out.write_bytes(gzip.compress(json.dumps(captures,ensure_ascii=False,separators=(',',':')).encode(),mtime=0))
        scene_summary = dict(scene=name,source_admitted_annotations=len(reviewed),
            new_source_admitted=sum(r['source_origin']=='additional_full_timeline_source_review' for r in reviewed.values()),
            old_source_admitted=sum(r['source_origin']=='existing_reviewed_center_reused' for r in reviewed.values()),
            captures=len(captures),captures_with_three_source_admitted=sum(c['source_admitted_physical_count']>=3 for c in captures),
            maximum_source_admitted_count=max(c['source_admitted_physical_count'] for c in captures),
            coverage_review_centers=len(centers),full_scene_visual_screening_complete=False,
            capture_worklist=evidence(out))
        scene_summaries.append(scene_summary)
        input_evidence.append(dict(scene=name,source_review=evidence(review_path),raw_scan=evidence(raw_path)))
        print(name,len(reviewed),scene_summary['captures_with_three_source_admitted'],len(centers),flush=True)
    # Asset lookup is deliberately after the entire source-first cohort is fixed.
    live, live_evidence = library_index()
    wanted = {t for r in cohort for t in related_instances(r['instance_token'], aliases)}
    history, history_evidence = historical_index(scope,root.parent.parent/'production_packages_v12/queue.json',wanted)
    rules = read(ROOT/'policies/asset_version_exclusions.json')['asset_exclusions']
    registry = RUN/'asset_supplement/source_instance_jobs'
    for row in cohort:
        token = row['instance_token']; matches=[]
        for related in related_instances(token,aliases):
            for original in live.get(related,[])+history.get(related,[]):
                m = dict(copy.deepcopy(original), matched_annotation_instance_token=related)
                # Check each official identity's scene; aliases cannot resurrect
                # a rejected asset payload merely by changing its binding name.
                scenes = {r['scene'] for r in cohort if r['instance_token']==related} | {row['scene']}
                exclusion = next((e for s in scenes if m.get('payload_present') and (e:=excluded_version(
                    s,m['asset_id'],related,m['path'],rules))),None)
                if exclusion:
                    m.update(excluded_version=exclusion,action='excluded_asset_version')
                if not any((x['path'],x['asset_id'],x.get('binding_plan'))==(m['path'],m['asset_id'],m.get('binding_plan')) for x in matches):
                    matches.append(m)
        receipts = [evidence(registry/(t+'.json')) for t in related_instances(token,aliases) if (registry/(t+'.json')).is_file()]
        row.update(asset_matches=matches,generation_receipts=receipts,
                   asset_action=disposition(matches,not history_evidence[row['scene']]['missing']),
                   dedup_evidence=dict(live_library=live_evidence,history=history_evidence[row['scene']],identity_aliases=evidence(ID_POLICY)))
        if row.get('existing_work',{}).get('canonical_package'):
            row['asset_action']='reuse_current_reviewed_asset'
        elif receipts:
            row['asset_action']='resume_or_reuse_existing_generation'
    physical = {r['physical_instance_token'] for r in cohort}
    summary = dict(schema_version=1,scope=evidence(root/'batch50/scope.json'),
        old_center_objects=evidence(old_path),identity_aliases=evidence(ID_POLICY),
        scenes=scene_summaries, source_admitted_annotation_instances=len(cohort),
        known_physical_identities=len(physical),physical_identity_coverage='Only confirmed aliases merged; not a certification of all possible cross-scene identities.',
        source_origins=dict(Counter(r['source_origin'] for r in cohort)),asset_actions=dict(Counter(r['asset_action'] for r in cohort)),
        coverage_review_centers=len(proposals),proposed_windows_may_overlap=True,
        full_scene_visual_screening_complete=False,retained_times_assigned=False,generation_ready=0,
        insertion_ready=0,dataset_groups_published=0,qwen_used=False,
        required_next=['specialized_human_intake','per_capture_visual_membership','sampling_validation',
                       'global_physical_identity_clip_allocation','mask_and_binding_completion','joint_insertion_validation'])
    write(output/'source_cohort.json',cohort)
    write(output/'center_proposals.json',proposals)
    write(output/'input_evidence.json',input_evidence)
    write(output/'newer_policy_exclusions.json',newer_exclusions)
    write(output/'summary.json',summary)
    with (output/'objects.csv').open('w',newline='') as f:
        columns=['scene','display_id','instance_token','physical_instance_token','category','source_origin','asset_action','removal_status','generation_ready']
        writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader()
        writer.writerows({k:r[k] for k in columns} for r in cohort)
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in
        ['scene','source_admitted_annotations','captures_with_three_source_admitted','coverage_review_centers'])+'</tr>' for r in scene_summaries)
    (output/'index.html').write_text('<meta charset="utf-8"><title>50 场景源图与时间轴关联</title>'
        '<h1>50 场景源图与时间轴关联</h1><p>源图已审通过不等于逐时刻回插通过；下表为待视觉审核的共同出现机会。'
        '窗口可以重叠，尚未分配任何保留时刻，也没有新增生成任务。</p>'
        '<p><a href="source_cohort.json">对象与资产记录</a> · <a href="objects.csv">对象 CSV</a> · '
        '<a href="center_proposals.json">短片段审核候选</a></p><table border="1"><tr><th>场景</th><th>源图通过实例</th>'
        '<th>≥3 实例的提议时刻</th><th>覆盖审核参考时刻</th></tr>'+table+'</table>')
    return {k:v for k,v in summary.items() if k!='scenes'}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();print(json.dumps(assemble(a.root,a.output),ensure_ascii=False))
