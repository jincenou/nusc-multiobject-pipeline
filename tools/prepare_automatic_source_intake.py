"""One bounded numerical GT-source intake for previously uncollected identities."""
import argparse
from collections import Counter
import copy
import gzip
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha
from tools.real_instance_identity import canonical_instance,identity_aliases
from tools.raw_source_candidate_policy import size_rejection,reviewed_rejection
from tools.source_obstacle_policy import obstacle_source_block
from tools.vehicle_source_scale_policy import vehicle_scale_block
from tools.build_automatic_capture_admission import pixel_check


def source_view_reasons(entry,scope,rejected_exposures):
    v=entry['view'];token=entry['instance_token'];cat=entry['category'];reasons=[]
    if int(v.get('visibility_token',0))<4:reasons.append('GT_visibility_below_4')
    if v.get('in_frame_fraction',0)<.98:reasons.append('projected_whole_object_truncated')
    if size_rejection(cat,v['bbox_xyxy']):reasons.append('insufficient_native_source_box_pixels')
    if (token,v['sample_data_token']) in rejected_exposures:reasons.append('this_exact_source_was_previously_rejected')
    if reviewed_rejection(entry['scene'],token,v['sample_token'],v['sample_data_token']):reasons.append('explicit_source_feedback_exclusion')
    if obstacle_source_block(token,cat):reasons.append('barrier_subtype_not_admitted')
    if vehicle_scale_block(scope,token,cat,v.get('size_wlh_m')):reasons.append('oversized_vehicle_policy_hold')
    if cat not in {'vehicle.car','vehicle.truck','vehicle.bus.rigid','movable_object.barrier','movable_object.trafficcone'}:
        reasons.append('unsupported_current_automatic_geometry_category')
    return reasons


def enrich(rows):
    raw=Path('/mnt/public_data/nuScenes/v1.0-trainval')
    calibration={r['token']:r for r in read(raw/'calibrated_sensor.json')}
    needed={r['selected_view']['ego_pose_token'] for r in rows};poses={};decoder=json.JSONDecoder()
    with (raw/'ego_pose.json').open() as f:
        buf='';pos=0;done=False
        while needed-poses.keys() and not done:
            chunk=f.read(1024*1024);done=not chunk;buf=buf[pos:]+chunk;pos=0
            while pos<len(buf):
                while pos<len(buf) and buf[pos] in ' \t\r\n[,':pos+=1
                if pos==len(buf) or buf[pos]==']':break
                try:r,end=decoder.raw_decode(buf,pos)
                except json.JSONDecodeError:
                    if done:raise
                    break
                pos=end
                if r['token'] in needed:poses[r['token']]=r
    assert needed==poses.keys()
    for row in rows:
        v=row['selected_view'];sensor=calibration[v['calibrated_sensor_token']];ego=poses[v['ego_pose_token']]
        assert ego['timestamp']==v['timestamp_us']
        v.update(camera_intrinsic=sensor['camera_intrinsic'],sensor_to_ego=sensor,ego_to_world=ego)
        row['source_views']=[copy.deepcopy(v)]
    return len(poses)


def build(fresh,output,pool):
    assert not output.exists() and not pool.exists(),'An input intake is immutable and must not be retried automatically'
    output.mkdir(parents=True);root=fresh.parent;aliases=identity_aliases();physical=lambda t:canonical_instance(t,aliases)
    link=lambda p:dict(path=str(p),sha256=sha(p))
    objects_path=fresh/'object_first_candidates_v1/objects.json.gz';objects=json.loads(gzip.decompress(objects_path.read_bytes()))['objects']
    source_snapshot=read(fresh/'automatic_capture_admission01/execution_snapshot.json');known=set(source_snapshot['admitted'])
    live_holds={physical(r['instance_token']) for r in read(fresh/'deferred_objects.json')['objects']}
    # Preserve the five recent unresolved source/identity observations, including the possible cross-scene duplicate.
    for r in read(fresh/'object_first_candidates_v1/source_gallery01/source_decisions.json')['objects']:
        if r['decision']!='accept':live_holds.add(r['physical_instance_token'])
    rejected_exposures=set();review_refs=[]
    for scene in read(root/'batch50/scope.json')['scenes']:
        path=root/'full_timelines/scenes'/scene/'source_gallery/source_reviews.json'
        if not path.exists():continue
        review=read(path);index_path=Path(review['inventory']);assert sha(index_path)==review['inventory_sha256']
        inventory={r['instance_token']:r for r in read(index_path)['members']};review_refs.append(link(path))
        for row in review['decisions']:
            if row['decision'].startswith('accept'):continue
            for obs in inventory.get(row['instance_token'],{}).get('observations',[]):
                rejected_exposures.add((row['instance_token'],obs['selected_view']['sample_data_token']))
    rank=Counter()
    for frame in json.loads(gzip.decompress((fresh/'automatic_capture_admission01/capture_dispositions.json.gz').read_bytes()))['captures']:
        rank.update(physical(t) for t,o in frame.get('outcomes',{}).items() if o['reason']=='source_input_not_admitted')
    pending=[o for o in objects if o['physical_instance_token'] not in known]
    pending.sort(key=lambda r:(-rank[r['physical_instance_token']],r['physical_instance_token']))
    decisions=[];selected=[];source_hashes={}
    for obj in pending:
        ph=obj['physical_instance_token'];trials=[];chosen=None
        if ph in live_holds:reason='existing_explicit_source_or_identity_hold'
        elif (fresh/'source_instance_jobs'/(ph+'.json')).exists():reason='generation_already_attempted_no_new_producer'
        else:
            reason='no_source_passed_bounded_automatic_checks'
            for entry in obj['best_views']:
                reasons=source_view_reasons(entry,fresh,rejected_exposures);metrics=None
                if not reasons:
                    try:
                        metrics=pixel_check(entry['view'])
                        if metrics['native_crop_std']<15:reasons.append('insufficient_source_contrast')
                        if metrics['native_crop_laplacian_variance']<50:reasons.append('insufficient_source_detail')
                    except (OSError,ValueError) as e:reasons.append('source_decode_error:'+str(e))
                trials.append(dict(source_sample_data_token=entry['view']['sample_data_token'],reasons=reasons,pixel_metrics=metrics))
                if not reasons:
                    chosen=copy.deepcopy(entry);chosen['view']['source_sha256']=metrics['source_sha256'];break
        decision=dict(physical_instance_token=ph,official_bindings=obj['official_bindings'],
            state='automatic_source_candidate_pending_mask' if chosen else 'held_source_input_no_retry',
            reason='GT_whole_view_and_native_pixel_checks_passed' if chosen else reason,trials=trials,
            chosen=chosen,individually_visually_reviewed=False,priority_pending_capture_appearances=rank[ph])
        decisions.append(decision)
        if chosen:
            token=chosen['instance_token'];scene=chosen['scene'];view=chosen['view'];source_hashes[view['source']]=view['source_sha256']
            selected.append(dict(scene=scene,instance_token=token,physical_instance_token=ph,category=chosen['category'],
                review_id=scene+'_'+token,candidate_id=ph,selected_view=view,source_views=[copy.deepcopy(view)],
                source_review_status='automatic_GT_source_candidate_pending_mask',source_admission_mode='automatic_GT_visibility_geometry_and_native_pixels',
                source_review_note='Numerical source proposal only; SAM locality/completeness checks and generated geometry QA remain required. No visual review claimed.',
                asset_action='needs_generation',asset_matches=[],native_actor_expected_from_current_parser=rank[ph]>0,
                native_actor_readiness='target_native_opportunity_index_only',removal_status='separate_execution_check',
                generation_ready=False,insertion_ready=False,obstacle_subtype=None,obstacle_subtype_review=None,
                candidate_capture_ids=obj['capture_ids'],all_candidate_captures_approved=False))
    assert len({r['physical_instance_token'] for r in selected})==len(selected)
    assert not {r['physical_instance_token'] for r in selected}&known
    write(output/'source_decisions.json',dict(objects=decisions,source_index=link(objects_path),previous_exact_source_rejections=review_refs,
        native_pixel_source_hashes=source_hashes,policy=dict(minimum_GT_visibility=4,minimum_in_frame_fraction=.98,
            minimum_source_std=15,minimum_source_laplacian_variance=50,maximum_ranked_views_considered_per_object=6,
            no_per_asset_visual_review=True,no_reuse_of_exact_previously_rejected_views=True),
        limitations='Numerical source screening does not prove semantic shape or segmentation completeness; downstream mask and geometry checks plus small random samples are required.'))
    proof=link(output/'source_decisions.json')
    for row in selected:row['source_review_evidence']=[proof]
    print('ENRICHING',len(selected),'new physical source candidates',flush=True);pose_count=enrich(selected)
    pool.mkdir();write(pool/'selected.json',selected)
    for i in range(8):write(pool/f'gpu{i}/sources.json',selected[i::8])
    write(pool/'segmented_assets.json',[])
    summary=dict(raw_physical_candidates=len(objects),already_collected_source_objects=len(known),new_candidates_considered=len(pending),
        new_automatic_source_candidates=len(selected),held_without_new_mask_attempt=len(pending)-len(selected),
        selected_categories=dict(Counter(r['category'] for r in selected)),
        selected_with_pending_native_opportunities=sum(rank[r['physical_instance_token']]>0 for r in selected),
        held_reason_counts=dict(Counter(t for r in decisions if not r['chosen'] for t in ({r['reason']} if not r['trials'] else {reason for v in r['trials'] for reason in v['reasons']}))),
        selected=link(pool/'selected.json'),source_decisions=proof,unique_ego_poses=pose_count,
        no_old_3D_asset_lookup=True,generation_started=False,mask_checks_pending=True,goal_complete=False)
    write(output/'summary.json',summary);print(json.dumps(summary))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fresh',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--pool',type=Path,required=True)
    a=p.parse_args();build(a.fresh.resolve(),a.output.resolve(),a.pool.resolve())
