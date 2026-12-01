"""Batch target-view checks and complete singleframe membership over fixed raw GT."""
import argparse
from collections import Counter
import copy
import fcntl
import gzip
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha,capture_identity,validate_plan
from tools.real_instance_identity import canonical_instance,identity_aliases
from tools.raw_source_candidate_policy import size_rejection,reviewed_rejection
from tools.capture_execution_membership import effective_frames,validate_current_asset_holds
from tools.run_rigid_dataset_pipeline import validate_queue
from tools.fresh_generation_results import final_failed_rows
from tools.capture_queue_revocation import revoked_queue
from tools.native_support_selection import effective_native_root


def eligible_views(scene,member):
    """Object shape was admitted at its source; assess visibility at this target."""
    views=[]
    for v in member.get('source_views',[member['selected_view']]):
        if (int(v.get('visibility_token',0)) < 3 or v.get('in_frame_fraction',0) < .90
                or size_rejection(member['category'],v['bbox_xyxy'])
                or reviewed_rejection(scene,member['instance_token'],v['sample_token'],v['sample_data_token'])):
            continue
        views.append(v)
    return sorted(views,key=lambda v:v['score'],reverse=True)


def classify_member(token,physical,views,context):
    """Never call an unresolved source, generation or binding failure a pass."""
    if not views:return 'excluded','target_view_quality_unusable'
    if physical in context['issues']:return 'excluded','explicit_issue_hold'
    if token not in context['native_supported']:return 'excluded','native_actor_unavailable_at_capture'
    if physical not in context['admitted']:
        if physical in context.get('source_held',{}):return 'excluded','source_input_quality_unusable'
        return 'pending','source_input_not_admitted'
    if physical in context['mask_held']:return 'excluded','source_mask_unusable'
    if physical in context['geometry_held']:return 'excluded','geometry_unusable'
    if token in context['binding_failed']:return 'excluded','binding_failed'
    if physical in context['generation_failed']:return 'excluded','generation_failed'
    if token in context['bound']:return 'usable','bound_native_capture_supported'
    return 'pending','generation_geometry_or_binding_not_complete'


def pixel_check(view):
    """Reject corrupt/blank or extremely low-detail native crops, without a VLM."""
    import numpy as np
    from PIL import Image
    with Image.open(view['source']) as image:
        if image.size!=(1600,900):raise ValueError('Unexpected native source resolution')
        x0,y0,x1,y1=view['bbox_xyxy']
        grey=np.asarray(image.convert('L').crop((int(x0),int(y0),int(x1),int(y1))),dtype=np.float32)
    if min(grey.shape)<3:raise ValueError('Empty target crop')
    lap=4*grey[1:-1,1:-1]-grey[:-2,1:-1]-grey[2:,1:-1]-grey[1:-1,:-2]-grey[1:-1,2:]
    std=float(grey.std());detail=float(lap.var())
    return dict(source_sha256=sha(view['source']),native_crop_std=std,native_crop_laplacian_variance=detail,
                passed=std>=4 and detail>=4,individual_visual_inspection=False,
                limitation='Only a conservative corrupt/blank/low-detail check; not semantic or perceptual quality certification')


def build(fresh,native_root,output,joint,limit=128,gpu=0):
    native_root=effective_native_root(fresh,native_root)
    # All intake writers must observe existing queues before reserving captures.
    # This also protects automatic followup from a concurrent manual expansion.
    with (fresh/'.capture_admission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return _build(fresh,native_root,output,joint,limit,gpu)


def _build(fresh,native_root,output,joint,limit=128,gpu=0):
    assert not output.exists() and not joint.exists(),'Preserve immutable admission and queue attempts'
    output.mkdir(parents=True);joint.mkdir(parents=True)
    root=fresh.parent;aliases=identity_aliases();physical=lambda t:canonical_instance(t,aliases)
    link=lambda p:dict(path=str(p),sha256=sha(p))
    admitted={};mask_held=set();source_evidence=[]
    for path in [fresh/'inputs_v1/objects.json',fresh/'source_masks_batch02/selected.json',fresh/'reused_gt_source_inputs02/selected.json']:
        data=read(path);rows=data['objects'] if isinstance(data,dict) else data;proof=link(path);source_evidence.append(proof)
        for r in rows:
            token=physical(r.get('physical_instance_token',r.get('instance_token')))
            admitted.setdefault(token,[]).append(proof)
            if r.get('state')=='held_known_source_mask_issue':mask_held.add(token)
    source_held={}
    for intake in sorted(fresh.glob('automatic_source_intake*/summary.json')):
        summary=read(intake);selection=summary['selected'];decisions=summary['source_decisions']
        assert sha(selection['path'])==selection['sha256'] and sha(decisions['path'])==decisions['sha256']
        source_evidence.extend([selection,decisions])
        for r in read(selection['path']):admitted.setdefault(physical(r['instance_token']),[]).extend([selection,decisions])
        for r in read(decisions['path'])['objects']:
            if r['state']=='held_source_input_no_retry':source_held[r['physical_instance_token']]=dict(outcome=r,evidence=decisions)
    for path in sorted(fresh.glob('source_masks_batch*/mask_auto_checks/mask_reviews.json')):
        source_evidence.append(link(path))
        for r in read(path):
            if r['decision']!='accept_for_generation':mask_held.add(physical(r['instance_token']))
    bound={};geometry_held={};binding_failed={};generation_failed={}
    for batch in sorted((fresh/'generation_batches').glob('batch*')):
        for p in sorted(batch.glob('bindings*/asset_handoff.json')):
            for a in read(p)['objects']:
                assert a['instance_token'] not in bound
                bound[a['instance_token']]=a
        for p in sorted(batch.glob('bindings*/status.json')):
            for r in read(p).get('outcomes',[]):
                if r['state'].startswith('deferred'):binding_failed[r['instance_token']]=dict(outcome=r,evidence=link(p))
        generation=batch/'generation/generation.json'
        if not generation.exists():continue
        g=read(generation);indexed={r['item_index']:r for r in g['assets']}
        for row in final_failed_rows(g):
            generation_failed[physical(row['source']['instance_token'])]=dict(outcome=row,evidence=link(generation))
        review=batch/'geometry_reviews_v2.json'
        if not review.exists():review=batch/'geometry_reviews.json'
        if review.exists():
            for row in read(review):
                if row['decision']!='proceed_to_insertion':geometry_held[physical(indexed[row['item_index']]['source']['instance_token'])]=dict(outcome=row,evidence=link(review))
    issues={physical(r['instance_token']):r for r in read(fresh/'deferred_objects.json')['objects']}
    native={r['capture_id']:r for r in read(native_root/'native_readiness.json')['captures']}
    ledger_path=root/'full_timelines/retained_times_ledger.json';contracts=copy.deepcopy(read(ledger_path)['clips'])
    known={c['clip_id'] for c in contracts};queue_evidence=[]
    for p in sorted(fresh.glob('joint*/queue.json')):
        if revoked_queue(p):continue
        queue_evidence.append(link(p))
        for job in read(p)['jobs']:
            contract=read(job['spec'])['temporal_contract']
            if contract['clip_id'] not in known:contracts.append(contract);known.add(contract['clip_id'])
    validate_plan(contracts)
    occupied={capture_identity(f) for c in contracts for f in c['captures']}
    snapshot=output/'execution_snapshot.json'
    write(snapshot,dict(admitted=admitted,source_held=source_held,mask_held=sorted(mask_held),bound=bound,geometry_held=geometry_held,
        binding_failed=binding_failed,generation_failed=generation_failed,issues=issues,source_evidence=source_evidence,
        native_readiness=link(native_root/'native_readiness.json'),existing_queue_evidence=queue_evidence,
        policy=link(fresh/'execution_policy_v2.json'),cohort=link(fresh/'generation_cohort.json'),
        target_view_policy=dict(minimum_visibility_token=3,minimum_in_frame_fraction=.90,raw_size_policy=link(ROOT/'policies/raw_source_candidate_policy.json'),
            minimum_native_crop_std=4,minimum_native_crop_laplacian_variance=4,
            no_new_source_identity_admission=True,per_asset_visual_review_required=False)))
    proof=link(snapshot);context=dict(admitted=admitted,source_held=source_held,mask_held=mask_held,bound=bound,geometry_held=geometry_held,
                                    binding_failed=binding_failed,generation_failed=generation_failed,issues=issues)
    source_hashes={};native_checked=set();jobs=[];dispositions=[];scope=read(root/'batch50/scope.json')['scenes'];scene_records=[]
    raw_refs={Path(x['path']).parent.name:x for x in read(fresh/'object_first_candidates_v1/summary.json')['raw_gt_cache_sources']}
    for scene in scope:
        ref=raw_refs[scene];assert sha(ref['path'])==ref['sha256'];raw=json.loads(gzip.decompress(Path(ref['path']).read_bytes()))
        counts=Counter()
        for frame_index,frame in enumerate(raw['captures']):
            key=capture_identity(dict(scene=scene,exposures=frame['exposures']));n=native[key]
            if key in occupied:
                dispositions.append(dict(capture_id=key,state='already_published_or_queued'));counts['already_published_or_queued']+=1;continue
            context['native_supported']=set(n['native_supported']);outcomes={};qualified=[];members={};views_by_token={}
            for m in frame['members']:
                if m['category'].startswith('human.'):continue
                token=m['instance_token'];ph=physical(token);views=eligible_views(scene,m)
                state,reason=classify_member(token,ph,views,context)
                outcomes[token]=dict(state=state,reason=reason,evidence=[proof,ref],source_admitted=ph in admitted,target_GT_view_pass=bool(views))
                if ph in admitted and views:qualified.append(token)
                members[token]=m;views_by_token[token]=views
            pending=[t for t,r in outcomes.items() if r['state']=='pending'];usable=[t for t,r in outcomes.items() if r['state']=='usable']
            record=dict(capture_id=key,scene=scene,timestamp_us=frame['anchor_timestamp_us'],outcomes=outcomes,usable=usable,pending=pending)
            if pending:record['state']='pending_inputs_or_execution'
            elif len(usable)<2:record['state']='fewer_than_two_usable'
            elif len(jobs)>=limit:record['state']='ready_for_next_capacity_batch_pending_local_pixel_check'
            else:
                # Check only locally executable targets, not an entire-scene visual closure.
                for token in usable:
                    checks=[]
                    for view in views_by_token[token]:
                        try:check=pixel_check(view)
                        except (OSError,ValueError) as error:check=dict(passed=False,error=str(error))
                        checks.append(dict(view=view,check=check))
                        if check['passed']:break
                    outcomes[token]['target_pixel_checks']=checks
                    if not any(x['check']['passed'] for x in checks):
                        outcomes[token].update(state='excluded',reason='target_view_quality_unusable')
                usable=[t for t,r in outcomes.items() if r['state']=='usable'];record['usable']=usable
                if len(usable)<2:record['state']='fewer_than_two_after_target_pixel_checks'
                else:
                    for e in frame['exposures']:
                        if e['source'] not in source_hashes:source_hashes[e['source']]=sha(e['source'])
                    if n['native']['path'] not in native_checked:
                        assert sha(n['native']['path'])==n['native']['sha256'];native_checked.add(n['native']['path'])
                    clip=scene+'_auto_single_'+key.split(':')[1][:16];folder=output/'captures'/clip
                    raw_frame=dict(frame_index=frame_index,capture_group_key=frame['capture_group_key'],timestamp_us=frame['anchor_timestamp_us'],
                                   exposures=frame['exposures'],source_qualified_instances=sorted(qualified))
                    index=dict(scene=scene,frames=[dict(raw_frame,members=list(members.values()))],
                               source_hashes={e['source']:source_hashes[e['source']] for e in frame['exposures']},raw_cache=ref)
                    write(folder/'source_index.json',index)
                    admission=dict(capture_id=key,raw_rigid_instances=sorted(members),candidate_outcomes=outcomes,
                                   source_qualified_instances=sorted(qualified),complete_terminal_accounting=True,
                                   actual_source_image_inspection=False,method='Existing object-source admission plus target GT visibility and native-pixel checks',
                                   snapshot=proof,raw_cache=ref)
                    assert set(admission['candidate_outcomes'])==set(admission['raw_rigid_instances'])
                    assert not any(r['state']=='pending' for r in outcomes.values())
                    write(folder/'automatic_admission.json',admission)
                    review=dict(scene=scene,candidate=clip,index=str(folder/'source_index.json'),index_sha256=sha(folder/'source_index.json'),
                                viewed_panels=[],visually_reviewed=False,source_membership_review_complete=True,
                                source_membership_review_method='automatic_capture_admission_v1',automatic_admission=link(folder/'automatic_admission.json'),
                                frames=[raw_frame],per_asset_visual_review_required=False)
                    write(folder/'original_source_review.json',review);original=link(folder/'original_source_review.json')
                    execution=dict(schema_version=1,policy='all_terminal_usable_members_once',source_review=original,
                        captures=[dict(capture_id=key,source_qualified_instances=sorted(qualified),
                            outcomes={t:dict(outcomes[t],evidence=[link(folder/'automatic_admission.json'),proof]) for t in qualified},final_members=sorted(usable))])
                    write(folder/'execution_membership.json',execution)
                    derived=dict(review,derived_from_source_review=original,execution_membership=link(folder/'execution_membership.json'))
                    write(folder/'source_review.json',derived);effective=effective_frames(derived)[0]
                    assert set(effective['source_qualified_instances'])==set(usable)
                    contract=dict(clip_id=clip,temporal_contract_version=2,source_track='rigid',
                        episode_id=scene+':official_single_capture:'+key.split(':')[1],capture_uniqueness_policy='physical_capture_once',
                        captures=[dict(scene=scene,timestamp_us=raw_frame['timestamp_us'],exposures=raw_frame['exposures'],members=sorted(usable),eligible_instances=sorted(usable))],
                        instance_categories={t:members[t]['category'] for t in usable},center_capture_id=key,source_review=link(folder/'source_review.json'))
                    validate_plan(contracts+[contract]);contracts.append(contract);occupied.add(key)
                    spec=dict(retained_times_ledger=str(ledger_path),captures=n['captures'],raw='/mnt/public_data/nuScenes',
                        plyfile_module='/mnt/ojc/miniconda3/envs/4dgaussians/lib/python3.10/site-packages/plyfile.py',gpu=gpu,
                        source_track='rigid',source_review=link(folder/'source_review.json'),assets=[bound[t] for t in sorted(usable)],temporal_contract=contract)
                    validate_current_asset_holds(spec);write(folder/'input_spec.json',spec)
                    jobs.append(dict(gpu=gpu,spec=str(folder/'input_spec.json'),spec_sha256=sha(folder/'input_spec.json'),output=str(joint/clip)))
                    record.update(state='frozen_complete_singleframe',input_spec=link(folder/'input_spec.json'))
            dispositions.append(record);counts[record['state']]+=1
        scene_records.append(dict(scene=scene,capture_times=len(raw['captures']),states=dict(counts)))
        write(output/'progress.json',dict(scenes_completed=len(scene_records),scenes=scene_records,frozen=len(jobs),updated=time.time()))
        print(scene,dict(counts),flush=True)
    queue=dict(gpus=[gpu],jobs=jobs,production_root=str(fresh/('production_'+joint.name)),dataset='/mnt/ojc/workplace2/harm_data_v2/multiobject_rebuild_v1',
               initial_previous=str(fresh/'production_auto01/scene-0592_single_06102990fec8_fresh01'))
    if jobs:validate_queue(queue)
    write(joint/'queue.json',queue)
    payload=dict(captures=dispositions)
    path=output/'capture_dispositions.json.gz';path.write_bytes(gzip.compress(json.dumps(payload,separators=(',',':')).encode(),mtime=0))
    summary=dict(scenes=len(scene_records),capture_times=len(dispositions),frozen_singleframes=len(jobs),
        states=dict(Counter(r['state'] for r in dispositions)),scenes_summary=scene_records,source_input_objects=len(admitted),
        usable_bound_assets=len(set(bound)-{t for t in bound if physical(t) in issues}),
        pending_reasons=dict(Counter(o['reason'] for r in dispositions for o in r.get('outcomes',{}).values() if o['state']=='pending')),
        snapshot=proof,dispositions=link(path),queue=link(joint/'queue.json'),goal_complete=False,
        next_capacity_batch_needed=sum(r['state']=='ready_for_next_capacity_batch_pending_local_pixel_check' for r in dispositions),
        no_scene_timeline_visual_closure=True,no_new_assets_generated=True,no_arbitrary_ready_member_dropped=True)
    write(output/'summary.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='scenes_summary'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fresh',type=Path,required=True);p.add_argument('--native-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--joint',type=Path,required=True);p.add_argument('--limit',type=int,default=128);p.add_argument('--gpu',type=int,default=0)
    a=p.parse_args();assert a.limit>0 and 0<=a.gpu<8;build(a.fresh.resolve(),a.native_root.resolve(),a.output.resolve(),a.joint.resolve(),a.limit,a.gpu)
