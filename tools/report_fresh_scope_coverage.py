"""Account for every fixed-scope physical object and capture, without conflating stages."""
import argparse
from collections import Counter,defaultdict
import gzip
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha,capture_identity
from tools.real_instance_identity import canonical_instance
from tools.run_rigid_dataset_pipeline import process_identity
from tools.fresh_generation_results import final_failed_rows
from tools.capture_queue_revocation import revoked_queue
from tools.numbered_snapshots import latest_numbered_file


def source_partition(universe,admitted,source_held,mask_held,routed):
    ready=admitted-mask_held
    holds=(source_held|mask_held)&universe
    return dict(ready_for_generation=len(ready&universe),held_source_or_mask=len(holds),
        missing_source_disposition=sorted(universe-(ready|holds)),
        conflicting_ready_and_held=sorted(ready&holds),
        missing_frozen_generation_route=sorted(ready-routed),
        unexpected_generation_route=sorted(routed-ready),
        unknown_source_identities=sorted((admitted|source_held|mask_held|routed)-universe))


def object_stage(token,context):
    if token in context['source_held']:return 'held_source_input'
    if token in context['mask_held']:return 'held_source_mask'
    if token in context['issues']:return 'held_explicit_sample_issue'
    if token not in context['routes']:return 'missing_generation_route'
    if token in context['generation_failed']:return 'held_generation_failure'
    if token in context['geometry_held']:return 'held_geometry_check'
    if token in context['binding_failed']:return 'held_binding_failure'
    if token in context['bound']:return 'bound_available_for_capture_selection'
    if token in context['packages']:
        if not context['native_counts'].get(token,0):return 'packaged_native_support_unavailable'
        return 'waiting_native_binding'
    if token in context['generated']:return 'waiting_geometry_or_packaging'
    if token in context['registry']:return 'generation_reserved_or_running'
    return 'generation_not_started'


def link(path):return dict(path=str(path),sha256=sha(path))


def build(fresh,output):
    assert not output.exists(),'Coverage reports are immutable observations'
    output.mkdir(parents=True)
    object_path=fresh/'object_first_candidates_v1/objects.json.gz'
    capture_path=fresh/'object_first_candidates_v1/captures.json.gz'
    objects=json.loads(gzip.decompress(object_path.read_bytes()))['objects']
    captures=json.loads(gzip.decompress(capture_path.read_bytes()))['captures']
    universe={r['physical_instance_token'] for r in objects}
    assert len(universe)==len(objects)==2282 and len(captures)==10708
    scope=read(fresh.parent/'batch50/scope.json')['scenes']
    assert len(scope)==50 and {r['scene'] for r in captures}==set(scope)
    latest=latest_numbered_file(fresh,'automatic_capture_admission','summary.json')
    admission=read(latest);snapshot_ref=admission['snapshot'];assert sha(snapshot_ref['path'])==snapshot_ref['sha256']
    snapshot=read(snapshot_ref['path'])
    dispositions_ref=admission['dispositions'];assert sha(dispositions_ref['path'])==dispositions_ref['sha256']
    dispositions={r['capture_id']:r for r in json.loads(gzip.decompress(Path(dispositions_ref['path']).read_bytes()))['captures']}
    assert len(dispositions)==10708 and set(dispositions)=={r['capture_id'] for r in captures}
    normalize=lambda rows:{canonical_instance(t) for t in rows}
    context={key:normalize(snapshot[key]) for key in ['admitted','source_held','mask_held','issues','geometry_held','binding_failed','generation_failed']}
    context.update(routes={},registry={},generated=set(),packages={},bound=set(),native_counts=Counter())
    # A previous admission snapshot can contain an old worker's interim OOM
    # rows. Rebuild terminal generation failures from the current state.
    context['generation_failed']=set()
    native_path=Path(snapshot['native_readiness']['path'])
    for capture in read(native_path)['captures']:
        for t in normalize(capture['native_supported']):context['native_counts'][t]+=1
    evidence=dict(raw_objects=link(object_path),raw_captures=link(capture_path),scope=link(fresh.parent/'batch50/scope.json'),
                  admission=link(latest),execution_snapshot=snapshot_ref,capture_dispositions=dispositions_ref,
                  cohort=link(fresh/'generation_cohort.json'),policy=link(fresh/'execution_policy_v2.json'))
    duplicate_routes=[];runtime=[]
    for batch in sorted((fresh/'generation_batches').glob('batch*')):
        routes_path=batch/'asset_routes.json'
        if not routes_path.exists():continue
        routes=read(routes_path);route_ref=link(routes_path)
        assert routes['generation_cohort']==snapshot['cohort'] or routes['generation_cohort']['sha256']==snapshot['cohort']['sha256']
        for route in routes['assets']:
            token=canonical_instance(route['source']['instance_token'])
            if token in context['routes']:duplicate_routes.append(token)
            context['routes'][token]=dict(batch=str(batch),obj_id=route['obj_id'],scene=route['scene_id'],evidence=route_ref)
        p=batch/'generation/generation.json'
        if p.exists():
            generation=read(p);runtime.append(link(p))
            for item in generation['assets']:
                token=canonical_instance(item['source']['instance_token'])
                if item.get('status')=='generated' and item.get('raw_path'):context['generated'].add(token)
            context['generation_failed'].update(canonical_instance(r['source']['instance_token']) for r in final_failed_rows(generation))
        for p in (batch/'vehicle_packages').glob('*/asset.json'):
            a=read(p);context['packages'][canonical_instance(a['provenance']['instance_token'])]=link(p)
        for p in batch.glob('bindings*/asset_handoff.json'):
            context['bound'].update(canonical_instance(r['instance_token']) for r in read(p)['objects']);runtime.append(link(p))
    for p in (fresh/'source_instance_jobs').glob('*.json'):
        r=read(p);context['registry'][canonical_instance(r['instance_token'])]=r
    partition=source_partition(universe,context['admitted'],context['source_held'],context['mask_held'],set(context['routes']))
    partition['duplicate_physical_generation_routes']=sorted(set(duplicate_routes))
    source_complete=all(not v for k,v in partition.items() if k not in ['ready_for_generation','held_source_or_mask'])
    assert source_complete,'Source partition/one-route invariant failed: '+str(partition)
    assert partition['ready_for_generation']+partition['held_source_or_mask']==2282
    context['issues']=normalize(r['instance_token'] for r in read(fresh/'deferred_objects.json')['objects'])
    object_rows=[]
    for row in objects:
        token=row['physical_instance_token'];stage=object_stage(token,context)
        object_rows.append(dict(physical_instance_token=token,official_bindings=row['official_bindings'],categories=row['categories'],
            source_stage='ready_for_generation' if token in context['routes'] else 'held_source_or_mask',execution_stage=stage,
            raw_capture_appearances=len(row['capture_ids']),native_supported_captures=context['native_counts'][token],
            generation_input=context['routes'].get(token),generation_attempt=context['registry'].get(token),
            package=context['packages'].get(token),original_source_disposition= snapshot['source_held'].get(token)))
    dataset=Path('/mnt/ojc/workplace2/harm_data_v2/multiobject_rebuild_v1/current').resolve()
    published=[json.loads(line) for line in (dataset/'metadata/groups.jsonl').read_text().splitlines()]
    published_by_capture={};integrity_errors=[]
    for group in published:
        key=capture_identity(dict(scene=group['scene'],exposures=group['views']))
        if key in published_by_capture:integrity_errors.append(dict(kind='duplicate_published_physical_capture',capture_id=key))
        published_by_capture[key]=dict(group_id=group['group_id'],rigid=all(v['kind']=='rigid' for v in group['members'].values()),
                                      audit_sha256=group['audit_sha256'])
    queued={};controllers=[]
    for queue_path in sorted(fresh.glob('joint*/queue.json')):
        if revoked_queue(queue_path):continue
        queue=read(queue_path);launch_path=queue_path.parent/'launch.json';live=False
        if launch_path.exists():
            launch=read(launch_path);identity=process_identity(launch['pid']);live=bool(identity and identity['start_ticks']==launch['start_ticks'] and identity['command']==launch['command'])
            controllers.append(dict(queue=queue_path.parent.name,pid=launch['pid'],live=live))
        for job in queue['jobs']:
            assert sha(job['spec'])==job['spec_sha256']
            spec=read(job['spec']);folder=Path(job['output']);status_path=folder/'pipeline_status.json';status=read(status_path) if status_path.exists() else {}
            for capture in spec['temporal_contract']['captures']:
                key=capture_identity(capture)
                if key in queued:integrity_errors.append(dict(kind='duplicate_queued_physical_capture',capture_id=key))
                queued[key]=dict(queue=queue_path.parent.name,state=status.get('state','not_started'),controller_live=live,
                    spec=dict(path=job['spec'],sha256=job['spec_sha256']),reason=status.get('reason'),output=str(folder))
                saved_receipt=folder/'save_receipt.json'
                if (saved_receipt.exists() and key not in published_by_capture and
                        saved_receipt.stat().st_mtime_ns <= (dataset/'metadata/publication.json').stat().st_mtime_ns):
                    integrity_errors.append(dict(kind='saved_receipt_missing_from_current_publication',capture_id=key))
    capture_rows=[]
    for capture in captures:
        key=capture['capture_id'];decision=dispositions[key];job=queued.get(key);published_group=published_by_capture.get(key)
        if published_group:stage='published_rigid' if published_group['rigid'] else 'published_historical_human'
        elif job:stage='held_execution_issue' if job['state']=='deferred' else 'queued_or_running'
        elif decision['state']=='pending_inputs_or_execution':stage='waiting_asset_outcomes'
        elif decision['state'].startswith('fewer_than_two'):stage='fewer_than_two_final_usable_members'
        elif decision['state']=='ready_for_next_capacity_batch_pending_local_pixel_check':stage='ready_for_next_intake'
        else:stage='unresolved_capture_accounting';integrity_errors.append(dict(kind=stage,capture_id=key,decision=decision['state']))
        reasons=Counter(r['reason'] for r in decision.get('outcomes',{}).values() if r['state']!='usable')
        capture_rows.append(dict(capture_id=key,scene=capture['scene'],timestamp_us=capture['timestamp_us'],stage=stage,
            latest_admission_state=decision['state'],member_exclusion_or_pending_reasons=dict(reasons),
            pending_members=decision.get('pending',[]),usable_members=decision.get('usable',[]),queue=job,publication=published_group))
    outside=set(published_by_capture)-set(dispositions)
    if outside:integrity_errors.append(dict(kind='published_captures_outside_fixed_raw_index',capture_ids=sorted(outside)))
    object_counts=Counter(r['execution_stage'] for r in object_rows);capture_counts=Counter(r['stage'] for r in capture_rows)
    pending_object_stages={'missing_generation_route','waiting_native_binding','waiting_geometry_or_packaging','generation_reserved_or_running','generation_not_started'}
    pending_capture_stages={'queued_or_running','waiting_asset_outcomes','ready_for_next_intake','unresolved_capture_accounting'}
    scenes=[]
    for scene in scope:
        scene_objects=[r for r in object_rows if any(v['scene']==scene for v in r['official_bindings'])]
        scene_captures=[r for r in capture_rows if r['scene']==scene]
        scenes.append(dict(scene=scene,physical_candidates=len(scene_objects),object_stages=dict(Counter(r['execution_stage'] for r in scene_objects)),
            capture_times=len(scene_captures),capture_stages=dict(Counter(r['stage'] for r in scene_captures))))
    for name,rows in [('objects',object_rows),('captures',capture_rows)]:
        (output/(name+'.json.gz')).write_bytes(gzip.compress(json.dumps({name:rows},ensure_ascii=False,separators=(',',':')).encode(),mtime=0))
    write(output/'runtime_evidence.json',dict(observed=time.time(),references=runtime,controllers=controllers,
         note='Runtime files may advance after this observation; immutable source/admission and detailed report rows preserve this report context.'))
    summary=dict(created=time.time(),fixed_scenes=50,physical_capture_scope=10708,physical_candidate_objects=2282,
        source_input_partition=partition,source_input_stage_complete=source_complete,object_execution_stages=dict(object_counts),
        capture_execution_stages=dict(capture_counts),remaining_object_execution=sum(object_counts[k] for k in pending_object_stages),
        remaining_capture_execution=sum(capture_counts[k] for k in pending_capture_stages),current_dataset_version=str(dataset),
        actual_published_captures=len(published_by_capture),fresh_queued_or_saved_captures=len(queued),scenes=scenes,
        integrity_errors=integrity_errors,evidence=evidence,objects=link(output/'objects.json.gz'),captures=link(output/'captures.json.gz'),
        runtime=link(output/'runtime_evidence.json'),goal_complete=False,
        ready_for_final_goal_audit=not integrity_errors and not any(object_counts[k] for k in pending_object_stages)
            and not any(capture_counts[k] for k in pending_capture_stages),
        limitations=['Source completion means every bounded raw candidate has an input route or explicit hold; it is not exhaustive visual approval.',
            'Native support unavailability is an insertion-pipeline limitation, distinct from source/asset quality failure.',
            'The latest immutable admission snapshot may lag newly completed assets until the active automatic followup refreshes it.',
            'Final goal completion still requires actual queue termination, saved-output checks, failure accounting and final scope audit.'])
    write(output/'summary.json',summary)
    lines=[f'固定50场景全范围覆盖报告（UTC {time.strftime("%Y-%m-%d %H:%M:%S",time.gmtime())}）',
        f'原始范围：2282个物理候选对象，10708个真实六相机时刻。',
        f'源输入阶段已完成有边界处置：{partition["ready_for_generation"]}个对象有唯一生成输入路线；{partition["held_source_or_mask"]}个因源图或mask条件暂存。无漏记、无重复生成路线。',
        f'实际正式数据：{len(published_by_capture)}个时刻。本轮排队/已保存范围：{len(queued)}个不重复时刻。',
        f'对象后续阶段：{dict(object_counts)}',f'时刻后续阶段：{dict(capture_counts)}',
        f'仍需处理对象：{summary["remaining_object_execution"]}；仍需推进时刻：{summary["remaining_capture_execution"]}。',
        f'完整性问题：{integrity_errors}。',
        '源输入统计完成不代表整个数据集完成；源图暂存、几何暂存、缺少原生删除/绑定支持、执行失败分开记账。',
        '逐对象详情见objects.json.gz，逐时刻详情见captures.json.gz；最新自动准入快照可能落后于刚完成的资产。',
        '整体目标仍在执行。','', '逐场景：']
    for row in scenes:lines.append(f'{row["scene"]}: {row["physical_candidates"]}个候选 / {row["capture_times"]}个时刻；{row["capture_stages"]}')
    (output/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ['scenes','evidence','limitations']},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--fresh',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();build(a.fresh.resolve(),a.output.resolve())
