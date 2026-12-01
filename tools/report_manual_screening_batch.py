"""Report the explicitly scoped first 50 scenes from actual stage artifacts.

Does not treat source proposals, generation inputs or historical renders as new
dataset output. Does not call a VLM, model or production controller.
"""
from collections import Counter
from datetime import datetime, timezone
import csv
import json
from html import escape
import os
from pathlib import Path
import shutil
from PIL import Image

from tools.manual_raw_screening import M, R, RUN
from tools.source_screening_state import read, write, sha, valid_segment
from tools.vehicle_source_scale_policy import POLICY_PATH, vehicle_scale_block

ROOT = Path(__file__).resolve().parents[1]
OUT = R/'batch50'
LABELS = {
    'pending_preparation':'源图通过，待去重、分割与绑定',
    'pending_source_review':'待逐图审查',
    'source_singleton_pending_alternate_center':'当前参考时刻不足两个合格刚体，待其他时段',
    'pending_mask_review':'源图通过，待 mask 审查',
    'pending_registration':'源图与 mask 可用，待沿既有流程补登记',
    'inputs_and_reuse_preparation':'分流生成／复用，回插尚未完成',
    'insufficient_members_after_issue_filter':'跳过问题对象后不足两个，待其他合格片段',
}


def link(path, label):
    return '<a href="'+escape(os.path.relpath(path, OUT), quote=True)+'">'+escape(label)+'</a>'


def write_timeline_overview(verification, reviews):
    """Refresh review counts without changing immutable gallery inventories."""
    by_scene={row['scene']:row for row in reviews}
    rows=[]
    for scan in sorted(verification['records'],key=lambda row:row['scene']):
        scene=scan['scene'];dest=R/'full_timelines/scenes'/scene/'source_gallery'
        inventory=read(dest/'index.json');review=by_scene.get(scene,{})
        rows.append(dict(scene=scene,captures=scan['captures'],
            proposed=len(inventory['members']),reviewed=review.get('reviewed',0),
            accepted=review.get('accepted',0),rejected=review.get('rejected',0),
            review=review.get('review'),gallery=f'scenes/{scene}/source_gallery/index.html'))
    progress=dict(updated_utc=datetime.now(timezone.utc).isoformat(),source_only=True,
        additional_nonhuman_source_galleries_reviewed=len(reviews),
        reviewed=sum(row['reviewed'] for row in rows),accepted=sum(row['accepted'] for row in rows),
        rejected=sum(row['rejected'] for row in rows),
        pending=sum(row['proposed']-row['reviewed'] for row in rows),
        full_scene_screening_complete=False,retained_times_assigned=False,scenes=rows)
    write(R/'full_timelines/source_review_progress.json',progress)
    html=['<!doctype html><meta charset="utf-8"><title>首批 50 场景全时域筛选</title>',
          '<style>body{font:16px system-ui;margin:28px;max-width:1400px;color:#243044}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ccd5df;padding:10px;text-align:left}aside{background:#fff0c9;padding:16px}a{color:#125bb8}</style>',
          '<h1>首批 50 场景：全时域源对象审核</h1>',
          '<aside>50 场景真实曝光元数据扫描完成。此表统计新增非人体实例的源图审核；当前仅处理刚体；逐时刻成员及片段安排仍待完成，不能视作整场景筛选或生产完成。参考时刻两个合格刚体即可，人体历史结果单独保留且不调度。超过 6 个重点复核，6 个不是硬上限。不使用 Qwen，不按现有资产决定源对象是否值得构建。</aside>',
          '<p>新增源对象已审 '+str(progress['reviewed'])+' 个，通过 '+str(progress['accepted'])+' 个，排除 '+str(progress['rejected'])+' 个，待审 '+str(progress['pending'])+' 个。源图通过仍待 mask、身份去重、绑定与片段安排。</p>',
          '<p><a href="scan_verification.json">真实曝光扫描核验</a> · <a href="raw_metadata_coverage_verification.json">原始 nuScenes 元数据逐条核对</a> · <a href="source_review_progress.json">源图审核进度</a> · <a href="human_intake01/source_review/index.html">人体源序列逐对象结论</a> · <a href="cohort01/index.html">非人体候选与时刻工作单</a></p>',
          '<table><tr><th>场景</th><th>六相机候选时刻</th><th>新增源实例</th><th>已审 / 源图通过</th><th>原图与结论</th></tr>']
    for row in rows:
        html.append('<tr><td>'+escape(row['scene'])+'</td><td>'+str(row['captures'])+'</td><td>'+str(row['proposed'])+'</td><td>'+str(row['reviewed'])+' / '+str(row['accepted'])+'</td><td><a href="'+escape(row['gallery'],quote=True)+'">查看源图</a></td></tr>')
    html.append('</table><p>每场景可有多个片段；每段 1～10 个真实时刻，同一实例可跨片段复用且无累计 10 次限制。按真实完整成员联合回插，生成结果直接保存，复用已有检查。</p>')
    (R/'full_timelines/index.html').write_text('\n'.join(html))


def verified_insertion_pilots():
    """Count complete diagnostic renders separately from all-object production."""
    cameras={'CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT'}
    pilots=[]
    for path in sorted(R.glob('generation*/insertions/*/render/audit.json')):
        audit=read(path);plan=read(audit['plan'])
        assert sha(audit['plan'])==audit['plan_sha256']
        assert plan['instance_token']==audit['instance_token']==audit['actor']['instance_token']
        assert {v['camera'] for v in audit['views']}==cameras and len(audit['views'])==6
        assert sha(path.parent.parent/'motion/manifest.json')==audit['motion_manifest_sha256']
        files=0
        for v in audit['views']:
            assert v['restoration_max_error']==0
            assert {'input','target','gt','alpha','removed'}<=set(v['files'])
            for entry in v['files'].values():
                p=path.parent/entry['path'];assert sha(p)==entry['sha256']
                with Image.open(p) as im:
                    assert im.size==(1600,900);im.load()
                files+=1
        pilots.append(dict(scene=audit['scene'],instance_token=audit['instance_token'],
            audit=str(path),audit_sha256=sha(path),views=6,verified_image_files=files,
            status='diagnostic_pending_visual_review',final_training_group=False))
    return pilots


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    demos={d['scene']:d for d in read(M/'demo_round2/summary.json')['demos']}
    proposals={d['scene']:d for d in read(R/'gallery_index.json')}
    names=sorted(set(demos)|set(proposals))
    assert len(names)==50, len(names)
    scope={d['scene']:d for d in read(M/'scope_scan_v1/scope_manifest.json')['records']}
    contract=read(M.parent/'execution_contract.json')
    minimum_objects=contract.get('minimum_qualified_objects_at_reference',2)
    issue_policy=read(R/'individual_issue_policy.json') if (R/'individual_issue_policy.json').exists() else None
    deferred={}
    if issue_policy:
        ledger=read(issue_policy['deferred_objects'])
        assert ledger['policy_sha256']==sha(R/'individual_issue_policy.json')
        deferred={r['instance_token']:r for r in ledger['objects']}
        for r in deferred.values():
            for reason in r['reasons']:assert sha(reason['evidence'])==reason['evidence_sha256']
    assert not set(names)&set(contract['excluded_scenes'])
    assert all(not scope[n]['excluded'] for n in names)
    scope_path=OUT/'scope.json'
    if scope_path.exists():
        assert read(scope_path)['scenes']==names, 'Do not silently change an issued batch scope'
    else:
        write(scope_path,dict(scenes=names,selection='10 prior visually reviewed demo scenes plus the first 40 source-only ranked galleries',
              source_manifest=str(M/'scope_scan_v1/scope_manifest.json'),scope_sha256=sha(M/'scope_scan_v1/scope_manifest.json'),
              target_scenes=50,quality_not_waived=True,replacement_requires_record=True))
    selected={}; segments={}; masks={}; native={}; inputs=set(); sources={}
    for batch_name in ['initial55','new01','new02']:
        b=R/batch_name
        if not (b/'selected.json').exists():continue
        sources[batch_name]=dict(selected=str(b/'selected.json'),sha256=sha(b/'selected.json'))
        for row in read(b/'selected.json'):
            token=row['instance_token']
            assert token not in selected, 'A real instance entered two preparation batches'
            selected[token]=dict(row,preparation_batch=str(b))
            p=b/'ownership'/row['scene']/'native.json'
            if p.exists():
                n=read(p);actor=next((a for a in n['actors'] if a['instance_token']==token and a['gaussians']>0),None)
                native[token]=dict(verified_probe=str(p),actor=actor,checkpoint=n['checkpoint'])
        if (b/'segmented_assets.json').exists():
            for row in read(b/'segmented_assets.json'):
                segments[row['instance_token']]=[v for v in row['views'] if valid_segment(v)]
        if (b/'mask_visual_reviews.json').exists():
            for row in read(b/'mask_visual_reviews.json'):
                masks[row['instance_token']]=row
    scale_blocks={}
    for token,row in selected.items():
        block=vehicle_scale_block(R,token,row['category'],row['selected_view'].get('size_wlh_m'))
        if block:scale_blocks[token]=block
    for p in R.glob('generation*/asset_routes.json'):
        for a in read(p)['assets']:inputs.add(a['source']['instance_token'])
    generation=[]
    generation_runs=[]
    for p in R.glob('generation*/batch_status.json'):
        status=read(p)
        generation_runs.append(dict(batch=str(p.parent),stage=status['stage'],pid=status.get('pid'),
            objects=status.get('queries',status.get('counts',{}).get('queries')),receipt=str(p),observed_at=status.get('updated')))
    for p in R.glob('generation*/generation/generation.json'):
        generation += [dict(a,generation_manifest=str(p)) for a in read(p)['assets'] if a.get('status')=='generated']
    pilots=verified_insertion_pilots()
    binding_matches=read(R/'existing_registered_binding_matches.json').get('matches',[]) if (R/'existing_registered_binding_matches.json').exists() else []
    for match in binding_matches:assert sha(match['native'])==match['native_sha256']
    alternate_bindings={m['instance_token']:m for m in binding_matches}
    registration_runs=[]
    for path in sorted(R.glob('registration*/registration_launch.json')):
        launch=read(path)
        for job in launch['jobs']:
            runtime=path.parent/'registration_v2'/job['scene']/'runtime_status.json'
            registration_runs.append(dict(scene=job['scene'],gpu=job['gpu'],pid=job['pid'],
                launch_receipt=str(path),runtime=read(runtime) if runtime.exists() else None,
                native_ownership_verified=False,asset_admission=False))
    insertion_reviews={}
    for p in R.glob('generation*/insertion_visual_reviews.json'):
        for review in read(p):
            assert sha(review['audit'])==review['audit_sha256']
            assert sha(review['plan'])==review['plan_sha256']
            for panel in review['panels']:assert sha(panel['path'])==panel['sha256']
            assert review['instance_token'] not in insertion_reviews
            insertion_reviews[review['instance_token']]=dict(review,review_file=str(p))
    for pilot in pilots:
        review=insertion_reviews.get(pilot['instance_token'])
        if review:
            assert review['audit']==pilot['audit']
            pilot.update(status=review['decision'],visual_review=review['review_file'])
    geometry=[r for p in R.glob('generation*/geometry_reviews.json') for r in read(p)]
    geometry_by_token={r['instance_token']:r for r in geometry}
    assert len(geometry_by_token)==len(geometry), 'Resolve asset versions before counting geometry reviews'
    for r in geometry:
        assert sha(r['evidence'])==r['evidence_sha256']
        assert sha(r['comparison'])==r['comparison_sha256']
        assert sha(r['source_image'])==r['source_image_sha256']
    packages={}
    insertion_stages={}
    for path in sorted(R.glob('generation*/vehicle_packages/*/asset.json')):
        asset=read(path);token=asset['provenance']['instance_token']
        assert sha(path.parent/'canonical.ply')==asset['canonical']['sha256']
        assert token not in packages, 'Resolve packaged versions before counting assets'
        packages[token]=str(path)
        status=path.parents[2]/'insertions'/path.parent.name/'status.json'
        if status.exists():insertion_stages[token]=read(status)['stage']
    # Diagnostic single-asset pilots do not satisfy final joint membership.
    if (OUT/'publication.json').exists():
        raise RuntimeError('Integrate actual final publication receipt before refreshing this report')
    objects=[];scenes=[]
    for name in names:
        demo=demos.get(name);g=proposals.get(name)
        review_path=R/'reviewed'/name/'source_review.json'
        reviewed=bool(demo or review_path.is_file())
        candidate_path=Path(demo['candidate_json']) if demo else Path(g['candidate'])
        candidate=read(candidate_path)
        decisions=read(review_path)['decisions'] if review_path.exists() else []
        accepted=demo['source_candidate_instances'] if demo else sum(d['decision']=='accept_source' for d in decisions) if reviewed else None
        rows=[r for r in selected.values() if r['scene']==name]
        categories=dict(Counter(r['category'] for r in rows))
        mask_pass=sum(masks.get(r['instance_token'],{}).get('mask_decision')=='accept' for r in rows)
        missing=sum(r['instance_token'] in native and native[r['instance_token']]['actor'] is None for r in rows)
        native_pass=sum(bool(native.get(r['instance_token'],{}).get('actor')) for r in rows)
        active_members=sum(r['instance_token'] not in deferred and r['instance_token'] not in scale_blocks for r in rows)
        if not reviewed:stage='pending_source_review'
        elif accepted<minimum_objects:stage='source_singleton_pending_alternate_center'
        elif not rows:stage='pending_preparation'
        elif active_members<minimum_objects:stage='insufficient_members_after_issue_filter'
        elif not all(r['instance_token'] in masks for r in rows):stage='pending_mask_review'
        elif native_pass==0:stage='pending_registration'
        else:stage='inputs_and_reuse_preparation'
        scene=dict(scene=name,pool=scope[name]['pool'],checkpoint=scope[name]['checkpoint'],
            checkpoint_present=Path(scope[name]['checkpoint']).is_file(),background_diagnostic_present=scope[name]['background_diagnostic_present'],
            source_center_sample_token=candidate['sample_token'],source_center_timestamp_us=candidate['timestamp_us'],
            source_review_complete=reviewed,source_accepted_objects=accepted,
            source_rejected_objects=sum(d['decision']=='reject_source' for d in decisions) if not demo and reviewed else None,
            human_candidates_pending_specialized_intake=sum(d['decision']=='pending_human_intake' for d in decisions) if reviewed and not demo else None,
            objects_in_multiobject_preparation=len(rows),categories=categories,
            deferred_without_individual_repair=sum(r['instance_token'] in deferred for r in rows),
            large_vehicle_admission_blocks=sum(r['instance_token'] in scale_blocks for r in rows),
            active_candidates_after_issue_filter=active_members,
            masks_completed=sum(bool(segments.get(r['instance_token'])) for r in rows),mask_reviews_completed=sum(r['instance_token'] in masks for r in rows),
            masks_accepted=mask_pass,native_actor_bindings=native_pass,missing_current_actor_binding=missing,
            native_probes_pending=sum(r['instance_token'] not in native for r in rows),
            asset_actions=dict(Counter(r['asset_action'] for r in rows)),generation_input_objects=sum(r['instance_token'] in inputs for r in rows),
            generated_assets=sum(a['scene_id']==name for a in generation),new_rendered_groups=0,new_published_groups=0,
            diagnostic_insertion_pilots=sum(p['scene']==name for p in pilots),
            output_clip_times=None,per_instance_time_limit=10,sampling_hz=None,short_sequence_assignment='pending_real_timestamp_and_membership_validation',
            stage=stage,stage_zh=LABELS[stage],candidate=str(candidate_path),six_cameras=demo['six_cameras'] if demo else g['six_cameras'],
            source_review=str(review_path) if review_path.exists() else demo['candidate_json'] if demo else None)
        scenes.append(scene)
        for row in rows:
            token=row['instance_token'];mask=masks.get(token,{});binding=native.get(token,{})
            objects.append(dict(scene=name,instance_token=token,category=row['category'],demo_id=row.get('demo_id'),
                log_token=row.get('log',{}).get('token'),track_id=row.get('track_id',token),
                source_camera=row['selected_view']['camera'],source_sample_data_token=row['selected_view']['sample_data_token'],
                source_timestamp_us=row['selected_view']['timestamp_us'],asset_action=row['asset_action'],
                segmentation_complete=bool(segments.get(token)),mask_status=mask.get('mask_decision','pending'),
                mask_issue=mask.get('note') if mask.get('mask_decision')=='reject' else None,
                mask_review_decision=mask.get('decision'),
                source_image=row['selected_view']['source'],
                segmented_input=segments.get(token,[{}])[0].get('anchor') if segments.get(token) else None,
                mask_review_evidence=mask.get('review_evidence',{}).get('path'),
                native_actor_id=binding.get('actor',{}).get('actor_id') if binding.get('actor') else None,
                native_probe_complete=bool(binding),
                removal_status='native_actor_bound_pending_insertion_check' if binding.get('actor') else 'existing_registered_model_verified_pending_scene_integration' if token in alternate_bindings else 'pending_existing_registration_workflow' if binding else 'pending_native_probe',
                alternate_registered_binding=alternate_bindings.get(token),
                generation_input_present=token in inputs,generation_complete=any(a['source']['instance_token']==token for a in generation),
                geometry_status=geometry_by_token.get(token,{}).get('decision','not_reviewed'),
                geometry_note=geometry_by_token.get(token,{}).get('note'),
                geometry_comparison=geometry_by_token.get(token,{}).get('comparison'),
                canonical_package=packages.get(token),
                insertion_job_stage=insertion_stages.get(token,'not_started'),
                insertion_visual_status=insertion_reviews.get(token,{}).get('decision','not_reviewed'),
                final_retained_times=None,preparation_batch=row['preparation_batch']))
            objects[-1].update(batch_disposition='defer_without_individual_repair' if token in deferred else 'continue_required_validation',
                individual_issue_deferral=deferred.get(token),additional_individual_repair_attempts=0 if issue_policy else None)
    timeline_verification=read(R/'full_timelines/scan_verification.json') if (R/'full_timelines/scan_verification.json').exists() else None
    human_root=R/'full_timelines/human_intake01'
    human_review_path=human_root/'source_review/reviews.json'
    human_review=read(human_review_path) if human_review_path.exists() else None
    human_handoff_path=human_root/'source_review/handoff.json'
    human_handoff=read(human_handoff_path) if human_handoff_path.exists() else None
    human_reuse_path=human_root/'reuse_review01/reviews.json'
    human_reuse=read(human_reuse_path) if human_reuse_path.exists() else None
    human_bindings_path=human_root/'bindings01/index.json'
    human_bindings=read(human_bindings_path) if human_bindings_path.exists() else None
    human_diagnostic_path=human_root/'diagnostics01/verification.json'
    human_diagnostic=read(human_diagnostic_path) if human_diagnostic_path.exists() else None
    human_visual_path=human_root/'diagnostics01/visual_reviews.json'
    human_visual=read(human_visual_path) if human_visual_path.exists() else None
    if human_reuse:
        assert sha(human_reuse['index']['path'])==human_reuse['index']['sha256']
        assert len(human_reuse['decisions'])==human_reuse['summary']['reviewed']
    if human_bindings:
        assert sha(human_reuse_path)==human_bindings['summary']['source_input_review']['sha256']
    if human_visual:
        assert sha(human_diagnostic_path)==human_visual['verification']['sha256']
        assert human_visual['reviewed']==len(human_visual['decisions'])
    if human_review:
        human_index=read(human_root/'source_review/index.json')
        assert len(human_review['decisions'])==human_review['reviewed']
        assert len({r['instance_token'] for r in human_review['decisions']})==human_review['reviewed']
        assert human_review['reviewed']+human_review['pending']==len(human_index['records'])
        assert human_review['source_sequences_proceed']+human_review['source_sequences_rejected']==human_review['reviewed']
        for item in human_review['decisions']:
            ev=item['evidence']
            assert sha(ev['audit'])==ev['audit_sha256']
            assert sha(ev['panel']['path'])==ev['panel']['sha256']
            assert all(sha(s['path'])==s['sha256'] for s in ev['panel']['sources'])
            assert item['source_only'] and not item['generation_ready'] and not item['insertion_ready']
    if human_handoff:
        assert sha(human_review_path)==human_handoff['source_review']['sha256']
        assert human_handoff['summary']['source_proceed']==human_review['source_sequences_proceed']
    additional_source_reviews=[]
    for path in sorted(R.glob('full_timelines/scenes/*/source_gallery/source_reviews.json')):
        review=read(path)
        assert sha(review['inventory'])==review['inventory_sha256']
        inventory=read(review['inventory'])
        assert len(review['decisions'])==len(inventory['members'])
        assert {d['review_id'] for d in review['decisions']}=={m['review_id'] for m in inventory['members']}
        assert all(d['decision'] in {'accept_source_pending_mask_dedup_and_binding','reject_source'} for d in review['decisions'])
        for decision in review['decisions']:
            alternate=decision.get('alternate_source_evidence')
            if alternate:
                assert sha(alternate['index'])==alternate['index_sha256']
                alt_index=read(alternate['index'])
                alt=next(row for row in alt_index['objects'] if row['instance_token']==decision['instance_token'])
                assert sha(alt['original_review'])==alt['original_review_sha256']
                assert decision['selected_observation']==alt['observations'][alternate['observation_index']]
                selected_obs=decision['selected_observation']
                assert sha(selected_obs['selected_view']['source'])==selected_obs['source_sha256']
                assert sha(selected_obs['crop'])==selected_obs['crop_sha256']
                for panel in alt_index['panels']:assert sha(panel['path'])==panel['sha256']
            if decision['decision'].startswith('accept_source'):
                view=decision['selected_observation']['selected_view']
                assert not vehicle_scale_block(R,decision['instance_token'],decision['category'],view['size_wlh_m']), 'Accepted source conflicts with current vehicle policy'
        for panel in review['panels']:assert sha(panel['path'])==panel['sha256']
        additional_source_reviews.append(dict(scene=review['scene'],review=str(path),
            gallery=str(path.parent/'index.html'),reviewed=len(review['decisions']),
            accepted=sum(d['decision'].startswith('accept_source') for d in review['decisions']),
            rejected=sum(d['decision']=='reject_source' for d in review['decisions'])))
    summary=dict(scene_target=50,scenes_with_reviewed_center=sum(r['source_review_complete'] for r in scenes),
        full_timeline_metadata_scanned_scenes=timeline_verification['scenes'] if timeline_verification else 0,
        full_timeline_raw_six_camera_groups=timeline_verification['totals']['complete_six_camera_captures'] if timeline_verification else 0,
        additional_full_timeline_source_instances_reviewed=sum(r['reviewed'] for r in additional_source_reviews),
        additional_full_timeline_source_instances_accepted=sum(r['accepted'] for r in additional_source_reviews),
        additional_full_timeline_source_instances_rejected=sum(r['rejected'] for r in additional_source_reviews),
        additional_nonhuman_source_galleries_reviewed=len(additional_source_reviews),
        additional_nonhuman_source_galleries_pending=50-len(additional_source_reviews),
        scenes_pending_source_review=sum(not r['source_review_complete'] for r in scenes),
        minimum_qualified_objects_at_reference=minimum_objects,
        reviewed_centers_with_multiple_source_objects=sum((r['source_accepted_objects'] or 0)>=minimum_objects for r in scenes),
        source_accepted_objects=sum(r['source_accepted_objects'] or 0 for r in scenes),
        source_rejected_on_mask_recheck=sum(r.get('decision')=='reject_occluded_source' for r in masks.values()),
        objects_in_multiobject_preparation=len(objects),masks_completed=sum(r['segmentation_complete'] for r in objects),
        individual_issues_deferred_without_retry=len(deferred),
        large_vehicle_admission_blocks=len(scale_blocks),
        large_vehicle_newly_excluded_active_candidates=sum(token not in deferred for token in scale_blocks),
        active_candidates_after_issue_filter=sum(r['batch_disposition']!='defer_without_individual_repair' and r['instance_token'] not in scale_blocks for r in objects),
        scenes_with_multiple_active_candidates=sum(r['active_candidates_after_issue_filter']>=minimum_objects for r in scenes),
        reference_centers_over_six_active_candidates=sum(r['active_candidates_after_issue_filter']>6 for r in scenes),
        mask_reviews_completed=len(masks),masks_accepted=sum(r.get('mask_decision')=='accept' for r in masks.values()),
        masks_pending_review=sum(r['mask_status']=='pending' for r in objects),
        masks_requiring_repair_or_alternate_source=sum(r['mask_status']=='reject' for r in objects),
        human_candidates_pending_in_new40=sum(r['human_candidates_pending_specialized_intake'] or 0 for r in scenes),
        full_timeline_human_source_sequences_reviewed=human_review['reviewed'] if human_review else 0,
        full_timeline_human_source_sequences_proceed=human_review['source_sequences_proceed'] if human_review else 0,
        full_timeline_human_source_sequences_rejected=human_review['source_sequences_rejected'] if human_review else 0,
        full_timeline_human_source_sequences_pending=human_review['pending'] if human_review else None,
        full_timeline_human_generation_approved=human_review['generation_approved'] if human_review else 0,
        full_timeline_human_exact_asset_matches=human_handoff['summary']['existing_exact_asset_matches'] if human_handoff else None,
        human_existing_inputs_reviewed=human_reuse['summary']['reviewed'] if human_reuse else 0,
        human_existing_inputs_pose_passed=human_reuse['summary']['input_pose_passed'] if human_reuse else 0,
        human_existing_inputs_deferred=human_reuse['summary']['input_quality_deferred'] if human_reuse else 0,
        human_original_action_native_bindings=sum(r['status']=='original_action_binding_and_native_actor_ready_for_diagnostic' for r in human_bindings['objects']) if human_bindings else 0,
        human_verified_diagnostic_six_camera_groups=human_diagnostic['verified_groups'] if human_diagnostic else 0,
        human_diagnostic_visual_reviews=human_visual['reviewed'] if human_visual else 0,
        human_diagnostic_native_placement_acceptable=human_visual['placement_acceptable'] if human_visual else 0,
        human_diagnostic_visual_deferred=human_visual['deferred'] if human_visual else 0,
        native_actor_bindings=sum(r['native_actor_id'] is not None for r in objects),
        pending_current_native_binding=sum(r['native_probe_complete'] and r['native_actor_id'] is None for r in objects),
        native_probes_pending=sum(not r['native_probe_complete'] for r in objects),
        alternate_registered_bindings_found=len(alternate_bindings),
        reconstruction_registration_jobs=len(registration_runs),
        asset_actions=dict(Counter(r['asset_action'] for r in objects)),generation_input_objects=len(inputs),generated_assets=len(generation),
        active_asset_actions=dict(Counter(r['asset_action'] for r in objects if r['batch_disposition']!='defer_without_individual_repair' and r['instance_token'] not in scale_blocks)),
        geometry_reviews_completed=len(geometry),geometry_passed_for_insertion=sum(r['decision']=='proceed_to_insertion' for r in geometry),
        geometry_held_for_correction=sum(r['decision']!='proceed_to_insertion' for r in geometry),
        canonical_packages=len(packages),
        diagnostic_insertion_job_stages=dict(Counter(insertion_stages.values())),
        diagnostic_six_camera_insertion_pilots=len(pilots),diagnostic_verified_image_files=sum(p['verified_image_files'] for p in pilots),
        diagnostic_insertion_visual_reviews=len(insertion_reviews),
        diagnostic_native_placement_acceptable=sum(r['decision']=='native_placement_acceptable_pending_joint_validation' for r in insertion_reviews.values()),
        diagnostic_insertion_correction_required=sum(r['decision'].startswith('hold_') for r in insertion_reviews.values()),
        native_proportion_rejections=len(list(R.glob('generation*/insertions/*/rejection.json'))),
        new_rendered_six_camera_groups=0,new_published_six_camera_groups=0,new_training_exposure_pairs=0)
    full_mask_path=R/'full_timelines/masks01/mask_review_progress.json'
    full_mask=read(full_mask_path) if full_mask_path.exists() else None
    if full_mask:
        assert sha(full_mask['reviews']['path'])==full_mask['reviews']['sha256']
        summary.update(full_timeline_new_masks_completed=full_mask['reviewed']+full_mask['pending'],
            full_timeline_new_masks_reviewed=full_mask['reviewed'],
            full_timeline_new_masks_passed=full_mask['mask_accepted'],
            full_timeline_new_masks_deferred=full_mask['deferred'],
            full_timeline_new_masks_pending=full_mask['pending'])
        handoff_path=full_mask_path.parent/'processing_handoff.json'
        if handoff_path.exists():
            handoff=read(handoff_path)['summary']
            assert handoff['reviews']==full_mask['reviews'], 'Refresh the full-timeline mask handoff first'
            summary.update(full_timeline_generated_instances=handoff.get('pipeline_generated_instances',0),
                full_timeline_generated_instances_in_published_clips=handoff.get('pipeline_published_instances',0))
    publications=[];published_groups={};published_exposures=set()
    publication_paths=set(R.glob('full_timelines/production*/publication.json'))
    publication_paths.update(R.glob('full_timelines/production_auto*/*/publication.json'))
    for path in sorted(publication_paths):
        receipt=read(path);reference=receipt['publication']
        assert sha(reference['path'])==reference['sha256']
        groups_path=Path(reference['path']).parent/'groups.jsonl'
        groups=[json.loads(line) for line in groups_path.read_text().splitlines()]
        assert {g['audit_sha256'] for g in groups}==set(receipt['published_audit_sha256s'])
        for group in groups:
            published_groups[group['audit_sha256']]=group
            published_exposures.update(v['key'] for v in group['views'])
        publications.append(dict(path=str(path),sha256=sha(path),dataset_version=receipt['dataset_version']))
    summary.update(new_rendered_six_camera_groups=len(published_groups),
        new_published_six_camera_groups=len(published_groups),new_training_exposure_pairs=len(published_exposures),
        new_published_human_only_six_camera_groups=sum(all(m['kind']=='human' for m in g['members'].values()) for g in published_groups.values()),
        new_published_multiobject_six_camera_groups=sum(len(g['instance_tokens'])>=2 for g in published_groups.values()))
    # Full-timeline runs include source addenda absent from the older mask handoff.
    # Derive production membership from actual published groups, not cached counts.
    full_generated = set(); full_packages = set(); full_runs = []
    for path in sorted(R.glob('full_timelines/generation*/generation/generation.json')):
        rows = [r for r in read(path)['assets'] if r['status'] == 'generated']
        assert all(Path(r['raw_path']).is_file() and r['raw_sha256'] for r in rows)
        full_generated.update(r['source']['instance_token'] for r in rows)
        packaged = list(path.parent.parent.glob('vehicle_packages/*/asset.json'))
        full_packages.update(read(p)['provenance']['instance_token'] for p in packaged)
        full_runs.append(dict(path=str(path), sha256=sha(path), generated_payloads=len(rows), packages=len(packaged)))
    published_tokens = {t for g in published_groups.values() for t in g['instance_tokens']}
    summary.update(full_timeline_generated_instances=len(full_generated),
        full_timeline_generated_payloads=sum(r['generated_payloads'] for r in full_runs),
        full_timeline_canonical_packages=len(full_packages),
        full_timeline_generated_instances_in_published_clips=len(full_generated & published_tokens))
    sampled_reviews = []
    for path in sorted(R.glob('full_timelines/generation*/sampled_insertion_review/decisions.json')):
        decision = read(path); ref = decision['selection']
        assert sha(ref['path']) == ref['sha256']
        selection = read(ref['path'])
        expanded = path.parent / 'expansion_decisions.json'
        expansion = read(expanded) if expanded.exists() else None
        if expansion:
            assert sha(expansion['selection']['path']) == expansion['selection']['sha256']
        sampled_reviews.append(dict(path=str(path), sha256=sha(path),
            verified_objects=selection['verified_objects'], verified_files=selection['verified_files'],
            directly_viewed_objects=decision['directly_viewed_objects'] + (len(expansion['decisions']) if expansion else 0),
            sampled_batch_acceptable_pending_joint_validation=decision['sampled_batch_acceptable_pending_joint_validation'],
            expansion=dict(path=str(expanded), sha256=sha(expanded)) if expansion else None))
    summary.update(full_timeline_sampled_diagnostic_batches=len(sampled_reviews),
        full_timeline_sampled_diagnostic_objects_verified=sum(r['verified_objects'] for r in sampled_reviews),
        full_timeline_sampled_diagnostic_objects_directly_viewed=sum(r['directly_viewed_objects'] for r in sampled_reviews))
    for scene in scenes:
        count=sum(g['scene']==scene['scene'] for g in published_groups.values())
        scene['new_rendered_groups']=count;scene['new_published_groups']=count
        if count:scene['stage_zh']+='；另有真实短片段已发布 '+str(count)+' 组，全时域仍未完成'
    coverage_path=OUT/'scene_coverage.json'
    coverage=read(coverage_path) if coverage_path.exists() else {'scenes': []}
    if coverage['scenes'] and {r['scene'] for r in coverage['scenes']}!={r['scene'] for r in scenes}:
        raise ValueError('Full-scene coverage inventory must match the frozen first-50 scope')
    summary['scenes_with_full_timeline_screening_complete']=sum(r.get('full_scene_screening_complete',False) for r in coverage['scenes'])
    summary['scenes_pending_full_timeline_screening']=50-summary['scenes_with_full_timeline_screening_complete']
    report=dict(schema_version=1,updated_utc=datetime.now(timezone.utc).isoformat(),status='in_progress_not_production_complete',
        full_scene_coverage=str(coverage_path),
        full_timeline_scan_verification=str(R/'full_timelines/scan_verification.json') if timeline_verification else None,
        additional_full_timeline_source_reviews=additional_source_reviews,
        full_timeline_human_source_review=dict(path=str(human_review_path),sha256=sha(human_review_path)) if human_review else None,
        full_timeline_human_handoff=dict(path=str(human_handoff_path),sha256=sha(human_handoff_path),summary=human_handoff['summary']) if human_handoff else None,
        human_existing_input_review=dict(path=str(human_reuse_path),sha256=sha(human_reuse_path),summary=human_reuse['summary']) if human_reuse else None,
        human_original_action_bindings=dict(path=str(human_bindings_path),sha256=sha(human_bindings_path)) if human_bindings else None,
        human_diagnostic_verification=dict(path=str(human_diagnostic_path),sha256=sha(human_diagnostic_path)) if human_diagnostic else None,
        human_diagnostic_visual_review=dict(path=str(human_visual_path),sha256=sha(human_visual_path)) if human_visual else None,
        scope=str(scope_path),summary=summary,scenes=scenes,objects_file=str(OUT/'objects.json'),source_artifacts=sources,
        generation_runs=generation_runs,
        full_timeline_generation_runs=full_runs,
        full_timeline_sampled_diagnostic_reviews=sampled_reviews,
        individual_issue_policy=issue_policy,
        large_vehicle_source_policy=dict(path=str(POLICY_PATH),sha256=sha(POLICY_PATH)) if POLICY_PATH.exists() else None,
        large_vehicle_admission_blocks=scale_blocks,
        registration_runs=registration_runs,
        alternate_registered_binding_evidence=str(R/'existing_registered_binding_matches.json') if binding_matches else None,
        diagnostic_insertion_pilots=pilots,
        rules=dict(qwen_enabled=False,combination='all_eligible_once',minimum_objects_at_reference=minimum_objects,
                   human_singleton_exception=False,minimum_qualified_humans_for_reference_exception=None,
                   active_source_track='rigid',human_work_scheduled=False,
                   extra_quality_review_when_count_exceeds=6,max_objects=None,max_times_per_instance=None,max_times_per_clip=10,
                   sampling_hz=None,reserve_gib=5,camera_count=6,height=900,width=1600),
        disk_free_gib=round(shutil.disk_usage(OUT).free/2**30,2),
        notes=['Unprefixed legacy stage counts refer to one candidate middle capture per scene. full_timeline_* fields refer to the full-time-range worklists; neither implies completed clip allocation.',
               'human_candidates_pending_in_new40 is historical center-only scope; use full_timeline_human_* for current human sequence review progress.',
               'The 55 previous demo objects are reused screening results, not new objects generated this run.',
               'Source admission counts precede mask review; source rejections discovered during mask review are reported separately.',
               'SAM output is not visual acceptance; native actor mapping is not final removal/geometry acceptance.',
               'Missing actor binding retains source candidates and routes them to the existing registration workflow.',
               'Historical published dataset counts are excluded from all new production counts.',
               'Candidate source times do not count as finalized retained output times.'])
    report['notes'].append('objects.json preserves historical stage evidence; current admission additionally applies large_vehicle_admission_blocks by real instance identity.')
    report['full_timeline_mask_review']=dict(path=str(full_mask_path),sha256=sha(full_mask_path)) if full_mask else None
    report['new_publications']=publications
    temporal_root=R/'full_timelines/cohort01/temporal_review'
    temporal_path=temporal_root/'member_reviews.json'
    temporal=None
    if temporal_path.exists():
        temporal=read(temporal_path)
        prepared_packets=read(temporal_root/'packets.json')
        packet_refs={(r['scene'],r['review_id']):r for r in prepared_packets}
        reviewed_keys={(r['scene'],r['review_id']) for r in temporal['reviews']}
        assert len(reviewed_keys)==len(temporal['reviews'])==temporal['summary']['reviewed_packets']
        assert reviewed_keys<=set(packet_refs)
        for row in temporal['reviews']:
            ref=packet_refs[(row['scene'],row['review_id'])]
            assert sha(ref['packet'])==ref['sha256']==row['packet']['sha256']
        summary.update(temporal_packets_prepared=len(prepared_packets),
            temporal_packets_source_reviewed=len(reviewed_keys),
            temporal_packets_source_review_pending=len(prepared_packets)-len(reviewed_keys),
            temporal_source_reviewed_scenes=temporal['summary']['scenes'])
        report['full_timeline_temporal_member_review']=dict(path=str(temporal_path),sha256=sha(temporal_path),
            summary=temporal['summary'],final_membership_approved=False)
    write(OUT/'report.json',report);write(OUT/'objects.json',objects)
    for name,rows,fields in [('scenes.csv',scenes,['scene','stage_zh','source_accepted_objects','objects_in_multiobject_preparation','masks_completed','mask_reviews_completed','masks_accepted','native_actor_bindings','missing_current_actor_binding','generation_input_objects','generated_assets','new_rendered_groups','new_published_groups']),
                            ('objects.csv',objects,list(objects[0]))]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r[k] for k in fields} for r in rows)
    def td(value):return '<td>'+escape('待查' if value is None else str(value))+'</td>'
    html=['<!doctype html><meta charset="utf-8"><title>首批 50 场景生产进度报告</title><style>body{font:15px system-ui;margin:32px;color:#243044;max-width:1600px}table{border-collapse:collapse;width:100%}th,td{padding:9px;border-bottom:1px solid #ccd5df;text-align:left}th{background:#eaf0f7;position:sticky;top:0}a{color:#125bb8}aside{background:#fff3d6;padding:16px}h1{font-size:27px}.metrics{display:flex;gap:15px;flex-wrap:wrap}.metric{background:#edf4fb;padding:18px}small{color:#566576}</style>',
          '<h1>首批 50 个 nuScenes 场景：批量生产进度报告</h1>',
          '<p>更新：'+report['updated_utc']+'。状态：进行中，尚未完成数据生产。</p>',
          '<aside>首批验收范围：固定 50 个场景各自的完整时间范围。当前仅处理刚体；参考时刻两个合格对象即可，每段 1～10 个真实时刻，同一实例可跨片段复用且累计不限 10 次。旧阶段计数作为历史进度保留，不代表整场景筛选完成。生成成功的数据直接保存，复用已完成检查，不反复逐帧审核。</aside><div class="metrics">']
    for title,key in [('全时域筛选完成场景','scenes_with_full_timeline_screening_complete'),('参考时刻已审场景','scenes_with_reviewed_center'),('源对象候选','source_accepted_objects'),('进入多对象预处理','objects_in_multiobject_preparation'),('分割完成','masks_completed'),('mask 已目视检查','mask_reviews_completed'),('三维生成完成','generated_assets'),('形状通过，进入回插检查','geometry_passed_for_insertion'),('单资产六相机验证渲染','diagnostic_six_camera_insertion_pilots'),('已发布完整六相机组（含合格单人）','new_published_six_camera_groups')]:
        html.append('<p class="metric">'+title+'<br><b>'+str(summary[key])+'</b></p>')
    html += ['</div><p>数量规则：参考时刻至少两个合格刚体，超过六个重点检查小目标、遮挡及生成适用性，不设固定上限。人体仅保留历史结果，当前不调度。</p><p>规则：不用 Qwen；原始 GT 质量先于资产去重；每时刻全部合格对象只做一种组合；每段 1～10 个时刻，同一实例可跨段复用；不要求长时参考对象；6 Hz 尚未作为默认；六相机 900×1600；磁盘保留 5 GiB。</p>',
             '<p>'+link(OUT/'report.json','机器可读报告')+' · '+link(OUT/'scenes.csv','50 场景 CSV')+' · '+link(OUT/'objects.csv','对象清单 CSV')+' · '+link(R/'pipeline_audit.html','现有 pipeline 核查')+'</p>',
             '<p>资产分流：'+escape(str(summary['asset_actions']))+'。当前权重缺少独立 actor 的对象保留源候选，转入既有登记工作流；不能由此判定源图不可用。</p>',
             '<p>生成批次状态：'+escape(str([{k:v for k,v in r.items() if k in ['stage','objects']} for r in generation_runs]))+'。生成中不等于资产或数据已验收。源图初审后，在 mask 复核发现的源遮挡不合格数：'+str(summary['source_rejected_on_mask_recheck'])+'。</p>',
             '<p>生成形状问题、本批暂缓：'+str(summary['geometry_held_for_correction'])+'；原生尺寸比例检查拦截：'+str(summary['native_proportion_rejections'])+'。单资产验证渲染仅用于检查删除、位置和朝向，不计作最终多对象训练组合。</p>',
             '<p>已目视审查回插资产：'+str(summary['diagnostic_insertion_visual_reviews'])+'；基本位置可用、待联合验证：'+str(summary['diagnostic_native_placement_acceptable'])+'；位置、比例或遮挡问题、本批暂缓：'+str(summary['diagnostic_insertion_correction_required'])+'。尚未完成原生绑定探查的对象：'+str(summary['native_probes_pending'])+'，不提前标记为缺少删除绑定。</p>',
             '<table><thead><tr>'+''.join('<th>'+s+'</th>' for s in ['场景','原参考时刻阶段','源图通过','mask 完成 / 审过','当前 actor 已绑定 / 待登记','生成输入','新六相机组','证据'])+'</tr></thead><tbody>']
    if human_review:
        html.insert(3,'<aside><b>人体源序列初审：</b>已审 '+str(human_review['reviewed'])+' 个，'+str(human_review['source_sequences_proceed'])+' 个继续实际分割、身份及姿态动作检查，'+str(human_review['source_sequences_rejected'])+' 个排除，待初审 '+str(human_review['pending'])+' 个。采用每人源窗口内 7 个真实曝光样例；源阶段通过本身不授予生成或回插资格。'+link(human_root/'source_review/index.html','逐对象原因、序列图及资产衔接')+'。</aside>')
    if human_handoff:
        html.insert(4,'<p>人体后续清单中 '+str(human_handoff['summary']['existing_exact_asset_matches'])+' 个已匹配明确历史资产绑定，优先核查复用；另有跨场景身份线索待确认，不能把标注实例数量当作去重后人数。'+link(human_root/'source_review/objects.csv','人体对象 CSV')+' · '+link(human_handoff_path,'机器可读工作单')+'。缺少 mask、姿态或原始时间对齐的项不会标记为可执行。</p>')
    if human_reuse:
        html.insert(5,'<aside><b>历史人体输入复核（当前不调度）：</b>'+str(summary['human_existing_inputs_reviewed'])+' 个已审，'+str(summary['human_existing_inputs_pose_passed'])+' 个输入与姿态检查通过，'+str(summary['human_existing_inputs_deferred'])+' 个因头部缺失、携带物丢失或旁人/背景混入等问题本批跳过。'+link(human_root/'reuse_review01/index.html','原图、实际分割与骨架对照及结论')+'。已恢复原始动作对齐和 actor 归属 '+str(summary['human_original_action_native_bindings'])+' 个；六相机诊断渲染完成并校验 '+str(summary['human_verified_diagnostic_six_camera_groups'])+' 组。此阶段仍不计入最终数据产量。</aside>')
    if human_visual:
        html.insert(6,'<p>人体实际回插图已审 '+str(human_visual['reviewed'])+' 个，基本位置、比例和姿态可用 '+str(human_visual['placement_acceptable'])+' 个，明显问题本批跳过 '+str(human_visual['deferred'])+' 个。'+link(human_root/'diagnostics01/review/index.html','实拍、原重建与回插对照')+' · '+link(human_visual_path,'逐对象审核结论')+'。以上为历史人体结果，当前不调度后续处理。</p>')
    if full_mask:
        html.insert(7,'<p>新增全时域非人体输入：实际分割完成 '+str(summary['full_timeline_new_masks_completed'])+' 份，已审 '+str(full_mask['reviewed'])+'，通过 '+str(full_mask['mask_accepted'])+'，本批跳过 '+str(full_mask['deferred'])+'，待审 '+str(full_mask['pending'])+'。'+link(R/'full_timelines/masks01/report.html','新增对象、实际 mask 和逐项结论')+'。该统计独立于上方历史中心时刻的 316 份输入，不混算为已生成资产。</p>')
    if temporal:
        html.insert(8,'<aside>短片段逐时刻可见性审核：已准备 '+str(summary['temporal_packets_prepared'])+' 个候选短片段，已审 '+str(summary['temporal_packets_source_reviewed'])+' 个，待审 '+str(summary['temporal_packets_source_review_pending'])+' 个，已审涉及 '+str(summary['temporal_source_reviewed_scenes'])+' 个场景。现有记录继续复用；当前按两个及以上刚体、每段 1～10 时刻安排片段，实例可跨段复用。人体不加入当前成员；候选不计作已发布成品。'+link(temporal_path,'逐时刻审核记录')+'。</aside>')
    if publications:
        html.insert(8,'<aside>新数据实际发布 '+str(len(published_groups))+' 组六相机时刻、'+str(len(published_exposures))+' 个相机观测。其中合格人体片段 '+str(summary['new_published_human_only_six_camera_groups'])+' 组，多对象片段 '+str(summary['new_published_multiobject_six_camera_groups'])+' 组。'+link(human_root/'clips01/HN0229/index.html','首个人体短片段实拍与回插对照')+'。'+link(R/'full_timelines/retained_times_ledger.json','全局实例时刻账本')+'。</aside>')
        for clip_page in sorted(R.glob('full_timelines/rigid_clips*/*/index.html')):
            if (clip_page.parent/'publication.json').exists():
                html.insert(9,'<p>'+link(clip_page,'已发布多对象片段：'+clip_page.parent.name)+'；包含原图、实际联合回插、完整成员与逐相机曝光记录。</p>')
    if timeline_verification:
        write_timeline_overview(timeline_verification,additional_source_reviews)
        if (R/'full_timelines/index.html').exists():
            html.insert(-1,'<p>'+link(R/'full_timelines/index.html','查看首批 50 场景全时域源对象审核总表')+'</p>')
        html.insert(-1,'<aside>全时域推进：'+str(summary['full_timeline_metadata_scanned_scenes'])+' 个场景已完成真实曝光元数据扫描，共 '+str(summary['full_timeline_raw_six_camera_groups'])+' 组六相机曝光。这是待筛选的时间覆盖，不是最终可用数量。'+link(R/'full_timelines/scan_verification.json','扫描核验')+' · '+link(R/'full_timelines/raw_metadata_coverage_verification.json','与 nuScenes 原始元数据逐条核对')+'。新增源图已目视检查 '+str(summary['additional_full_timeline_source_instances_reviewed'])+' 个实例，通过 '+str(summary['additional_full_timeline_source_instances_accepted'])+' 个；尚待 mask、去重、绑定及短片段分配。</aside>')
        for review in additional_source_reviews:
            html.insert(-1,'<p>'+link(review['gallery'],review['scene']+' 全时域新增源图与结论')+'：审核 '+str(review['reviewed'])+' 个，源图通过 '+str(review['accepted'])+' 个。</p>')
    if issue_policy:
        html.insert(-1,'<aside>最新执行调整：问题对象记录后本批跳过，不追加个体修复或重生。轻微悬浮、边缘、纹理和灯具差异不阻塞。当前已记录 '+str(len(deferred))+' 个对象暂缓，涵盖各阶段问题；剩余 '+str(summary['active_candidates_after_issue_filter'])+' 个候选继续必要验证，仍不等于最终合格数据。'+link(R/'deferred_objects.json','逐对象原因清单')+'</aside>')
    if POLICY_PATH.exists():
        html.insert(-1,'<aside>新增源对象规则：超长挂车、集装箱半挂和超大货车即使源图清楚，也因资产生成易失真而排除。普通尺寸货车仍按质量筛选；尺寸只触发复核，不是用户指定的统一米数上限。原参考时刻候选中新增排除 '+str(summary['large_vehicle_newly_excluded_active_candidates'])+' 个此前未暂缓的实例。'+link(POLICY_PATH,'规则及逐实例记录')+'。旧阶段产物作为证据保留，不代表仍获准生成或回插。</aside>')
    for row in scenes:
        html.append('<tr>'+td(row['scene'])+td(row['stage_zh'])+td(row['source_accepted_objects'])+
            td(f"{row['masks_completed']} / {row['mask_reviews_completed']}")+td(f"{row['native_actor_bindings']} / {row['missing_current_actor_binding']}")+
            td(row['generation_input_objects'])+td(row['new_rendered_groups'])+'<td>'+link(row['six_cameras'],'六相机原图')+' · '+link(row['candidate'],'候选')+'</td></tr>')
    html.append('</tbody></table><p>待完成：全时间范围的刚体片段筛选、资产复用或生成、完整成员联合回插及保存。人体单独保留且不调度；已暂缓的少量问题对象不反复修复。</p>')
    html.append('<h2>回插验证结果</h2><p>以下为单资产检查记录；最终发布需要同一时刻全部合格对象共同插入。</p><table><tr><th>场景 / 实例</th><th>检查结论</th><th>实拍与回插对照</th></tr>')
    for token,review in sorted(insertion_reviews.items()):
        html.append('<tr>'+td(review['scene']+' / '+token)+td(review['note'])+'<td>'+ ' · '.join(link(p['path'],p['camera']) for p in review['panels'])+'</td></tr>')
    html.append('</table><h2>删除绑定与补登记</h2><p>已找到 '+str(len(alternate_bindings))+' 个可沿用的历史登记绑定，仍需与本批场景统一接入。补登记只补足原对象归属，不代表筛选、资产生成或最终数据通过。</p>')
    for run in registration_runs:
        runtime=run.get('runtime') or {}
        html.append('<p>'+escape(run['scene'])+'：'+escape(str(runtime.get('phase','等待状态')))+'；记录步数 '+str(runtime.get('step','待记录'))+' / 30000；'+link(run['launch_receipt'],'训练启动记录')+'</p>')
    html.append('<h2>对象输入与待处理项</h2><p>“源图通过”不等于资产或数据验收。分割待修、备用视图、人体动作支持和删除绑定分别记录。</p>')
    action_labels={'needs_generation':'需要生成','reuse_existing':'匹配已有资产','complete_preprocessing_or_existing_asset_review':'补预处理／复核已有资产','dedup_incomplete_hold':'去重证据待补'}
    for scene in scenes:
        members=[o for o in objects if o['scene']==scene['scene']]
        html.append('<details><summary>'+escape(scene['scene'])+'：'+str(len(members))+' 个对象进入预处理</summary><table><tr><th>对象 / 类别</th><th>资产分流</th><th>mask</th><th>生成与回插检查</th><th>待处理说明</th><th>证据</th></tr>')
        for obj in members:
            evidence=[link(obj['source_image'],'原图')]
            if obj['segmented_input']:evidence.append(link(obj['segmented_input'],'分割输入'))
            if obj['mask_review_evidence']:evidence.append(link(obj['mask_review_evidence'],'mask 对照'))
            if obj['geometry_comparison']:evidence.append(link(obj['geometry_comparison'],'源图与资产 16 视角'))
            if obj['canonical_package']:evidence.append(link(obj['canonical_package'],'回插资产包'))
            generated='已生成' if obj['generation_complete'] else '未生成'
            geometry_label={'proceed_to_insertion':'整体形状通过，待回插验收','hold_source_geometry_correction':'形状不合格，本批跳过','not_reviewed':'未审生成形状'}[obj['geometry_status']]
            status=generated+'；'+geometry_label+'；'+obj['insertion_job_stage']
            if obj['instance_token'] in scale_blocks:status='大车适用性规则拦截；'+scale_blocks[obj['instance_token']]['reason']+'；'+status
            if obj['batch_disposition']=='defer_without_individual_repair':status='本批跳过，不追加个体修复；'+status
            note='；'.join(v for v in [obj['mask_issue'],obj['geometry_note'],obj['removal_status']] if v)
            html.append('<tr>'+td(str(obj['demo_id'])+' / '+obj['category']+' / '+obj['instance_token'])+td(action_labels[obj['asset_action']])+td(obj['mask_status'])+td(status)+td(note)+'<td>'+' · '.join(evidence)+'</td></tr>')
        html.append('</table></details>')
    (OUT/'report.html').write_text('\n'.join(html))
    write(OUT/'verification.json',dict(scope_scenes=len(names),unique_instances=len(objects),all_scenes_in_authorized_scope=True,
        excluded_scene_count=0,valid_segmented_instances=summary['masks_completed'],report_sha256=sha(OUT/'report.json'),
        counts_are_not_final_production=True))
    print(summary)


if __name__=='__main__':main()
