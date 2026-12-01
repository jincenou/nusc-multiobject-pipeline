"""Bridge reviewed source packets to the existing supplement preparation format.

Writes selected.json, gpu0..7/sources.json, verified reused segmentation,
per-capture membership and a readable CSV. Never starts generation/rendering.
Dedup happens AFTER source decisions, using explicit identity/binding evidence.
"""
import argparse
import copy
import csv
from pathlib import Path

from tools.source_screening_state import read, write, sha, valid_segment, digest, reserve
from tools.supplement_library_dedup import library_index
from tools.asset_version_exclusions import excluded_version
from tools.prepare_source_screening import C


def historical_index(scenes, queue_path, wanted):
    queue = read(queue_path)
    entries = {r['scene']:r for r in queue['scenes']}
    index, evidence = {}, {}
    for scene in scenes:
        entry = entries.get(scene)
        ev = dict(scene=scene, missing=[], manifests=[], plans_checked=0)
        if not entry or not Path(entry['manifest']).is_file():
            ev['missing'].append(entry['manifest'] if entry else 'scene_not_in_configured_history')
            evidence[scene] = ev
            continue
        manifest = Path(entry['manifest'])
        ev['manifests'].append(dict(path=str(manifest), sha256=sha(manifest)))
        plans = {m['plan'] for b in read(manifest)['bundles'] for m in b['members']}
        matched = set()
        for p in sorted(plans):
            path = Path(p)
            if not path.is_file():
                ev['missing'].append(p)
                continue
            row = read(path)
            ev['plans_checked'] += 1
            token = row.get('instance_token')
            if token not in wanted:
                continue
            asset = row.get('asset')
            key = (token, asset, row.get('asset_id'))
            if key in matched:
                continue
            matched.add(key)
            source = row.get('source_observation', {})
            index.setdefault(token, []).append(dict(asset_id=row.get('asset_id'), path=asset,
                 payload_present=bool(asset and Path(asset).is_file()),
                 status='historical_binding_requires_current_asset_validation',
                 action='hold_existing_for_review', binding_plan=p, binding_sha256=sha(p),
                 source_observation=source, quality_approved=row.get('quality_approved', False)))
        evidence[scene] = ev
    return index, evidence


def disposition(matches, history_complete):
    usable = [m for m in matches if m.get('action') == 'reuse_existing' and not m.get('excluded_version')]
    if usable:
        return 'reuse_existing'
    if matches and all(m.get('excluded_version') for m in matches):
        return 'needs_generation' if history_complete else 'dedup_incomplete_hold'
    if matches:
        return 'complete_preprocessing_or_existing_asset_review'
    return 'needs_generation' if history_complete else 'dedup_incomplete_hold'


def build(prepared, reviews, output, history_queue, reuse_segmented=None, admissions=None, ownership=None):
    prepared, output = Path(prepared), Path(output).resolve()
    reserve(output)
    output.mkdir(parents=True, exist_ok=True)
    jobs = {r['job_id']:r for r in read(prepared/'jobs.json')}
    report = read(reviews)
    reviewed = {jid:r for r in report['results'] for jid in r['job_ids']}
    explicit = {r['job_id']:r for r in read(admissions)} if admissions else {}
    eligible, held = [], []
    for original in read(prepared/'objects.json'):
        row = copy.deepcopy(original)
        accepted = []
        reasons = []
        for jid in row['source_job_ids']:
            job = jobs[jid]
            from tools.qwen_source_screening import hard_decision
            gate = hard_decision(job)
            result = reviewed.get(jid)
            if not result or result['image_sha256'] != [sha(p) for p in job['images']]:
                reasons.append('missing_or_stale_source_review')
                continue
            if sha(job['view']['source']) != job['source_sha256']:
                reasons.append('source_changed')
                continue
            admission = explicit.get(jid)
            if admission:
                if (admission['source_sha256'] != job['source_sha256'] or
                        admission['image_sha256'] != [sha(p) for p in job['images']] or
                        not admission.get('reviewer') or not admission.get('evidence') or
                        sha(admission['evidence']) != admission['evidence_sha256']):
                    raise ValueError('Explicit admission lacks matching source/evidence: '+jid)
                # An explicit review cannot waive task-level exclusions or size/identity checks.
                if not gate or gate['decision'] == 'accept':
                    result = dict(result, decision=admission['decision'], reasons=[admission['reason']],
                                  authority='explicit_source_review')
            # Triage-only model accepts cannot slip into production via an old report.
            permitted = result['decision'] == 'accept' and result.get('authority') in {'user', 'explicit_source_review'}
            if gate and gate['decision'] != 'accept':
                permitted = False
                reasons.extend(gate['reasons'])
            if permitted:
                accepted.append(job['view'])
            else:
                reasons.extend(result['reasons'])
        if not accepted or row['category'].startswith('human.') or row['scene_excluded']:
            held.append(dict(scene=row['scene'], instance_token=row['instance_token'], candidate_id=row['candidate_id'],
                             stage='source', reasons=sorted(set(reasons or ['specialized_human_intake']))))
            continue
        accepted.sort(key=lambda v:v.get('score',0), reverse=True)
        row.update(selected_view=accepted[0], source_views=accepted,
                   review_id=row['scene']+'_'+row['instance_token'],
                   source_review_status='accepted_for_segmentation_pilot',
                   source_review_note='Exact source admission; mask, asset geometry and insertion require separate evidence.',
                   native_actor_expected_from_current_parser=False, removal_status='native_binding_pending',
                   generation_ready=False, insertion_ready=False)
        eligible.append(row)
    return finish_handoff(eligible, held, read(prepared/'captures.json'), output, history_queue,
                          reviews, reuse_segmented, ownership)


def build_manual(prepared, output, history_queue, reuse_segmented=None, ownership=None):
    """Use explicit Codex source decisions directly; no VLM reports or calls."""
    from tools.raw_source_candidate_policy import size_rejection, reviewed_rejection
    prepared, output = Path(prepared), Path(output).resolve()
    eligible, held, evidence = [], [], []
    for original in read(prepared/'objects.json'):
        row = copy.deepcopy(original)
        candidate = read(row['source_candidate'])
        review_path = candidate['source_review']
        review = read(review_path)
        if (sha(review_path) != candidate['source_review_sha256'] or
                sha(review['candidate']) != review['candidate_sha256'] or
                review['method'] != 'raw_images_no_qwen' or
                review['reviewer'] != 'codex_direct_visual_review' or
                review['scene'] != row['scene'] or
                review['sample_token'] != candidate['sample_token']):
            raise ValueError('Stale or mismatched direct source review')
        if any(sha(p['path']) != p['sha256'] for p in review['pages']):
            raise ValueError('Reviewed source gallery changed')
        accepted = []
        for view in row['source_views']:
            decision = next((d for d in review['decisions'] if
                            d['instance_token'] == row['instance_token'] and
                            d['sample_data_token'] == view['sample_data_token']), None)
            if not decision or decision['decision'] != 'accept_source':
                continue
            if decision['source_sha256'] != view['source_sha256'] or sha(view['source']) != view['source_sha256']:
                raise ValueError('Reviewed source bytes changed')
            if size_rejection(row['category'], view['bbox_xyxy']) or reviewed_rejection(
                    row['scene'], row['instance_token'], candidate['sample_token'], view['sample_data_token']):
                raise ValueError('Direct review cannot waive size or explicit exclusions')
            accepted.append(view)
        if not accepted or row['scene_excluded'] or row['category'].startswith('human.'):
            held.append(dict(scene=row['scene'], instance_token=row['instance_token'], candidate_id=row['candidate_id'],
                             stage='source', reasons=['no_valid_direct_nonhuman_source_admission']))
            continue
        row.update(selected_view=accepted[0], source_views=accepted,
                   review_id=row['scene']+'_'+row['instance_token'],
                   source_review_status='accepted_for_segmentation_pilot',
                   source_review_note='Direct visual source review; mask, geometry and insertion remain separate checks.',
                   source_review_evidence=dict(path=review_path, sha256=sha(review_path)),
                   native_actor_expected_from_current_parser=False, removal_status='native_binding_pending',
                   generation_ready=False, insertion_ready=False)
        eligible.append(row)
        evidence.append(row['source_review_evidence'])
    write(output/'manual_source_reviews.json', evidence)
    return finish_handoff(eligible, held, read(prepared/'captures.json'), output, history_queue,
                          output/'manual_source_reviews.json', reuse_segmented, ownership)


def finish_handoff(eligible, held, captures, output, history_queue, reviews, reuse_segmented=None, ownership=None):
    output = Path(output).resolve()
    reserve(output)
    output.mkdir(parents=True, exist_ok=True)
    for capture in captures:
        capture['source_accepted_instances'] = sorted({r['instance_token'] for r in eligible if r['candidate_id']==capture['candidate_id']})
        capture['pending_instances'] = sorted({r['instance_token'] for r in held if r['candidate_id']==capture['candidate_id']})
        capture['combination_policy'] = 'all_eligible_once'
        capture['final_membership_ready'] = False
        capture['reason'] = 'source_only; per-time insertion, native removal and global short-clip assignment pending'
    multi = {c['candidate_id'] for c in captures if len(c['source_accepted_instances'])>=2}
    selected = {}
    for row in eligible:
        if row['candidate_id'] not in multi:
            held.append(dict(scene=row['scene'],instance_token=row['instance_token'],stage='multiobject',
                             reasons=['no_second_admitted_instance_at_this_candidate_yet']))
            continue
        token = row['instance_token']
        refs = selected.get(token, {}).get('candidate_memberships', []) + [row['candidate_id']]
        if token not in selected or row['selected_view'].get('score',0)>selected[token]['selected_view'].get('score',0):
            selected[token] = row
        selected[token]['candidate_memberships'] = sorted(set(refs))
    rows = list(selected.values())
    live, live_evidence = library_index()
    history, history_evidence = historical_index({r['scene'] for r in rows}, history_queue, set(selected))
    rules = read(C.parents[2]/'policies/asset_version_exclusions.json')['asset_exclusions']
    old_segments = {}
    if reuse_segmented:
        for asset in read(reuse_segmented):
            for view in asset['views']:
                if valid_segment(view):
                    key = (asset['instance_token'], view['sample_data_token'], digest(view['bbox_xyxy']), view['source_sha256'])
                    old_segments[key] = view
    reused, pending_segmentation = [], []
    for row in rows:
        token = row['instance_token']
        matches = copy.deepcopy(live.get(token, [])) + copy.deepcopy(history.get(token, []))
        for match in matches:
            if match.get('payload_present'):
                exclusion = excluded_version(row['scene'], match['asset_id'], token, match['path'], rules)
                if exclusion:
                    match['excluded_version'] = exclusion
                    match['action'] = 'excluded_asset_version'
        complete = not history_evidence[row['scene']]['missing']
        row['asset_matches'] = matches
        row['asset_action'] = disposition(matches, complete)
        row['dedup_evidence'] = dict(live_library=live_evidence, history=history_evidence[row['scene']],
                                     scope='current library plus explicitly configured historical binding queue')
        views, pending = [], []
        for v in row['source_views']:
            key = (token, v['sample_data_token'], digest(v['bbox_xyxy']), v['source_sha256'])
            if key in old_segments:
                views.append(old_segments[key])
            else:
                pending.append(v)
        if views:
            reused.append(dict(review_id=row['review_id'],scene=row['scene'],instance_token=token,
                               category=row['category'],views=views, native_actor_expected=False,
                               source_review_note=row['source_review_note']))
        row['preprocessing_status'] = 'segmentation_pending' if pending else 'mask_visual_admission_pending'
        row['reused_segmented_views'] = len(views)
        if ownership:
            native_path=Path(ownership)/row['scene']/'native.json'
            if native_path.is_file():
                native=read(native_path)
                checkpoint=Path(row['checkpoint'])
                valid=(native.get('checkpoint')==str(checkpoint) and checkpoint.is_file() and
                       checkpoint.stat().st_mtime_ns<=native_path.stat().st_mtime_ns and
                       native.get('actor_position_max_error_m',float('inf'))<1e-5 and
                       native.get('actor_rotation_max_error',float('inf'))<1e-5)
                actor=next((a for a in native.get('actors',[]) if a['instance_token']==token and a['gaussians']>0),None)
                if valid:
                    target=output/'ownership'/row['scene']/'native.json'
                    target.parent.mkdir(parents=True,exist_ok=True)
                    if not target.exists():target.symlink_to(native_path.resolve())
                    elif target.resolve()!=native_path.resolve():raise ValueError('Conflicting native ownership evidence')
                    row['native_ownership_evidence']=dict(path=str(native_path.resolve()),sha256=sha(native_path))
                    row['native_actor_expected_from_current_parser']=bool(actor)
                    row['removal_status']='native_actor_mapping_found_pending_capture_removal_validation' if actor else 'no_separately_removable_native_actor'
                    if actor:row['native_actor']=actor
        if pending:
            task = copy.deepcopy(row)
            task.update(selected_view=pending[0], source_views=pending)
            pending_segmentation.append(task)
    write(output/'selected.json', rows)
    write(output/'segmented_assets.json', reused)
    for gpu in range(8):
        write(output/f'gpu{gpu}/sources.json', pending_segmentation[gpu::8])
    write(output/'capture_membership_candidates.json', captures)
    write(output/'held.json', held)
    write(output/'existing_asset_reuse.json', dict(library=live_evidence, history=history_evidence,
          objects=[dict(instance_token=r['instance_token'],action=r['asset_action'],matches=r['asset_matches']) for r in rows]))
    with (output/'objects.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['scene','instance_token','category','asset_action','preprocessing_status','removal_status','generation_ready','insertion_ready'])
        writer.writeheader()
        writer.writerows({k:r[k] for k in writer.fieldnames} for r in rows)
    result = dict(schema_version=1, source_eligible=len(eligible), selected_multiobject_instances=len(rows),
                  held_records=len(held), segmentation_tasks=len(pending_segmentation),
                  reused_segmentation_views=sum(len(r['views']) for r in reused),
                  asset_actions={action:sum(r['asset_action']==action for r in rows) for action in
                    ['reuse_existing','complete_preprocessing_or_existing_asset_review','needs_generation','dedup_incomplete_hold']},
                  generation_ready=0, insertion_ready=0, production_enabled=False,
                  source_reviews=str(Path(reviews).resolve()), source_reviews_sha256=sha(reviews),
                  required_next=['explicit_mask_admission','native_removal_binding','short_clip_assignment_and_budget',
                                 'generated_or_reused_asset_geometry_review','joint_insertion_validation'])
    write(output/'screening_handoff.json', result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--reviews',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--history-queue',type=Path,default=C/'production_packages_v12/queue.json')
    p.add_argument('--reuse-segmented',type=Path)
    p.add_argument('--admissions',type=Path,help='Explicit source reviews bound to packet/source/evidence hashes')
    p.add_argument('--ownership',type=Path,help='Existing per-scene native.json evidence to validate and reference')
    a=p.parse_args()
    print(build(a.prepared,a.reviews,a.output,a.history_queue,a.reuse_segmented,a.admissions,a.ownership))


if __name__=='__main__':main()
