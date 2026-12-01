"""Apply the user's bounded demo feedback while preserving published object IDs."""
from collections import Counter
import hashlib
from pathlib import Path
import shutil
import time

from PIL import Image

from tools.build_raw_multiobject_demo import ROOT, RUN, read, write, load_scene, draw_demo
from tools.raw_source_candidate_policy import size_rejection, POLICY_PATH, FEEDBACK_PATH

C = RUN / 'consolidated_preparation_20261128'
M = C / 'multiobject_rebuild_v1'
D = M / 'demos'


def main():
    human_report = read(M/'human_demo_intake_audit.json')
    human_by_token = {r['instance_token']: r for r in human_report['items']}
    explicit = {
        ('scene-0816', 'O03'): ('exclude', 'source_does_not_reliably_constrain_whole_shape_and_appearance', 'd9f69f9a-e0de-4185-98c7-a10806437c25'),
        ('scene-0816', 'O11'): ('exclude', 'user_rejected_native_source_too_small', '3ecf83f0-fe09-4d35-8cc2-d73b1709b5ab'),
        ('scene-0816', 'O13'): ('exclude', 'user_rejected_native_source_too_small', '3ecf83f0-fe09-4d35-8cc2-d73b1709b5ab'),
        ('scene-1081', 'O01'): ('accept_source_candidate', 'user_accepted_night_source_demo', '41c7e6b2-e053-448b-86fc-f94695c67160'),
        ('scene-1081', 'O02'): ('accept_source_candidate', 'user_accepted_night_source_demo', '41c7e6b2-e053-448b-86fc-f94695c67160'),
    }
    # These source boxes contain much foreground from another car. Their size
    # alone cannot justify keeping the intended, substantially occluded target.
    appearance_holds = {('scene-0238', 'O02'), ('scene-0238', 'O15')}
    decisions, summaries = [], []
    time_policy_path = ROOT/'policies/object_time_exclusions.json'
    time_policy = read(time_policy_path)
    for name in ['scene-0238', 'scene-0816', 'scene-1081']:
        original_path = D/name/'reviewed/candidate.json'
        row = read(original_path)
        out = D/name/'reviewed_v2'
        exclusions, held = {}, []
        for member in row['members']:
            key = name, member['demo_id']
            v = member['selected_view']
            reason = None
            author = 'assistant_applying_source_policy'
            annotation = None
            decision = 'retain_source_candidate'
            if key in explicit:
                decision, reason, annotation = explicit[key]
                author = 'user'
            elif member['category'].startswith('human.'):
                audit = human_by_token[member['instance_token']]
                decision = 'pending_human_intake' if audit['current_capture_metadata_pass'] else 'exclude'
                reason = audit['source_review_status']
                member['source_review_status'] = reason
                member['human_intake_audit'] = str(M/'human_demo_intake_audit.json')
                member['insertion_ready'] = False
                member['generation_ready'] = False
                if decision == 'pending_human_intake':
                    held.append(member)
                exclusions[member['instance_token']] = reason
            else:
                failures = [size_rejection(member['category'], a['bbox_xyxy']) for a in member['source_views']]
                if all(failures):
                    decision, reason = 'exclude', size_rejection(member['category'], v['bbox_xyxy'])
                elif key in appearance_holds:
                    decision, reason = 'exclude', 'intended_car_substantially_occluded_by_nearer_car_source_shape_insufficient'
            if decision == 'exclude':
                exclusions[member['instance_token']] = reason
            if key in explicit or decision in ['exclude', 'pending_human_intake']:
                record = dict(scene=name, demo_id=member['demo_id'], instance_token=member['instance_token'],
                              sample_token=row['sample_token'], timestamp_us=row['timestamp_us'],
                              decision=decision, reason=reason, author=author, annotation_id=annotation,
                              source_sample_data_tokens=[a['sample_data_token'] for a in member['source_views']],
                              source_sha256=hashlib.sha256(Path(v['source']).read_bytes()).hexdigest(),
                              published_demo=str(D/name/'reviewed/demo.jpg'), source_candidate=str(original_path),
                              reviewed_scope='this_physical_capture_and_source; not scene-wide or asset certification')
                decisions.append(record)
                if decision == 'exclude' and author == 'user':
                    entry = dict(scene=name, instance_token=member['instance_token'],
                                 exposures=sorted([[e['camera'],e['sample_data_token'],e['timestamp_us']] for e in row['exposures']]),
                                 reason=reason, review_image=str(D/name/'reviewed/demo.jpg'), review_object_id=member['demo_id'],
                                 source_candidate=str(original_path), annotation_id=annotation)
                    existing = time_policy['object_time_exclusions']
                    if not any(e.get('annotation_id') == annotation and e['instance_token'] == member['instance_token'] for e in existing):
                        existing.append(entry)
            if decision == 'accept_source_candidate':
                member['user_source_review'] = dict(accepted=True, annotation_id=annotation,
                    scope='Raw scene and object source only; mask, asset correspondence and insertion remain to verify.')
        scene = load_scene(name)
        revised = draw_demo(scene, row, out, exclusions)
        revised['excluded_after_source_review'] = row['excluded_after_source_review'] + revised['excluded_after_source_review']
        revised['held_human_candidates'] = held
        revised['supersedes'] = str(original_path)
        revised['visual_review'] = dict(status='revised_after_user_feedback', stable_ids_from=str(original_path),
                                     human_candidates_not_counted_as_approved=True)
        write(out/'candidate.json', revised)
        write(out/'visual_decisions.json', dict(excluded=exclusions,
              retained=[m['instance_token'] for m in revised['members']],
              held_human_instances=[m['instance_token'] for m in held], policy=str(POLICY_PATH)))
        top = Image.open(out/'six_cameras.jpg').crop((0,0,1920,930))
        bottom = Image.open(out/'object_crops.jpg')
        combined = Image.new('RGB', (1920, 930+bottom.height), '#121923')
        combined.paste(top, (0,0)); combined.paste(bottom, ((1920-bottom.width)//2, 930))
        combined.save(out/'demo.jpg', quality=94)
        summary = dict(scene=name, instances=len(revised['members']),
                       categories=dict(Counter(m['category'] for m in revised['members'])),
                       held_human_candidates=len(held), generation_ready=False, insertion_ready=False,
                       sample_token=row['sample_token'], timestamp_us=row['timestamp_us'],
                       stable_demo_ids=[m['demo_id'] for m in revised['members']],
                       candidate_json=str(out/'candidate.json'), demo=str(out/'demo.jpg'))
        summaries.append(summary)
        print(name, summary['instances'], summary['stable_demo_ids'], 'held humans', len(held), flush=True)
    write(FEEDBACK_PATH, dict(version='demo_feedback_20261128_v1', updated=time.time(), decisions=decisions,
                            scope='Raw source screening; exact instances and capture/source tokens, no filename-only decisions.'))
    archive = M/'before_demo_feedback_v2'
    for p in [C/'current_progress.json', C/'execution_contract.json', D/'reviewed_summary.json', time_policy_path]:
        dest = archive/p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            shutil.copy2(p, dest)
    time_policy['version'] = 'object_time_review_20261128_v3'
    time_policy['updated'] = time.time()
    time_policy['raw_source_policy'] = str(POLICY_PATH)
    write(time_policy_path, time_policy)
    write(D/'reviewed_summary_v2.json', summaries)
    progress = read(C/'current_progress.json')
    progress.update(updated=time.time(), stage='source_demo_feedback_applied',
                    raw_demo_unique_instances=sum(r['instances'] for r in summaries),
                    held_human_candidates=sum(r['held_human_candidates'] for r in summaries),
                    demo_summary=str(D/'reviewed_summary_v2.json'), source_feedback=str(FEEDBACK_PATH),
                    source_policy=str(POLICY_PATH), human_intake_audit=str(M/'human_demo_intake_audit.json'))
    write(C/'current_progress.json', progress)
    contract = read(C/'execution_contract.json')
    contract.update(updated=time.time(), source_demo_summary=str(D/'reviewed_summary_v2.json'),
                    source_candidate_policy=str(POLICY_PATH), source_demo_feedback=str(FEEDBACK_PATH),
                    human_intake_audit=str(M/'human_demo_intake_audit.json'))
    write(C/'execution_contract.json', contract)


if __name__ == '__main__':
    main()
