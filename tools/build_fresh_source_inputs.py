"""Collect reviewed GT objects and per-capture membership without legacy asset lookup."""
import argparse
import copy
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import time

from tools.source_screening_state import read, write, sha, valid_segment, capture_identity
from tools.real_instance_identity import identity_aliases, canonical_instance
from tools.source_obstacle_policy import obstacle_source_block
from tools.generation_cohort import load_cohort


def evidence(path):
    return dict(path=str(path), sha256=sha(path))


def build(reviewed_root, output, cohort_path):
    reviewed_root, output = Path(reviewed_root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Use a new input revision; existing input batches are immutable')
    cohort = load_cohort(cohort_path)
    aliases = identity_aliases()
    objects, captures, reviewed = {}, {}, []
    for p in sorted((reviewed_root / 'frozen').glob('*/source_review.json')):
        review = read(p)
        if review['source_track'] != 'rigid' or not review['source_membership_review_complete']:
            raise ValueError('Incomplete rigid source review')
        index = read(review['index'])
        if sha(review['index']) != review['index_sha256']:
            raise ValueError('Source review index changed')
        link = evidence(p); reviewed.append(link)
        interval = index.get('interval_review')
        if interval and sha(interval['path']) != interval['sha256']:
            raise ValueError('Source interval evidence changed')
        subtypes = read(interval['path']).get('explicit_non_water_barrier_subtypes', {}) if interval else {}
        for frame in review['frames']:
            raw_frame = index['frames'][frame['frame_index']]
            raw_members = {m['instance_token']: m for m in raw_frame['members']}
            cid = capture_identity(dict(scene=review['scene'], **frame))
            row = dict(capture_id=cid, scene=review['scene'], capture_group_key=frame['capture_group_key'],
                       timestamp_us=frame['timestamp_us'], exposures=frame['exposures'], source_review=link,
                       source_qualified_instances=frame['source_qualified_instances'],
                       source_qualified_physical_instances=[canonical_instance(t, aliases) for t in frame['source_qualified_instances']],
                       source_window=review['candidate'], default_mode='singleframe', final_insertion_members_frozen=False)
            assert len(set(row['source_qualified_physical_instances'])) == len(row['source_qualified_physical_instances'])
            assert cid not in captures
            captures[cid] = row
            for token in frame['source_qualified_instances']:
                member = raw_members[token]; physical = canonical_instance(token, aliases)
                if physical not in objects:
                    objects[physical] = dict(physical_instance_token=physical, official_bindings={}, categories=set(),
                                             captures=set(), views={}, source_reviews={}, obstacle_subtypes={})
                obj = objects[physical]; obj['categories'].add(member['category']); obj['captures'].add(cid)
                obj['official_bindings'][token] = review['scene']; obj['source_reviews'][str(p)] = link
                if token in subtypes:
                    obj['obstacle_subtypes'][token] = dict(subtype=subtypes[token], evidence=interval)
                view = member['selected_view']
                obj['views'].setdefault(view['sample_data_token'], dict(view=copy.deepcopy(view),
                    scene=review['scene'], instance_token=token, source_review=link))

    # Consult only previously recorded source/mask references, never asset matches,
    # 3D payloads, historical plans or the asset library manifest.
    pools = set(); prior_mask_holds = set(); mask_hint_sources = []
    packages = [reviewed_root/'asset_input_package_all_v1.json', reviewed_root/'source_batch02/asset_input_package_v1.json',
                *sorted(reviewed_root.glob('source_batch0[345]/asset_tranche*/asset_input_package_v1.json'))]
    for p in packages:
        if not p.exists(): continue
        mask_hint_sources.append(evidence(p))
        for row in read(p)['objects']:
            if canonical_instance(row['instance_token'], aliases) not in objects: continue
            for hint in row.get('accepted_masks', []): pools.add(Path(hint['pool']))
            if row.get('prior_mask_issues'):
                prior_mask_holds.add(canonical_instance(row['instance_token'], aliases))
    override = reviewed_root / 'mask_execution_overrides_v4.json'
    if override.exists():
        for row in read(override)['objects']:
            if row['state'].startswith('defer_'): prior_mask_holds.add(canonical_instance(row['instance_token'], aliases))
    pools.update(p.parent for p in reviewed_root.glob('**/mask_visual_reviews.json'))
    masks = defaultdict(list); loaded_pools = []
    for pool in sorted(pools, key=lambda p: (not p.is_relative_to(reviewed_root), str(p))):
        paths = [pool/'selected.json', pool/'segmented_assets.json', pool/'mask_visual_reviews.json']
        if not all(p.is_file() for p in paths): continue
        selected = {r['review_id']: r for r in read(paths[0])}
        segmented = {r['review_id']: r for r in read(paths[1])}
        accepted = read(paths[2])
        if not isinstance(accepted, list): continue
        relevant = False
        for review in accepted:
            token = review.get('instance_token'); physical = canonical_instance(token, aliases) if token else None
            if physical not in objects or physical in prior_mask_holds: continue
            if review.get('decision') != 'accept_for_generation': continue
            rid = review.get('review_id')
            if rid not in selected or rid not in segmented: continue
            row, segment = selected[rid], segmented[rid]
            if row['instance_token'] != token or segment['instance_token'] != token: raise ValueError('Mask identity mismatch')
            view = segment['views'][review['view_index']]
            if not any(x['view']['rgba_path'] == view['rgba_path'] for x in masks[physical]):
                masks[physical].append(dict(selected=row, segmented=segment, view=view,
                    review=review, review_evidence=evidence(paths[2]), pool=str(pool)))
                relevant = True
        if relevant: loaded_pools.append(dict(pool=str(pool), files=[evidence(p) for p in paths]))

    selected_ready, segmented_ready, reviews_ready, selected_pending, entries = [], [], [], [], []
    for physical, obj in sorted(objects.items()):
        assert len(obj['categories']) == 1
        category = next(iter(obj['categories']))
        source = max(obj['views'].values(), key=lambda x: x['view'].get('score', x['view'].get('projected_area_pixels', 0)))
        valid = None
        for candidate in masks[physical]:
            if (candidate['selected']['scene'] != obj['official_bindings'].get(candidate['selected']['instance_token'])
                    or candidate['selected']['category'] != category): continue
            view = candidate['view']; review = candidate['review']
            if review['rgba_sha256'] == view['sha256'] and valid_segment(view):
                valid = candidate; break
        if valid:
            source = dict(scene=valid['selected']['scene'], instance_token=valid['selected']['instance_token'],
                          view=copy.deepcopy(valid['view']), source_review=next(iter(obj['source_reviews'].values())))
        view = copy.deepcopy(source['view']); token = source['instance_token']; scene = source['scene']
        view['source_sha256'] = sha(view['source'])
        subtype = obj['obstacle_subtypes'].get(token, {})
        if not subtype and valid and valid['selected'].get('obstacle_subtype'):
            subtype = dict(subtype=valid['selected']['obstacle_subtype'], evidence=valid['selected'].get('obstacle_subtype_review'))
        block = obstacle_source_block(token, category, subtype.get('subtype'), subtype.get('evidence'))
        state = ('held_current_category_policy' if block else 'held_known_source_mask_issue' if physical in prior_mask_holds
                 else 'ready_for_fresh_generation' if valid else 'needs_source_mask')
        row = dict(scene=scene, instance_token=token, physical_instance_token=physical, category=category,
                   review_id=scene+'_'+token, candidate_id=physical, selected_view=view, source_views=[view],
                   source_review_status='accepted_for_segmentation_pilot', asset_action='needs_generation', asset_matches=[],
                   source_review_note='Reuse explicit GT source admission; collect fresh asset inputs without legacy asset lookup.',
                   source_review_evidence=list(obj['source_reviews'].values()), native_actor_expected_from_current_parser=False,
                   native_actor_readiness='not_queried_for_source_collection', removal_status='separate_execution_check',
                   generation_ready=state=='ready_for_fresh_generation', insertion_ready=False,
                   obstacle_subtype=subtype.get('subtype'), obstacle_subtype_review=subtype.get('evidence'))
        entry = dict(physical_instance_token=physical, official_bindings=[dict(instance_token=t, scene=s) for t,s in sorted(obj['official_bindings'].items())],
                     category=category, source_view=view, source_review_evidence=list(obj['source_reviews'].values()),
                     admitted_source_views=[x for x in obj['views'].values()], captures=sorted(obj['captures']), state=state,
                     asset_action='generate_new_in_this_cohort', legacy_assets_consulted=False,
                     generation_cohort=cohort, native_removal_readiness='independent_pending_check', category_policy_block=block)
        if state == 'ready_for_fresh_generation':
            segment = copy.deepcopy(valid['segmented']); segment.update(review_id=row['review_id'], views=[view])
            review = copy.deepcopy(valid['review']); review.update(review_id=row['review_id'], instance_token=token, view_index=0,
                prior_mask_review=valid['review_evidence'], current_source_reviews=row['source_review_evidence'])
            review.setdefault('description', 'The exact rigid object from the reference; preserve actual body shape, proportions, color and visible structures.')
            selected_ready.append(row); segmented_ready.append(segment); reviews_ready.append(review)
            entry['approved_mask_input'] = dict(pool=valid['pool'], review=valid['review_evidence'], view=view)
        elif state == 'needs_source_mask': selected_pending.append(row)
        entries.append(entry)
    status = {r['physical_instance_token']: r['state'] for r in entries}
    dataset = Path('/mnt/ojc/workplace2/harm_data_v2/multiobject_rebuild_v1/current').resolve()
    published = {capture_identity(dict(scene=g['scene'], exposures=g['views'])): g['group_id']
                 for g in (json.loads(line) for line in (dataset/'metadata/groups.jsonl').read_text().splitlines() if line)}
    for row in captures.values():
        row['singleframe_source_count_sufficient'] = len(row['source_qualified_physical_instances']) >= 2
        row['object_input_states'] = {t:status[t] for t in row['source_qualified_physical_instances']}
        row['already_published_group'] = published.get(row['capture_id'])
        row['all_source_inputs_ready'] = all(s=='ready_for_fresh_generation' for s in row['object_input_states'].values())
        row['insertion_ready'] = False
    output.mkdir(parents=True)
    for name, selected, segmented, mask_reviews in [('ready_source_pool',selected_ready,segmented_ready,reviews_ready),
                                                  ('pending_mask_pool',selected_pending,[],[])]:
        pool = output/name
        write(pool/'selected.json',selected); write(pool/'segmented_assets.json',segmented)
        write(pool/'mask_visual_reviews.json',mask_reviews); (pool/'ownership').mkdir(exist_ok=True)
        for gpu in range(8): write(pool/f'gpu{gpu}/sources.json',selected[gpu::8] if name=='pending_mask_pool' else [])
    write(output/'objects.json',dict(generation_cohort=cohort,objects=entries))
    write(output/'captures.json',dict(captures=list(captures.values()),final_membership_frozen=False))
    summary = dict(created=time.time(),scope='Existing explicitly reviewed GT candidates only; remaining 10,708-capture pool is not yet quality approved.',
                   physical_objects=len(entries),gt_instance_tokens=sum(len(x['official_bindings']) for x in entries),
                   source_admitted_times=len(captures),singleframe_source_count_sufficient=sum(x['singleframe_source_count_sufficient'] for x in captures.values()),
                   already_published_times=sum(bool(x['already_published_group']) for x in captures.values()),
                   counts=dict(Counter(x['state'] for x in entries)),source_reviews=reviewed,mask_hint_packages=mask_hint_sources,
                   mask_inputs_consulted=loaded_pools,legacy_asset_library_queried=False,legacy_3d_payloads_read=False,
                   generation_started=False,insertion_ready_times=0,minimum_free_gib=5,
                   objects=evidence(output/'objects.json'),captures=evidence(output/'captures.json'),generation_cohort=cohort)
    write(output/'summary.json',summary)
    return {k:summary[k] for k in ['physical_objects','gt_instance_tokens','source_admitted_times','singleframe_source_count_sufficient','already_published_times','counts']}


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviewed-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--cohort',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(build(args.reviewed_root,args.output,args.cohort),ensure_ascii=False))
