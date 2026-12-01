"""Freeze explicitly reviewed source masks; defer native proof to the ready queue."""
import argparse,hashlib,json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.vehicle_source_scale_policy import vehicle_scale_block
from tools.source_obstacle_policy import obstacle_source_block
from tools.generation_cohort import load_cohort, library_index_for_cohort, registry_for_cohort, partition_routes


def generation_prompts(category, description):
    """Keep rigid non-vehicles on the real pipeline without vehicle hallucinations."""
    cat=category.lower()
    if 'human' in cat or 'pedestrian' in cat or cat in {'person','human'}:
        raise ValueError('Humans require the specialized human intake and motion pipeline')
    vehicle=cat in {'vehicle','car','van','suv','sedan','truck','bus','trailer','pickup'} or cat.startswith('vehicle.')
    noun='vehicle' if vehicle else 'object'
    details=('body proportions, wheel count, colors and window layout. Do not invent a front grille or headlights on the rear'
             if vehicle else 'overall silhouette, proportions, material, colors, markings and real base openings. Do not invent parts absent from the observed reference')
    return [f'Create a {angle} image of the exact {noun} in the reference on a plain white background, showing the entire {noun}. Preserve {details}: {description}. No other objects or ground.'
            for angle in ['front three-quarter view','side view']],vehicle


def generation_category(category):
    if category.startswith('vehicle.'):
        return category.split('.')[1]
    return {'movable_object.barrier':'barrier','movable_object.trafficcone':'cone'}.get(category,category)


def batch_deferrals(pool):
    """Honor scoped user deferrals without excluding instances in other work."""
    pool=Path(pool).resolve()
    for parent in (pool,*pool.parents):
        policy_path=parent/'individual_issue_policy.json'
        if not policy_path.exists():continue
        policy=json.loads(policy_path.read_text())
        if Path(policy['scope_root']).resolve()!=parent:
            raise ValueError('Individual issue policy scope mismatch')
        if policy['additional_individual_repair_attempts']!=0:
            raise ValueError('Unsupported individual retry policy')
        ledger=json.loads(Path(policy['deferred_objects']).read_text())
        if ledger['policy_sha256']!=hashlib.sha256(policy_path.read_bytes()).hexdigest():
            raise ValueError('Deferral ledger policy changed')
        return {r['instance_token']:r for r in ledger['objects']}
    return {}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--pool',type=Path,required=True);ap.add_argument('--reviews',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--gt-source-only',action='store_true',help='Record GT identity without requiring SplatAD actor proof for asset generation')
    ap.add_argument('--fresh-cohort',type=Path,help='Frozen cohort policy: generate new assets without consulting the legacy library or generation registry')
    a=ap.parse_args()
    cohort=load_cohort(a.fresh_cohort)
    read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
    rows={r['review_id']:r for r in read(a.pool/'segmented_assets.json')};selected={r['review_id']:r for r in read(a.pool/'selected.json')}
    deferrals=batch_deferrals(a.pool);deferred=[]
    scale_blocked=[];obstacle_blocked=[]
    out=a.output.resolve()
    if out.exists():raise FileExistsError(out)
    out.mkdir(parents=True);handoff=[];routes=[];chosen=[];segmented=[];maskreviews=[]
    live_index,live_evidence=library_index_for_cohort(cohort);reuse=[]
    from asset_version_exclusions import excluded_version
    rules=read(Path(__file__).resolve().parents[1]/'policies/asset_version_exclusions.json')['asset_exclusions']
    for review in read(a.reviews):
        if review['decision']!='accept_for_generation':continue
        row=rows[review['review_id']];v=row['views'][review['view_index']]
        selected_row=selected[row['review_id']]
        obstacle_block=obstacle_source_block(row['instance_token'],selected_row['category'],selected_row.get('obstacle_subtype'),selected_row.get('obstacle_subtype_review'))
        if obstacle_block:
            obstacle_blocked.append(obstacle_block)
            continue
        source_view=selected_row.get('selected_view') or (selected_row.get('source_views') or [{}])[0]
        scale_block=vehicle_scale_block(a.pool,row['instance_token'],selected_row['category'],source_view.get('size_wlh_m'))
        if scale_block:
            scale_blocked.append(scale_block)
            continue
        if row['instance_token'] in deferrals:
            deferred.append(deferrals[row['instance_token']])
            continue
        # Source-screening batches also consult bounded historical bindings.
        # Do not discard that evidence merely because the live manifest lacks it.
        if cohort is None and selected_row.get('asset_action') and selected_row['asset_action']!='needs_generation':
            reuse.append(dict(instance_token=row['instance_token'],review_id=row['review_id'],
                action=selected_row['asset_action'],matches=selected_row.get('asset_matches',[])))
            continue
        matches=[m for m in live_index.get(row['instance_token'],[]) if not (m['payload_present'] and
            excluded_version(row['scene'],m['asset_id'],row['instance_token'],m['path'],rules))]
        if matches:
            reuse.append(dict(instance_token=row['instance_token'],review_id=row['review_id'],matches=matches))
            continue
        if sha(v['rgba_path'])!=review['rgba_sha256'] or sha(v['source'])!=v['source_sha256']:raise ValueError('Reviewed source changed')
        if cohort is not None or selected_row.get('asset_action'):
            # New source-first batches require the full native mask mapping,
            # rather than trusting a visually reviewed cropped PNG alone.
            import sys
            sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
            from tools.source_screening_state import valid_segment
            if not valid_segment(v):raise ValueError('Missing or inconsistent native source mask')
        oid=row['scene']+'_'+row['instance_token'];cat=generation_category(review['generation_category']);desc=review['description']
        if cohort is not None:oid+='__'+cohort['cohort_id']
        prompts,is_vehicle=generation_prompts(cat,desc)
        timestamp=int(Path(v['source']).stem.split('__')[-1])
        source=dict(scene_id=row['scene'],candidate_id=oid,instance_token=row['instance_token'],camera_name=v['camera'][4:].lower(),
            source_image=v['source'],source_sha256=v['source_sha256'],sample_data_token=v['sample_data_token'],annotation_token=v['annotation_token'],
            sample_token=v['sample_token'],timestamp_us=timestamp,bbox_xyxy=v['bbox_xyxy'],production_identity=dict(status='matched',
            native_id='nuscenes:'+row['scene']+':'+row['instance_token'],protocol=(
                'Official raw GT identity; asset generation independent of SplatAD actor availability or render quality' if a.gt_source_only else
                'Official source identity; generation additionally requires final checkpoint ownership proof')))
        real=dict(rgba_path=v['rgba_path'],sha256=v['sha256'],source_image=v['source'],source_sha256=v['source_sha256'],sample_data_token=v['sample_data_token'],
            timestamp_us=timestamp,camera_name=v['camera'][4:].lower(),bbox_xyxy=v['bbox_xyxy'],crop_box=v['crop_box'],real_view_eligible=True,
            quality_review=dict(accepted=True,review=dict(target_is_vehicle=is_vehicle,occlusion=review.get('occlusion','none'),visible_structure=review.get('visible_structure','complete'),
                detail='usable',mask_alignment='good',reason=review['note'])))
        handoff.append(dict(scene_id=row['scene'],obj_id=oid,category=cat,image_path=v['anchor'],prompts=prompts))
        # The existing producer supports real-image route H only for vehicles.
        # Its existing B0 route reconstructs non-vehicles from generated views;
        # retain the reviewed real mask separately for later correspondence QA.
        routes.append(dict(obj_id=oid,scene_id=row['scene'],category=cat,route='H' if is_vehicle else 'B0',
            real_images=[real] if is_vehicle else [],source_mask_reference=real,
            real_view_selection=dict(policy='reviewed_same_official_instance' if is_vehicle else 'B0_generated_views_with_reviewed_source_anchor',
                                     accepted=1 if is_vehicle else 0),source=source))
        chosen.append(selected[row['review_id']]);segmented.append(row);maskreviews.append(review)
    # A completed or running generation is already work for this true instance,
    # even before library publication. Preserve that handoff instead of adding
    # it to another input batch. The producer rechecks under its shared lock.
    registry=registry_for_cohort(Path(__file__).resolve().parents[1]/'experiments/full_frame_20261124',cohort)
    routes,pending=partition_routes(routes,registry,out,cohort)
    reuse.extend(pending)
    ids={r['obj_id'] for r in routes};tokens={r['source']['instance_token'] for r in routes}
    handoff=[r for r in handoff if r['obj_id'] in ids]
    chosen=[r for r in chosen if r['instance_token'] in tokens]
    segmented=[r for r in segmented if r['instance_token'] in tokens]
    maskreviews=[r for r in maskreviews if r['instance_token'] in tokens]
    def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
    write(out/'selected.json',chosen);write(out/'segmented_assets.json',segmented);write(out/'mask_visual_reviews.json',maskreviews)
    write(out/'existing_asset_reuse.json',dict(library=live_evidence,skipped_generation=reuse))
    write(out/'deferred_objects.json',deferred)
    write(out/'large_vehicle_exclusions.json',scale_blocked)
    write(out/'obstacle_source_exclusions.json',obstacle_blocked)
    write(out/'flux_input.json',handoff)
    manifest=dict(schema_version=2,flux_input=str(out/'flux_input.json'),flux_input_sha256=sha(out/'flux_input.json'),assets=routes)
    if cohort is not None:manifest['generation_cohort']=cohort
    write(out/'asset_routes.json',manifest)
    (out/'ownership').symlink_to((a.pool/'ownership').resolve(),target_is_directory=True)
    print(json.dumps(dict(candidates=len(routes),scenes=len({r['scene_id'] for r in routes}),output=str(out))))

if __name__=='__main__':main()
