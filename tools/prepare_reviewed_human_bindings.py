"""Restore original-action bindings only for directly reviewed human inputs.

The existing baked-human adapter verifies exact compaction and action clocks.
This prepares diagnostic reuse, not new generation or dataset publication.
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.source_screening_state import read, write, sha, reserve
from tools.baked_human_runtime import build_binding


def ev(path):
    return dict(path=str(Path(path).resolve()), sha256=sha(path))


def prepare(human_root):
    human_root=Path(human_root).resolve();output=human_root/'bindings01'
    reserve(output);output.mkdir(parents=True,exist_ok=True)
    review_path=human_root/'reuse_review01/reviews.json';review=read(review_path)
    index_path=human_root/'reuse_review01/index.json';assert sha(index_path)==review['index']['sha256']
    index={r['history_id']:r for r in read(index_path)['objects'] if r.get('history_id')}
    accepted=[r for r in review['decisions'] if r['source_input_pose_review_passed']]
    identities={r['history_id']:r['instance_token'] for r in accepted}
    maintenance=Path('/mnt/ojc/workplace1/asset_library/maintenance/human_batch_minimal_20261105/inplace')
    journal_path=maintenance/'journal.json';journal=read(journal_path)
    journal_subset=[r for r in journal['records'] if r['id'] in {'nuscenes_grid4d_'+i for i in identities}]
    assert len(journal_subset)==len(identities)
    subset_path=output/'history_journal_subset.json'
    write(subset_path,dict(records=journal_subset,original=ev(journal_path)))
    prior=Path('/mnt/ojc/workplace2/human_pair/dataset_sixcam/versions/57273d43c64b0d3e/metadata/records.jsonl')
    prior_subset=output/'historical_primary_records.jsonl';primary={r['manifest']['obj_id']:r['manifest']['provenance']['selection']['camera'] for r in journal_subset}
    count=0
    with prior.open() as source,prior_subset.open('w') as dest:
        for line in source:
            row=json.loads(line);identity=row.get('asset_id')
            if (identity in identities and row.get('instance_token')==identities[identity]
                    and row.get('camera')==primary[identity]):
                dest.write(line);count+=1
    write(output/'historical_subset_evidence.json',dict(original_prior=ev(prior),filtered_prior=ev(prior_subset),
        original_journal=ev(journal_path),filtered_journal=ev(subset_path),records=count,
        filtering='Exact accepted asset ID, official instance token and original primary camera; all matching original records kept.'))
    cohort_path=human_root.parent/'cohort01/source_cohort.json';cohort=read(cohort_path)
    native_by_scene={r['scene']:r for r in cohort if r.get('native_ownership_evidence')}
    for path in sorted((output/'ownership').glob('*/native.json')):
        native=read(path)
        native_by_scene[native['scene']]=dict(checkpoint=native['checkpoint'],native_ownership_evidence=ev(path))
    results=[]
    for decision in accepted:
        reserve(output)
        identity=decision['history_id'];source=index[identity];token=decision['instance_token']
        row=dict(scene=decision['scene'],instance_token=token,asset_id=identity,input_review=decision,
            status='binding_preparation_pending',geometry_approved=False,insertion_approved=False,
            retained_times_assigned=False,generation_required=False)
        dest=output/identity
        try:
            package=Path(next(a['asset_path'] for a in source['asset_matches'] if a['asset_id']==identity)).parent
            receipt=maintenance/'committed'/('nuscenes_grid4d_'+identity+'.json')
            binding=build_binding(package,subset_path,receipt,prior_subset,dest/'baked_binding.json')
            assert binding['instance_token']==token and binding['scene']==row['scene']
            row['binding']=ev(dest/'baked_binding.json')
            row['original_alignment_support_us']=[binding['alignment'][0]['timestamp_us'],binding['alignment'][-1]['timestamp_us']]
            native_source=native_by_scene.get(row['scene'])
            if not native_source:
                row['status']='binding_ready_native_ownership_lookup_pending'
                results.append(row);continue
            native_ev=native_source['native_ownership_evidence'];assert sha(native_ev['path'])==native_ev['sha256']
            native=read(native_ev['path']);assert native['checkpoint']==native_source['checkpoint']
            assert native['actor_position_max_error_m']<1e-5 and native['actor_rotation_max_error']<1e-5
            actor=next((a for a in native['actors'] if a['instance_token']==token and a['gaussians']>0),None)
            row['native_ownership']=native_ev;row['checkpoint']=native['checkpoint']
            if not actor:
                row['status']='binding_ready_native_actor_not_found_pending_existing_registration_route'
                results.append(row);continue
            capture_cache=Path(native_ev['path']).with_suffix('.captures.pt')
            if not capture_cache.is_file():
                reused=Path(native_ev['path']).with_name('reuse_evidence.json')
                if reused.is_file():
                    receipt=read(reused)
                    assert sha(receipt['source'])==receipt['sha256'], 'Changed referenced native metadata'
                    assert read(receipt['source'])==native, 'Referenced native metadata does not match copied evidence'
                    capture_cache=Path(receipt['source']).with_suffix('.captures.pt')
                    row['capture_cache_reuse_evidence']=ev(reused)
            if not capture_cache.is_file():
                row['status']='binding_ready_capture_metadata_preparation_pending'
                results.append(row);continue
            row.update(native_actor_id=actor['actor_id'],native_gaussians=actor['gaussians'],capture_cache=ev(capture_cache),
                status='original_action_binding_and_native_actor_ready_for_diagnostic')
            capture_path=human_root.parent/'cohort01/scenes'/row['scene']/'captures.json.gz'
            capture_data=json.loads(gzip.decompress(capture_path.read_bytes()))
            captures=capture_data['captures'] if isinstance(capture_data,dict) else capture_data
            lower,upper=row['original_alignment_support_us'];source_low,source_high=source['legacy_source_window_us']
            lower=max(lower,source_low);upper=min(upper,source_high)
            supported=[]
            for c in captures:
                times=[e['timestamp_us'] for e in c['exposures']]
                if lower<=min(times) and max(times)<=upper:
                    supported.append(dict(capture_group_key=c['capture_group_key'],anchor_timestamp_us=c['anchor_timestamp_us'],
                        exposures=c['exposures'],nonhuman_source_admitted_members=[m['instance_token'] for m in c['members']]))
            row['supported_real_six_camera_candidates']=supported
            row['supported_real_six_camera_count']=len(supported)
            if not supported:row['status']='no_complete_six_camera_capture_in_original_action_support'
            write(dest/'reuse_package.json',row)
        except (ValueError,KeyError,AssertionError,OSError,StopIteration) as error:
            row['status']='individual_binding_issue_defer_without_repair';row['error']=type(error).__name__+': '+str(error)
        results.append(row);print(identity,row['status'],row.get('supported_real_six_camera_count'),flush=True)
    summary=dict(objects=len(results),states=dict(Counter(r['status'] for r in results)),
        source_input_review=ev(review_path),historical_subset_evidence=ev(output/'historical_subset_evidence.json'),
        original_action_only=True,looping=False,extrapolation=False,retained_times_assigned=False,
        generation_started=False,insertion_approved=0)
    write(output/'index.json',dict(summary=summary,objects=results));return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--human-root',type=Path,required=True)
    print(prepare(p.parse_args().human_root))
