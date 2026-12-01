"""Append a completed rigid window using existing production components.

Reuses prior reports and images, audits only the newly rendered files once,
and saves the result without another per-window visual-review gate.
"""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from tools.source_screening_state import read,write,sha,commit_clips,reserve,capture_identity
from tools.capture_execution_membership import validate_contract_membership,validate_current_asset_holds


def link(path):
    return dict(path=str(path),sha256=sha(path))


def latest_production(dataset, fallback):
    dataset=Path(dataset);fallback=Path(fallback)
    current=dataset/'current'
    if not current.is_symlink():
        raise ValueError('Expected an existing published dataset baseline')
    version=current.resolve()
    snapshot=read(version/'metadata/evidence/snapshot.json')
    candidate=Path(snapshot.get('root',str(fallback)))
    receipt=candidate/'publication.json'
    if not receipt.is_file():
        candidate=fallback;receipt=candidate/'publication.json'
    if Path(read(receipt)['dataset_version']).resolve()!=version:
        raise ValueError('Publication baseline is stale; current dataset would be overwritten')
    return candidate.resolve()


def verify_render_membership(contract, paths):
    expected={capture_identity(f):f for f in contract['captures']};seen=set()
    signature=lambda rows:sorted((r['camera'],r['sample_data_token'],r['timestamp_us']) for r in rows)
    for path in paths:
        audit=read(path);key=capture_identity(dict(scene=audit['scene'],exposures=audit['views']))
        if key not in expected or key in seen:
            raise ValueError('Unexpected or duplicate completed capture')
        frame=expected[key]
        if (set(audit['instance_tokens'])!=set(frame['members']) or
                signature(audit['views'])!=signature(frame['exposures'])):
            raise ValueError('Rendered members/exposures differ from frozen window; hold the complete capture without automatic retry')
        seen.add(key)
    if seen!=set(expected):raise ValueError('Completed window is missing capture outputs')


def save(folder, previous, production, dataset, latest_previous=False):
    dataset=Path(dataset).resolve();dataset.mkdir(parents=True,exist_ok=True)
    # Serialize baseline selection, merge, ledger commit and publication together.
    with (dataset/'.append.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        if not (Path(production)/'publication.json').exists():
            latest=latest_production(dataset,previous)
            if not latest_previous and latest!=Path(previous).resolve():
                raise ValueError('Publication baseline is stale; use latest_previous for queued append')
            previous=latest
        return _save(folder,previous,production,dataset)


def completed_render(folder):
    """Bind one completed output to its unchanged source and capture contract."""
    folder=Path(folder).resolve()
    manifest=read(folder/'manifest.json');spec=read(manifest['asset_input_spec']['path'])
    validate_current_asset_holds(spec)
    if sha(manifest['asset_input_spec']['path'])!=manifest['asset_input_spec']['sha256']:
        raise ValueError('Rendered input spec changed')
    contract=spec['temporal_contract']
    if contract['temporal_contract_version']!=2 or contract['source_track']!='rigid':
        raise ValueError('Only reviewed rigid v2 windows use this saving path')
    source_link=manifest['source_review']
    if sha(source_link['path'])!=source_link['sha256']:
        raise ValueError('Reviewed source membership changed')
    source=read(source_link['path'])
    if not source['source_membership_review_complete']:
        raise ValueError('Source membership is incomplete')
    validate_contract_membership(source,contract)
    status=read(folder/'pilot/status.json');receipt=read(folder/'pilot_receipt.json')
    if status['state']!='finished_candidates' or receipt['returncode']!=0 or status['counters']['failed']:
        raise ValueError('Render has not completed successfully')
    paths=sorted((folder/'pilot/groups').glob('*/audit.json'))
    verify_render_membership(contract,paths)
    return dict(folder=folder,manifest=manifest,spec=spec,contract=contract,paths=paths)


def _save(folder, previous, production, dataset):
    folder,previous,production,dataset=map(lambda p:Path(p).resolve(),(folder,previous,production,dataset))
    reserve(dataset)
    if (production/'publication.json').exists():
        receipt=read(production/'publication.json')
        if sha(receipt['publication']['path'])!=receipt['publication']['sha256']:
            raise ValueError('Saved publication receipt changed')
        return receipt
    completed=completed_render(folder)
    manifest,spec,contract,paths=(completed[k] for k in ['manifest','spec','contract','paths'])
    # Once per newly completed render; old source and output reviews are reused.
    from tools.audit_subset_locality import audit
    integrity=folder/'save_evidence/integrity.json'
    binding=folder/'save_evidence/input_binding.json'
    expected=dict(manifest=link(folder/'manifest.json'),audits=[link(p) for p in paths])
    if integrity.exists():
        if read(binding)!=expected:raise ValueError('Completed output evidence changed')
        new_report=read(integrity)
    else:
        write(binding,expected)
        new_report=audit(folder/'manifest.json',paths,ROOT/'experiments/full_frame_20261124/source',integrity,final_input_only=True)
    if any(r['status']!='final_input_evidence_pass_pending_visual_review' for r in new_report['results']):
        raise ValueError('New output integrity check failed; preserve files for a scoped disposition')
    retained=dict(contract,render_completion=link(folder/'pilot_receipt.json'),
        output_integrity=link(integrity),status='completed_output_saved_without_new_visual_review')
    if (folder/'retained_clip.json').exists():
        if read(folder/'retained_clip.json')!=retained:raise ValueError('Retained window changed')
    else:write(folder/'retained_clip.json',retained)
    ledger=commit_clips(spec['retained_times_ledger'],[retained])
    return publish_validated(folder,previous,production,dataset,manifest,new_report,paths,integrity,ledger,
                             [folder/'retained_clip.json'])


def publish_validated(folder,previous,production,dataset,manifest,new_report,paths,integrity,ledger,clip_paths):
    """Append prechecked groups in one publication; caller owns the append lock."""
    old_snapshot=read(previous/'audit/snapshot.json');old_status=read(previous/'audit/status.json')
    tasks={t['scene']:copy.deepcopy(t) for t in old_snapshot['tasks']}
    reports={r['scene']:copy.deepcopy(r) for r in old_status['results']}
    scene=manifest['scene'];combined=copy.deepcopy(manifest);combined['publication_only']=True
    combined_report=copy.deepcopy(new_report)
    if scene in tasks:
        prior=reports[scene]
        if sha(prior['output'])!=prior['output_sha256']:raise ValueError('Previous report changed')
        previous_report=read(prior['output'])
        for field in ('checkpoint_sha256','config_sha256'):
            if previous_report[field]!=new_report[field]:raise ValueError('Different scene reconstruction versions')
        old_manifest=read(tasks[scene]['manifest'])
        if sha(tasks[scene]['manifest'])!=previous_report['manifest_sha256']:
            raise ValueError('Previous publication manifest changed')
        combined['bundles']=old_manifest['bundles']+manifest['bundles']
        combined_report['results']=previous_report['results']+new_report['results']
        audits=tasks[scene]['audits']+[[str(p),sha(p)] for p in paths]
    else:audits=[[str(p),sha(p)] for p in paths]
    combined_path=production/'scenes'/scene/'manifest.json';write(combined_path,combined)
    combined_report.update(manifest=str(combined_path),manifest_sha256=sha(combined_path),
        audit_mode='reuse_prior_integrity_and_append_new_completed_outputs',new_integrity=link(integrity))
    report_path=production/'audit/scenes'/f'{scene}.json';write(report_path,combined_report)
    tasks[scene]=dict(scene=scene,manifest=str(combined_path),audits=audits)
    reports[scene]=dict(scene=scene,state='checked',output=str(report_path),output_sha256=sha(report_path))
    write(production/'audit/snapshot.json',dict(root=str(production),created=time.time(),tasks=list(tasks.values()),
        excluded=old_snapshot.get('excluded',[]),incomplete=[],completed_groups=sum(len(t['audits']) for t in tasks.values())))
    write(production/'audit/status.json',dict(state='completed',results=list(reports.values()),reused_previous_reports=True))
    write(production/'control/retained_times_ledger.json',ledger)
    config=read(previous/'control/config.json');config.update(completed_output_mode='save_without_per_clip_visual_review',
        retained_times_ledger=link(production/'control/retained_times_ledger.json'),scope='Fixed-first50 incremental completed rigid windows; full-scene screening still in progress')
    write(production/'control/config.json',config)
    policy=read(previous/'control/final_input_quality_policy.json');policy.update(visual_review_required=False,
        repeated_visual_review_required=False,version='user_authorized_completed_output_save_v1',
        visual_sampling='Periodic random output sampling; no additional per-window visual gate')
    policy_path=production/'control/final_input_quality_policy.json';write(policy_path,policy)
    selection=read(previous/'review/selection.json');selection['rows']=[r for r in selection['rows'] if r['scene']!=scene]
    selection['method']='Reuse prior samples for unchanged scenes; new completed window saved under explicit user policy'
    write(production/'review/selection.json',selection)
    review=read(previous/'review/decisions.json');rows=[]
    for r in review['scenes']:
        if r['scene']==scene:continue
        if r.get('sheet'):
            dest=production/'review'/r['sheet'];dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(previous/'review'/r['sheet'],dest)
        rows.append(r)
    rows.append(dict(scene=scene,decision='save_completed_without_new_visual_review',
        note='User requested saving generated data directly without repeated per-insertion inspection; source review and complete output integrity remain recorded.',
        previous_review=link(previous/'review/decisions.json'),new_completed_output=link(folder/'pilot_receipt.json')))
    review.update(updated=time.time(),scenes=rows,policy_sha256=sha(policy_path),snapshot_sha256=sha(production/'audit/snapshot.json'),
        selection_sha256=sha(production/'review/selection.json'),retained_times_ledger=config['retained_times_ledger'],
        review_scope='Reused historical checks plus explicit completed-output saving',new_clip_review=None)
    write(production/'review/decisions.json',review)
    from tools.publish_production_dataset import publish
    from nuscenes.utils.splits import create_splits_scenes
    with (dataset/'.publish.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX)
        result=publish(production,production/'audit',production/'review/decisions.json',dataset,create_splits_scenes())
    version=dataset/'versions'/result['version']
    published=[json.loads(line) for line in (version/'metadata/groups.jsonl').read_text().splitlines()]
    receipt=dict(updated=time.time(),publication=link(version/'metadata/publication.json'),dataset_version=str(version),
        published_audit_sha256s=[g['audit_sha256'] for g in published],published_group_ids=[g['group_id'] for g in published],
        groups=result['groups'],unique_exposure_pairs=result['unique_exposure_pairs'],
        verified_primary_image_files=4*result['unique_exposure_pairs'],new_assets_generated=0,
        all_six_camera_views_900x1600=True,gt_exact_original_pixels=True,physical_instance_counts=ledger['counts'],
        full_50_scene_screening_complete=False,clip_refs=[link(p) for p in clip_paths],
        automatic_completed_output_save=True,new_groups=len(paths),new_visual_review_performed=False)
    write(production/'publication.json',receipt)
    write(folder/'save_receipt.json',dict(state='saved',publication=link(production/'publication.json'),new_groups=len(paths)))
    return receipt


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','previous','production','dataset'):parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--wait-for-render',action='store_true')
    parser.add_argument('--latest-previous',action='store_true',help='Resolve the latest publication while holding the append lock')
    args=parser.parse_args()
    if args.wait_for_render:
        pid=read(args.folder/'launch_receipt.json')['pid']
        while not (args.folder/'pilot_receipt.json').exists():
            try:os.kill(pid,0)
            except ProcessLookupError:raise RuntimeError('Recorded renderer worker exited without completion receipt')
            write(args.folder/'save_status.json',dict(state='waiting_for_live_render',worker_pid=pid,pid=os.getpid(),updated=time.time()))
            time.sleep(5)
    write(args.folder/'save_status.json',dict(state='saving_completed_output',pid=os.getpid(),updated=time.time()))
    result=save(args.folder,args.previous,args.production,args.dataset,args.latest_previous)
    write(args.folder/'save_status.json',dict(state='saved',pid=os.getpid(),updated=time.time(),dataset_version=result['dataset_version']))
    print(json.dumps({k:result[k] for k in ('groups','unique_exposure_pairs','dataset_version','new_groups')}),flush=True)
