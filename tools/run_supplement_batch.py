"""Wait for verified native ownership, then run reviewed jobs on eight GPUs."""
import argparse,fcntl,hashlib,json,os,subprocess,time,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.source_screening_state import write as atomic_write, partition_generation_registry
from tools.vehicle_source_scale_policy import vehicle_scale_block
from tools.source_obstacle_policy import obstacle_source_block
from tools.real_instance_identity import canonical_instance
from tools.generation_cohort import load_cohort, library_index_for_cohort, registry_for_cohort, partition_routes
from tools.fresh_generation_results import terminal_results,PARTIAL_READY

def verify_source_exposure(source, sd, anns, samples):
    """A sweep may cite either adjacent annotation of the same real track."""
    ann=anns[source['annotation_token']];view=sd[source['sample_data_token']]
    token=source['instance_token'];stamp=source['timestamp_us']
    if ann['instance_token']!=token or view['timestamp']!=stamp or source['sample_token']!=ann['sample_token']:
        raise ValueError('Source instance/exposure mismatch')
    if samples[ann['sample_token']]['scene_token']!=samples[view['sample_token']]['scene_token']:
        raise ValueError('Source annotation and exposure belong to different scenes')
    proof=dict(annotation_token=ann['token'],sample_data_token=view['token'],timestamp_us=stamp,
               annotation_sample_token=ann['sample_token'],exposure_sample_token=view['sample_token'])
    if ann['sample_token']==view['sample_token']:
        return dict(proof,basis='same_official_sample')
    if view['is_key_frame']:
        raise ValueError('Keyframe annotation/sample mismatch')
    if samples[ann['sample_token']]['timestamp']<=stamp:
        left,right=ann,anns.get(ann.get('next',''))
    else:
        left,right=anns.get(ann.get('prev','')),ann
    if not left or not right or left['instance_token']!=token or right['instance_token']!=token:
        raise ValueError('Sweep has no same-instance annotation bracket')
    if left.get('next')!=right['token'] or right.get('prev')!=left['token']:
        raise ValueError('Sweep annotation bracket is not linked')
    lo,hi=samples[left['sample_token']],samples[right['sample_token']]
    if not (lo['scene_token']==hi['scene_token']==samples[view['sample_token']]['scene_token'] and
            lo['timestamp']<=stamp<=hi['timestamp'] and lo['timestamp']<hi['timestamp'] and
            right['sample_token']==view['sample_token']):
        raise ValueError('Sweep lies outside its adjacent real annotation support')
    return dict(proof,basis='adjacent_same_instance_annotations_at_real_sweep_exposure',
                bracket_annotation_tokens=[left['token'],right['token']],
                bracket_timestamp_us=[lo['timestamp'],hi['timestamp']])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path,required=True)
    p.add_argument('--gpus',type=int,nargs='+',default=list(range(8)))
    p.add_argument('--gt-source-only',action='store_true',
        help='Generate reviewed GT inputs independently of SplatAD actor availability or quality')
    p.add_argument('--fresh-cohort',type=Path,help='Explicit fresh cohort policy; must match the frozen batch')
    a=p.parse_args()
    if not a.gpus or len(set(a.gpus))!=len(a.gpus) or any(g<0 or g>7 for g in a.gpus):
        p.error('Provide distinct physical GPU indices from 0 through 7')
    batch=a.batch.resolve();root=Path(__file__).resolve().parents[1];run=root/'experiments/full_frame_20261124'
    lock=(batch/'.generation.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    read=lambda f:json.loads(Path(f).read_text())
    routes=read(batch/'asset_routes.json');selected={r['instance_token']:r for r in read(batch/'selected.json')}
    cohort=load_cohort(a.fresh_cohort,routes.get('generation_cohort'))
    if cohort is not None and not routes.get('generation_cohort'):
        raise ValueError('Fresh mode requires a batch frozen with the same cohort policy')
    def check_current_vehicle_policy():
        blocked=[];obstacle_blocked=[]
        for route in routes['assets']:
            token=route['source']['instance_token'];row=selected[token]
            obstacle_block=obstacle_source_block(token,row['category'],row.get('obstacle_subtype'),row.get('obstacle_subtype_review'))
            if obstacle_block:obstacle_blocked.append(obstacle_block)
            view=row.get('selected_view') or (row.get('source_views') or [{}])[0]
            block=vehicle_scale_block(batch,token,row['category'],view.get('size_wlh_m'))
            if block:blocked.append(block)
        if blocked:
            atomic_write(batch/'large_vehicle_admission_blocks.json',blocked)
            raise ValueError('Frozen batch contains vehicles excluded or pending scale review; freeze an eligible subset before generation')
        if obstacle_blocked:
            atomic_write(batch/'obstacle_source_admission_blocks.json',obstacle_blocked)
            raise ValueError('Frozen batch contains new excluded or unclassified barriers; preserve existing selected instances and review new source subtypes')
    check_current_vehicle_policy()
    if (batch/'rejected_assets.json').exists():
        raise ValueError('This batch contains deleted rejected assets; create a new explicitly reviewed subset instead of regenerating it')
    status=batch/'batch_status.json';started=time.time()
    def update(stage,**extra):status.write_text(json.dumps(dict(stage=stage,updated=time.time(),gpus=a.gpus,**extra),indent=2)+'\n')
    update('validating_gt_source' if a.gt_source_only else 'waiting_checkpoint_identity',queries=len(routes['assets']))
    while not a.gt_source_only and not all((batch/'ownership'/r['scene_id']/'native.json').exists() for r in routes['assets']):
        failed=[r['scene_id'] for r in routes['assets'] if (batch/'ownership'/r['scene_id']/'exit.json').exists() and read(batch/'ownership'/r['scene_id']/'exit.json')['returncode']!=0]
        if failed or time.time()-started>3600:
            update('ownership_preparation_failed',scenes=failed);return
        time.sleep(5)
    verified=[]
    for r in routes['assets']:
        source=r['source'];token=source['instance_token'];ownership={}
        if not a.gt_source_only:
            native_path=batch/'ownership'/r['scene_id']/'native.json';native=read(native_path)
            actor=next((actor for actor in native['actors'] if actor['instance_token']==token),None)
            if not actor or actor['gaussians']<=0 or native['actor_position_max_error_m']>=1e-5 or native['actor_rotation_max_error']>=1e-5:
                raise ValueError('Unverified or empty native actor: '+token)
            if not Path(native['checkpoint']).exists():raise ValueError('Missing checkpoint')
            if selected[token].get('checkpoint') and native['checkpoint']!=selected[token]['checkpoint']:
                raise ValueError('Native evidence belongs to a different checkpoint')
            if Path(native['checkpoint']).stat().st_mtime_ns>native_path.stat().st_mtime_ns:
                raise ValueError('Checkpoint changed after native ownership probe')
            ownership=dict(actor_id=actor['actor_id'],gaussians=actor['gaussians'],native_evidence=str(native_path),
                native_sha256=hashlib.sha256(native_path.read_bytes()).hexdigest(),checkpoint=native['checkpoint'])
        prepared=Path(selected[token].get('prepared',run/'scenes'/r['scene_id']/'prepared.json'))
        if not prepared.is_file():prepared=run/'extensions/complex_environment30_20261125/scenes'/r['scene_id']/'prepared.json'
        data=Path(read(prepared)['data'])/'v1.0-trainval'
        sd={x['token']:x for x in read(data/'sample_data.json')};anns={x['token']:x for x in read(data/'sample_annotation.json')}
        samples={x['token']:x for x in read(data/'sample.json')}
        proof=verify_source_exposure(source,sd,anns,samples)
        if hashlib.sha256(Path(source['source_image']).read_bytes()).hexdigest()!=source['source_sha256']:
            raise ValueError('Source GT image changed')
        if Path(sd[source['sample_data_token']]['filename']).name!=Path(source['source_image']).name:
            raise ValueError('Source GT filename/token mismatch')
        for image in r['real_images']:
            exp=sd[image['sample_data_token']]
            if exp['timestamp']!=image['timestamp_us'] or Path(exp['filename']).name!=Path(image['source_image']).name:
                raise ValueError('Reference exposure mismatch')
        verified.append(dict(scene=r['scene_id'],instance_token=token,source_exposure=proof,**ownership))
    evidence_name='verified_gt_sources.json' if a.gt_source_only else 'verified_ownership.json'
    atomic_write(batch/evidence_name,verified)
    if __import__('shutil').disk_usage(batch).free<5*1024**3:raise RuntimeError('5 GiB disk reserve reached')
    # The fresh cohort has an independent identity registry. Its short lock
    # protects reservation only; it must not serialize model work on other GPUs.
    registry=registry_for_cohort(run,cohort);registry.mkdir(parents=True,exist_ok=True)
    slot_path=(registry/'.reservation.lock') if cohort is not None else (run/'asset_supplement/.eight_gpu_generation.lock')
    generation_slot=slot_path.open('a')
    update('waiting_generation_slot',queries=len(verified))
    fcntl.flock(generation_slot,fcntl.LOCK_EX)
    check_current_vehicle_policy()
    if __import__('shutil').disk_usage(batch).free<5*1024**3:raise RuntimeError('5 GiB disk reserve reached')
    # Refresh after waiting for the shared slot: another producer may have
    # published an asset since the candidate list was frozen.
    from tools.supplement_library_dedup import split_routes
    live_index,live_evidence=library_index_for_cohort(cohort)
    from asset_version_exclusions import excluded_version
    rules=read(root/'policies/asset_version_exclusions.json')['asset_exclusions']
    for route in routes['assets']:
        token=route['source']['instance_token']
        live_index[token]=[m for m in live_index.get(token,[]) if not (m['payload_present'] and
            excluded_version(route['scene_id'],m['asset_id'],token,m['path'],rules))]
    novel,reuse=split_routes(routes['assets'],live_index)
    # One producer per true source instance, including assets still awaiting
    # curation/publication. Hold the reservation lock across check and write.
    novel,pending=partition_routes(novel,registry,batch,cohort)
    reuse+=pending
    (batch/'existing_asset_reuse.json').write_text(json.dumps(dict(library=live_evidence,skipped_generation=reuse),indent=2)+'\n')
    handoff_path=batch/'flux_input.json';routes_path=batch/'asset_routes.json'
    if reuse:
        if (batch/'generation/generation.json').exists():
            raise ValueError('Existing generation now overlaps library; retain evidence and explicitly reuse library assets')
        ids={r['obj_id'] for r in novel}
        handoff_path=batch/'flux_input_novel.json';routes_path=batch/'asset_routes_novel.json'
        handoff_path.write_text(json.dumps([r for r in read(batch/'flux_input.json') if r['obj_id'] in ids],indent=2)+'\n')
        routes_path.write_text(json.dumps(dict(routes,assets=novel,flux_input=str(handoff_path),flux_input_sha256=hashlib.sha256(handoff_path.read_bytes()).hexdigest()),indent=2)+'\n')
    if not novel:
        (batch/'generation').mkdir(exist_ok=True)
        (batch/'generation/generation.json').write_text(json.dumps(dict(status='generated_pending_curation',assets=[],counts=dict(generated=0,reuse_existing=len(reuse)),signature=hashlib.sha256(routes_path.read_bytes()).hexdigest()),indent=2)+'\n')
        update('reuse_or_resume_existing_assets',counts=dict(generated=0,reuse_existing=len(reuse)-len(pending),
            resume_existing_generation=len(pending)),library_published=False)
        return
    reserved_receipts={}
    for route in novel:
        annotation_token=route['source']['instance_token'];token=canonical_instance(annotation_token)
        reserved_receipts[route['obj_id']]=registry/(token+'.json')
        atomic_write(registry/(token+'.json'),dict(instance_token=token,scene=route['scene_id'],obj_id=route['obj_id'],
            annotation_instance_token=annotation_token,
            batch=str(batch),route_sha256=hashlib.sha256(json.dumps(route,sort_keys=True).encode()).hexdigest(),
            generation_receipt=str(batch/'generation/generation.json'),state='reserved_or_resuming',updated=time.time(),
            **({'generation_cohort':cohort} if cohort is not None else {})))
    # Fresh identity reservations are now durable and block other producers.
    # Different batches may generate on distinct leased GPUs concurrently.
    # Keep the historical non-cohort workflow unchanged.
    if cohort is not None:
        fcntl.flock(generation_slot,fcntl.LOCK_UN)
        generation_slot.close()
    python='/mnt/ojc/miniconda3/envs/vllm_vlm/bin/python'
    cmd=[python,'-B','-m','asset_extraction.generation','--handoff',str(handoff_path),'--routes',str(routes_path),
        '--config','/mnt/ojc/pre_flux_pipeline/configs/generation.example.json','--work',str(batch/'generation'),'--gpus',*map(str,a.gpus)]
    if cohort is not None:cmd+=['--maximum-attempts-per-stage','1']
    with (batch/'generation.log').open('a') as log:
        proc=subprocess.Popen(cmd,cwd='/mnt/ojc/pre_flux_pipeline',env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4'),
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        update('generation_running',pid=proc.pid,command=cmd,queries=len(verified));code=proc.wait()
    state=read(batch/'generation/generation.json') if (batch/'generation/generation.json').exists() else {}
    terminal=None
    if cohort is not None and code in [0,1]:
        terminal=terminal_results(state,{r['obj_id'] for r in novel})
        atomic_write(batch/'fresh_terminal_generation.json',dict(terminal,
            generation=dict(path=str(batch/'generation/generation.json'),sha256=hashlib.sha256((batch/'generation/generation.json').read_bytes()).hexdigest()),
            maximum_attempts_per_stage=state['maximum_attempts_per_stage'],retry_failed_objects=False))
    successful=set(terminal['generated_obj_ids']) if terminal is not None else set()
    for route in novel:
        receipt=reserved_receipts[route['obj_id']];entry=read(receipt)
        atomic_write(receipt,dict(entry,state='generated_pending_curation' if (route['obj_id'] in successful if terminal is not None else code==0) else
            ('failed_no_automatic_retry' if cohort is not None else 'needs_resume'),updated=time.time()))
    if terminal is not None and terminal['failed']:
        update(PARTIAL_READY if terminal['generated'] else 'generation_failed_no_retry',
            returncode=code,counts=state['counts'],held_objects=terminal['failed'],terminal_results=str(batch/'fresh_terminal_generation.json'),library_published=False)
        return
    update('generated_pending_geometry_and_insertion_review' if code==0 and state.get('status')=='generated_pending_curation' else 'generation_needs_repair',
        returncode=code,counts=state.get('counts'),library_published=False)

if __name__=='__main__':main()
