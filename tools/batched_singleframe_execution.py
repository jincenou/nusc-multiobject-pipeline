"""Share scene loading and optional publication across independent captures."""
from contextlib import ExitStack
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha,capture_identity
from tools.capture_execution_membership import validate_current_asset_holds


def group_singleframes(jobs,maximum):
    """Only co-locate independent singleframes from the exact same capture cache."""
    if not 1<=maximum<=10:raise ValueError('Batch at most ten independent captures')
    groups=[];current=[];previous=None;timestamps=set()
    for job in jobs:
        spec=read(job['spec']);captures=spec['temporal_contract']['captures']
        singleton=len(captures)==1
        key=(captures[0]['scene'],spec.get('captures'),spec.get('raw')) if singleton else None
        stamp=min(e['timestamp_us'] for e in captures[0]['exposures'])
        if current and (key is None or key!=previous or len(current)>=maximum or any(abs(stamp-t)<=1 for t in timestamps)):
            groups.append(current);current=[];timestamps=set()
        current.append(job);timestamps.add(stamp);previous=key
        if not singleton:
            groups.append(current);current=[];timestamps=set();previous=None
    if current:groups.append(current)
    return groups


def merged_manifest(manifests):
    if not 2<=len(manifests)<=10:raise ValueError('Expected two to ten singleframe manifests')
    first=manifests[0];keys=['scene','captures','raw','combination_policy']
    if first['combination_policy']!='all_eligible_once':raise ValueError('Full combinations required')
    result={k:copy.deepcopy(first[k]) for k in keys};result['bundles']=[];seen=set()
    for manifest in manifests:
        if any(manifest[k]!=first[k] for k in keys):raise ValueError('Cannot combine different scene inputs')
        if len(manifest['bundles'])!=1:raise ValueError('Only independent singleframes may share this render')
        spec=read(manifest['asset_input_spec']['path'])
        if sha(manifest['asset_input_spec']['path'])!=manifest['asset_input_spec']['sha256']:raise ValueError('Input spec changed')
        frames=spec['temporal_contract']['captures']
        if len(frames)!=1:raise ValueError('Temporal clips must use their original runner')
        key=capture_identity(frames[0])
        if key in seen:raise ValueError('Duplicate physical capture in render batch')
        seen.add(key);result['bundles'].extend(copy.deepcopy(manifest['bundles']))
    result.update(independent_capture_contracts=True,source_input_specs=[m['asset_input_spec'] for m in manifests],
        batching_policy='One model load; original singleframe contracts and complete members retained independently')
    return result


def link_group(source,destination):
    destination.mkdir(parents=True,exist_ok=True)
    for src in source.rglob('*'):
        dst=destination/src.relative_to(source)
        if src.is_symlink():raise ValueError('Unexpected symlink in render output')
        if src.is_dir():dst.mkdir(exist_ok=True)
        elif dst.exists():
            if sha(src)!=sha(dst):raise ValueError('Existing output differs from immutable batch output')
        else:os.link(src,dst)


def execute_batch(jobs,config,env,root):
    from tools.run_rigid_dataset_pipeline import execute_job,run_stage
    from tools.save_completed_rigid_clip import verify_render_membership
    root=Path(root);outcomes=[];fresh=[]
    # Finished or previously attempted jobs retain the ordinary resume policy.
    for job in jobs:
        folder=Path(job['output']);status=folder/'pipeline_status.json'
        if ((folder/'save_receipt.json').exists() or (folder/'pilot_receipt.json').exists()
                or (folder/'pipeline_render_process.json').exists()
                or (status.exists() and read(status).get('state')=='deferred')):
            # Fresh jobs below may still need this lease. Release only after the
            # entire group's GPU work has completed, not for a reused prefix.
            existing_config={k:v for k,v in config.items() if k!='release_gpu_for_save'}
            outcomes.append(execute_job(job,existing_config,env))
        else:fresh.append(job)
    if len(fresh)<2:
        return outcomes+[execute_job(j,config,env) for j in fresh]
    identifier=hashlib.sha256(json.dumps([j['spec_sha256'] for j in fresh]).encode()).hexdigest()[:20]
    batch=root/('singleframes_'+identifier);batch.mkdir(parents=True,exist_ok=True)
    started=time.time();prepared=[];rendered=[]
    def failed(job,error):
        result=dict(state='deferred',gpu=job['gpu'],spec=job['spec'],reason=str(error),error_type=type(error).__name__,
                    updated=time.time(),shared_render_batch=str(batch))
        write(Path(job['output'])/'pipeline_status.json',result);outcomes.append(result)
    with ExitStack() as stack:
        for job in sorted(fresh,key=lambda j:j['output']):
            folder=Path(job['output']);folder.mkdir(parents=True,exist_ok=True)
            handle=stack.enter_context((folder/'.pipeline.lock').open('a'))
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for job in fresh:
            folder=Path(job['output'])
            try:
                assert sha(job['spec'])==job['spec_sha256'],'Input spec changed'
                validate_current_asset_holds(read(job['spec']))
                write(folder/'pipeline_status.json',dict(state='preparing_shared_render',gpu=job['gpu'],spec=job['spec'],updated=time.time(),shared_render_batch=str(batch)))
                if not (folder/'manifest.json').exists():
                    run_stage(folder,'prepare',[sys.executable,str(ROOT/'tools/prepare_reviewed_rigid_clip.py'),
                        '--spec',job['spec'],'--output',str(folder)],env)
                manifest=read(folder/'manifest.json')
                assert manifest['asset_input_spec']['sha256']==job['spec_sha256']
                prepared.append((job,manifest))
            except Exception as error:failed(job,error)
        if len(prepared)<2:
            # Release the job locks before delegating to the ordinary executor.
            rendered=[j for j,m in prepared]
        else:
            manifest=merged_manifest([m for j,m in prepared]);write(batch/'manifest.json',manifest)
            queue=dict(renderer='render_object_subsets_v9.py',minimum_free_gib=5,
                minimum_free_gpu_mib=config.get('runtime_minimum_free_gpu_mib',30000),
                build_review_panels=False,temporal_max_gap_us=1,
                jobs=[dict(gpu=fresh[0]['gpu'],scene=manifest['scene'],manifest=str(batch/'manifest.json'),
                           requested_assets=sorted({a['instance_token'] for j,m in prepared for a in read(j['spec'])['assets']}))])
            write(batch/'queue.json',queue)
            for job,original in prepared:
                write(Path(job['output'])/'pipeline_status.json',dict(state='rendering_shared_batch',gpu=job['gpu'],spec=job['spec'],updated=time.time(),shared_render_batch=str(batch)))
            render_error=None
            try:
                run_stage(batch,'render',[sys.executable,str(ROOT/'tools/run_prepared_asset_pilots.py'),
                    '--queue',str(batch/'queue.json'),'--gpu',str(fresh[0]['gpu'])],env)
            except Exception as error:render_error=error
            audits={}
            for path in (batch/'pilot/groups').glob('*/audit.json'):
                audit=read(path);key=capture_identity(dict(scene=audit['scene'],exposures=audit['views']))
                if key in audits:raise ValueError('Multiple rendered groups for one physical capture')
                audits[key]=path
            for job,original in prepared:
                folder=Path(job['output']);contract=read(job['spec'])['temporal_contract'];key=capture_identity(contract['captures'][0])
                try:
                    if key not in audits:raise RuntimeError(str(render_error or 'No valid complete output for this capture in shared batch'))
                    audit=audits[key];verify_render_membership(contract,[audit])
                    link_group(audit.parent,folder/'pilot/groups'/audit.parent.name)
                    evidence=dict(path=str(audit),sha256=sha(audit),batch_manifest=dict(path=str(batch/'manifest.json'),sha256=sha(batch/'manifest.json')))
                    parent_status=read(batch/'pilot/status.json')
                    write(folder/'pilot/status.json',dict(state='finished_candidates',counters=dict(completed=1,resumed=0,failed=0,
                        no_visible_insert=0,duplicate_rgb_pairs=0),shared_render=evidence,model_loads=0,shared_scene_model_loads=parent_status['model_loads'],
                        training_quality_certified=False))
                    write(folder/'pilot_receipt.json',dict(state='finished',returncode=0,scene=original['scene'],gpu=job['gpu'],
                        candidate_groups=1,requested_assets=contract['captures'][0]['members'],shared_render=evidence,
                        visual_review_state='not_required_per_clip_save_completed_output'))
                    rendered.append(job)
                except Exception as error:failed(job,error)
            write(batch/'batch_receipt.json',dict(started=started,finished=time.time(),prepared=len(prepared),
                successful_complete_captures=len(rendered),deferred=len(prepared)-len(rendered),model_loads=1,
                no_new_assets_generated=True,independent_singleframe_contracts=True,
                original_spec_hashes=[j['spec_sha256'] for j,m in prepared]))
    if len(rendered)>1 and config.get('batch_save_completed_outputs',False):
        from tools.save_completed_rigid_batch import save_batch
        if config.get('release_gpu_for_save'):config['release_gpu_for_save']()
        for job in rendered:
            write(Path(job['output'])/'pipeline_status.json',dict(state='saving_shared_batch',gpu=job['gpu'],
                spec=job['spec'],updated=time.time(),shared_render_batch=str(batch)))
        result=save_batch([j['output'] for j in rendered],batch,config['initial_previous'],
            Path(config['production_root'])/('_batch_'+identifier),config['dataset'])
        for job in rendered:
            key=str(Path(job['output']).resolve())
            if key in result['saved']:
                value=dict(result['saved'][key],gpu=job['gpu'],spec=job['spec'],updated=time.time(),shared_render_batch=str(batch))
                write(Path(job['output'])/'pipeline_status.json',value);outcomes.append(value)
            else:failed(job,RuntimeError(result['deferred'][key]['reason']))
        return outcomes
    for job in rendered:
        try:outcomes.append(execute_job(job,config,env))
        except Exception as error:failed(job,error)
    return outcomes
