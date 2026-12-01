"""Execute frozen rigid windows on multiple GPUs, then append completed data.

Input is a queue of source-reviewed input_spec.json files, not source proposals.
Existing components retain authority for trajectories, rendering and integrity.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import queue as task_queue
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from tools.source_screening_state import read,write,sha,validate_plan
from tools.capture_queue_revocation import revoked_queue


def process_identity(pid):
    try:
        proc=Path('/proc')/str(pid)
        fields=(proc/'stat').read_text().rsplit(')',1)[1].split()
        if fields[0]=='Z':return None
        return dict(pid=pid,start_ticks=fields[19],command=(proc/'cmdline').read_bytes().decode().rstrip('\0').split('\0'))
    except (FileNotFoundError,ProcessLookupError):return None


def acquire_available_gpu(gpus, lease_root, memory_free, minimum_free_mib=30000,secondary_minimum_free_mib=None):
    """Take one free lease without holding another GPU while waiting."""
    # Fit lighter render work into shared cards and preserve roomy cards for
    # model generation. Never require a completely idle device.
    for gpu in sorted(gpus, key=lambda g: memory_free.get(g, 0)):
        if memory_free.get(gpu, 0) < minimum_free_mib:
            continue
        handle = (lease_root/f'{gpu}.lock').open('a')
        try:
            fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            # At most one additional lightweight render may share a card whose
            # primary task leaves a large memory margin. Existing leases stay
            # intact; generation/legacy render workers are never interrupted.
            if secondary_minimum_free_mib is not None and memory_free.get(gpu,0)>=max(minimum_free_mib,secondary_minimum_free_mib):
                shared=(lease_root/f'{gpu}.shared_render.lock').open('a')
                try:fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:shared.close()
                else:return gpu,shared
            continue
        return gpu, handle
    return None


def run_stage(folder,stage,command,env):
    marker=folder/f'pipeline_{stage}_process.json'
    if marker.exists():
        saved=read(marker)
        if saved['command']!=command:raise ValueError('Stage command changed: '+stage)
        while process_identity(saved['pid'])==saved['identity']:
            time.sleep(5)
        if saved.get('returncode') is not None:
            if saved['returncode']:raise RuntimeError(f'{stage} previously failed; no automatic repair/retry')
            return
        # An orphaned child is terminal now; immutable component receipts decide
        # reuse or resume. A timeout alone never reaches this branch.
    with (folder/f'pipeline_{stage}.log').open('ab') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        identity=process_identity(child.pid)
        if identity is None:
            code=child.wait()
            if code:raise RuntimeError(f'{stage} exited before process identity could be recorded: {code}')
            return
        record=dict(pid=child.pid,identity=identity,command=command,started=time.time(),returncode=None)
        write(marker,record)
        code=child.wait()
        record.update(returncode=code,finished=time.time());write(marker,record)
        if code:raise RuntimeError(f'{stage} failed with code {code}; see {folder/f"pipeline_{stage}.log"}')


def validate_queue(config):
    gpus=config['gpus']
    if not gpus or len(gpus)!=len(set(gpus)) or any(g not in range(8) for g in gpus):
        raise ValueError('Expected distinct GPU indices 0..7')
    ids=set();folders=set();contracts=[];ledgers=set()
    for job in config['jobs']:
        if job['gpu'] not in gpus:raise ValueError('Job GPU is outside this queue')
        path=Path(job['spec']).resolve();spec=read(path)
        if sha(path)!=job['spec_sha256']:raise ValueError('Frozen input spec changed')
        c=spec['temporal_contract'];folder=str(Path(job['output']).resolve())
        if c['temporal_contract_version']!=2 or c['source_track']!='rigid':raise ValueError('Only rigid v2 windows are scheduled')
        if c['clip_id'] in ids or folder in folders:raise ValueError('Duplicate window or output directory')
        ids.add(c['clip_id']);folders.add(folder);contracts.append(c);ledgers.add(spec['retained_times_ledger'])
    if len(ledgers)!=1:raise ValueError('Queue must use one physical-capture ledger')
    ledger=read(next(iter(ledgers)));existing={c['clip_id']:c for c in ledger['clips']}
    pending=[]
    for c in contracts:
        if c['clip_id'] in existing:
            if any(existing[c['clip_id']].get(k)!=v for k,v in c.items()):raise ValueError('Existing window changed')
        else:pending.append(c)
    validate_plan(ledger['clips']+pending)
    return contracts


def execute_job(job,config,env):
    folder=Path(job['output']).resolve();folder.mkdir(parents=True,exist_ok=True)
    status=folder/'pipeline_status.json'
    def record(state,**extra):
        value=dict(state=state,gpu=job['gpu'],spec=job['spec'],updated=time.time(),**extra)
        write(status,value);return value
    with (folder/'.pipeline.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=read(job['spec']);clip=spec['temporal_contract']['clip_id']
        if sha(job['spec'])!=job['spec_sha256']:raise ValueError('Input spec changed after queue validation')
        if (folder/'save_receipt.json').exists():
            receipt=read(folder/'save_receipt.json');link=receipt['publication']
            if receipt['state']!='saved' or sha(link['path'])!=link['sha256']:raise ValueError('Saved receipt changed')
            return record('saved_reused',publication=link,new_groups=0)
        if status.exists() and read(status)['state']=='deferred':return read(status)
        for external in ('save_launch_receipt.json','launch_receipt.json'):
            path=folder/external
            if path.exists():
                pid=read(path)['pid'];identity=process_identity(pid)
                while identity is not None and process_identity(pid)==identity:
                    record('waiting_existing_worker',existing_pid=pid);time.sleep(5)
        if (folder/'save_receipt.json').exists():
            receipt=read(folder/'save_receipt.json');link=receipt['publication']
            if sha(link['path'])!=link['sha256']:raise ValueError('Existing publication changed')
            return record('saved_reused',publication=link,new_groups=0)
        if not (folder/'manifest.json').exists():
            record('preparing')
            run_stage(folder,'prepare',[sys.executable,str(ROOT/'tools/prepare_reviewed_rigid_clip.py'),
                '--spec',job['spec'],'--output',str(folder)],env)
        manifest=read(folder/'manifest.json')
        if manifest['asset_input_spec']['sha256']!=job['spec_sha256']:
            raise ValueError('Prepared manifest belongs to a different spec')
        render=folder/'pilot_receipt.json'
        if not render.exists() or read(render)['state']!='finished':
            if render.exists():raise RuntimeError('Existing render failed; deferred without automatic repair')
            queue=read(folder/'queue.json');queue.update(build_review_panels=False,minimum_free_gib=5)
            if 'runtime_minimum_free_gpu_mib' in config:
                queue['minimum_free_gpu_mib']=config['runtime_minimum_free_gpu_mib']
            for row in queue['jobs']:row['gpu']=job['gpu']
            runtime=folder/f'queue.gpu{job["gpu"]}.json';write(runtime,queue)
            record('rendering')
            run_stage(folder,'render',[sys.executable,str(ROOT/'tools/run_prepared_asset_pilots.py'),
                '--queue',str(runtime),'--gpu',str(job['gpu'])],env)
        if read(render)['state']!='finished':raise RuntimeError('Render did not finish successfully')
        if config.get('release_gpu_for_save'):config['release_gpu_for_save']()
        record('saving')
        from tools.save_completed_rigid_clip import save
        production=Path(config['production_root'])/clip
        result=save(folder,config['initial_previous'],production,config['dataset'],latest_previous=True)
        return record('saved',publication=dict(path=str(production/'publication.json'),sha256=sha(production/'publication.json')),
            new_groups=result['new_groups'],dataset_version=result['dataset_version'])


def run(queue_path, shared_gpus=None, maximum_workers=1, minimum_free_gpu_mib=30000,render_batch_size=None,batch_save=False):
    queue_path=Path(queue_path).resolve()
    if revoked_queue(queue_path):raise ValueError('Revoked unpublished queue cannot run')
    config=read(queue_path);validate_queue(config)
    state_root=queue_path.parent/'pipeline';state_root.mkdir(parents=True,exist_ok=True)
    with (state_root/'.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=state_root/'queue_binding.json';binding=dict(path=str(queue_path),sha256=sha(queue_path))
        if receipt.exists() and read(receipt)!=binding:raise ValueError('Queue changed; use a new batch directory')
        write(receipt,binding)
        env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT/'tools'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
            MPLCONFIGDIR=str(ROOT/'experiments/full_frame_20261124/mpl_cache'))
        gpu_leases=Path(config['dataset'])/'.gpu_leases';gpu_leases.mkdir(parents=True,exist_ok=True)
        if shared_gpus is not None:
            if not shared_gpus or len(set(shared_gpus))!=len(shared_gpus) or any(g not in range(8) for g in shared_gpus):
                raise ValueError('Expected distinct shared GPU indices 0..7')
            if not 1 <= maximum_workers <= len(shared_gpus):
                raise ValueError('Invalid shared GPU worker count')
            if minimum_free_gpu_mib <= 0:raise ValueError('GPU memory threshold must be positive')
            config['runtime_minimum_free_gpu_mib']=minimum_free_gpu_mib
            policy=queue_path.parent.parent/'parallel_resource_authorization_20261130.json'
            resources=read(policy) if policy.exists() else {}
            requested_maximum_workers=maximum_workers
            worker_floor=resources.get('shared_render_minimum_workers_per_queue',1)
            if type(worker_floor) is not int or not 1<=worker_floor<=8:
                raise ValueError('Shared render worker floor must be 1..8')
            # Read at process startup so a running admission watcher can launch
            # new queues at the current capacity without being restarted. The
            # existing atomic work queue and per-card leases still own dispatch.
            maximum_workers=max(maximum_workers,min(worker_floor,len(shared_gpus)))
            config['batch_save_completed_outputs']=batch_save or resources.get('batch_save_completed_outputs',False)
            if render_batch_size is None:render_batch_size=resources.get('singleframe_render_batch_size',1)
            secondary_minimum=resources.get('secondary_render_minimum_free_gpu_mib')
            from tools.batched_singleframe_execution import group_singleframes,execute_batch
            pending=task_queue.Queue()
            for jobs in group_singleframes(config['jobs'],render_batch_size):pending.put(jobs)
            def shared_worker(slot):
                outcomes=[]
                def state(value,**extra):
                    write(state_root/f'gpu{slot}.json',dict(state=value,pid=os.getpid(),worker_slot=slot,
                        allowed_gpus=shared_gpus,outcomes=outcomes,updated=time.time(),**extra))
                while True:
                    try:originals=pending.get_nowait()
                    except task_queue.Empty:break
                    jobs=[dict(j) for j in originals];job=jobs[0];handle=None
                    def release_gpu():
                        nonlocal handle
                        if handle is not None:
                            fcntl.flock(handle,fcntl.LOCK_UN);handle.close();handle=None
                    try:
                        folder=Path(job['output'])
                        already_saved=all((Path(j['output'])/'save_receipt.json').exists() for j in jobs)
                        already_deferred=all((Path(j['output'])/'pipeline_status.json').exists() and read(Path(j['output'])/'pipeline_status.json')['state']=='deferred' for j in jobs)
                        if not already_saved and not already_deferred:
                            while handle is None:
                                raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
                                memory={int(i):int(v) for i,v in (line.split(',') for line in raw.splitlines())}
                                free=shutil.disk_usage(queue_path.parent).free/2**30
                                acquired=acquire_available_gpu(shared_gpus,gpu_leases,memory,minimum_free_gpu_mib,secondary_minimum) if free>=5.25 else None
                                if acquired is not None:
                                    job['gpu'],handle=acquired
                                    for member in jobs:member['gpu']=job['gpu']
                                    break
                                state('waiting_shared_capacity',spec=job['spec'],free_gpu_mib=memory,free_gib=free)
                                time.sleep(10)
                            state('running',gpu=job['gpu'],spec=job['spec'],lease=str(handle.name))
                        job_config=dict(config,release_gpu_for_save=release_gpu)
                        results=(execute_batch(jobs,job_config,env,queue_path.parent/'render_batches') if len(jobs)>1
                                 else [execute_job(job,job_config,env)])
                    except Exception as error:
                        results=[]
                        for member in jobs:
                            if (Path(member['output'])/'save_receipt.json').exists():
                                results.append(execute_job(member,config,env));continue
                            result=dict(state='deferred',gpu=member['gpu'],spec=member['spec'],reason=str(error),error_type=type(error).__name__,updated=time.time())
                            write(Path(member['output'])/'pipeline_status.json',result);results.append(result)
                    finally:
                        release_gpu()
                        pending.task_done()
                    outcomes.extend(results)
                    state('running',gpu=job['gpu'])
                state('finished')
                return outcomes
            write(state_root/'status.json',dict(state='running',pid=os.getpid(),gpus=shared_gpus,
                maximum_workers=maximum_workers,requested_maximum_workers=requested_maximum_workers,
                shared_render_minimum_workers_per_queue=worker_floor,
                resource_policy=dict(path=str(policy),sha256=sha(policy)) if policy.exists() else None,
                render_batch_size=render_batch_size,batch_save_completed_outputs=config['batch_save_completed_outputs'],
                shared_capacity_scheduling=True,jobs=len(config['jobs']),started=time.time()))
            with ThreadPoolExecutor(max_workers=maximum_workers) as pool:
                outcomes=[x for rows in pool.map(shared_worker,range(maximum_workers)) for x in rows]
            result=dict(state='finished',updated=time.time(),gpus=shared_gpus,jobs=len(outcomes),
                maximum_workers=maximum_workers,requested_maximum_workers=requested_maximum_workers,
                shared_render_minimum_workers_per_queue=worker_floor,
                saved=sum(x['state']=='saved' for x in outcomes),reused=sum(x['state']=='saved_reused' for x in outcomes),
                deferred=sum(x['state']=='deferred' for x in outcomes),new_groups=sum(x.get('new_groups',0) for x in outcomes),outcomes=outcomes)
            write(state_root/'status.json',result);return result
        def worker(gpu):
            outcomes=[]
            with (gpu_leases/f'{gpu}.lock').open('a') as gpu_lease:
                fcntl.flock(gpu_lease,fcntl.LOCK_EX)
                write(state_root/f'gpu{gpu}.json',dict(state='running',gpu=gpu,pid=os.getpid(),jobs=sum(j['gpu']==gpu for j in config['jobs'])))
                for job in config['jobs']:
                    if job['gpu']!=gpu:continue
                    try:result=execute_job(job,config,env)
                    except Exception as error:
                        result=dict(state='deferred',gpu=gpu,spec=job['spec'],reason=str(error),error_type=type(error).__name__,updated=time.time())
                        write(Path(job['output'])/'pipeline_status.json',result)
                    outcomes.append(result)
                    write(state_root/f'gpu{gpu}.json',dict(state='running',gpu=gpu,pid=os.getpid(),outcomes=outcomes,updated=time.time()))
            write(state_root/f'gpu{gpu}.json',dict(state='finished',gpu=gpu,outcomes=outcomes,updated=time.time()))
            return outcomes
        write(state_root/'status.json',dict(state='running',pid=os.getpid(),gpus=config['gpus'],jobs=len(config['jobs']),started=time.time()))
        with ThreadPoolExecutor(max_workers=len(config['gpus'])) as pool:
            outcomes=[x for rows in pool.map(worker,config['gpus']) for x in rows]
        result=dict(state='finished',updated=time.time(),gpus=config['gpus'],jobs=len(outcomes),
            saved=sum(x['state']=='saved' for x in outcomes),reused=sum(x['state']=='saved_reused' for x in outcomes),
            deferred=sum(x['state']=='deferred' for x in outcomes),new_groups=sum(x.get('new_groups',0) for x in outcomes),outcomes=outcomes)
        write(state_root/'status.json',result);return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--queue',type=Path,required=True)
    parser.add_argument('--validate-only',action='store_true')
    parser.add_argument('--shared-gpus',type=int,nargs='+')
    parser.add_argument('--maximum-workers',type=int,default=1)
    parser.add_argument('--minimum-free-gpu-mib',type=int,default=30000)
    parser.add_argument('--render-batch-size',type=int)
    parser.add_argument('--batch-save',action='store_true',help='Publish checked independent captures once per render batch')
    args=parser.parse_args()
    if args.validate_only:print('Validated',len(validate_queue(read(args.queue))),'frozen rigid windows')
    else:print(run(args.queue,args.shared_gpus,args.maximum_workers,args.minimum_free_gpu_mib,args.render_batch_size,args.batch_save))
