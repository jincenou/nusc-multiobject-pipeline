"""Freeze new full-scope capture opportunities after terminal asset decisions."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha
from tools.run_rigid_dataset_pipeline import process_identity,validate_queue
from tools.capture_queue_revocation import revoked_queue


def terminal_inputs(fresh):
    """Ignore changing progress counters; react to immutable decisions/handoffs."""
    paths=set()
    # Membership-classification fixes require a fresh full-scope decision even
    # when no new asset has completed. Progress counters still do not rescan.
    paths.update([ROOT/'tools/build_automatic_capture_admission.py',ROOT/'tools/fresh_generation_results.py'])
    paths.update(fresh.glob('joint*/revocation.json'))
    paths.update(fresh.glob('native_support_current.json'))
    for name in ['deferred_objects.json','execution_policy_v2.json','generation_cohort.json']:
        paths.add(fresh/name)
    for pattern in ['automatic_source_intake*/summary.json','source_masks_batch*/mask_auto_checks/mask_reviews.json']:
        paths.update(fresh.glob(pattern))
    for batch in (fresh/'generation_batches').glob('batch*'):
        for name in ['capacity_queue_outcome.json','geometry_reviews.json','geometry_reviews_v2.json']:
            p=batch/name
            if p.exists():paths.add(p)
        for p in batch.glob('bindings*/status.json'):
            if read(p).get('state')=='completed':
                paths.add(p)
                handoff=p.parent/'asset_handoff.json'
                if handoff.exists():paths.add(handoff)
        # Terminal failures must be visible even when geometry/binding never ran.
        guard=batch/'guard_status.json'
        if guard.exists() and any(x in read(guard).get('stage','') for x in ['failed','not_complete','disk_reserve_stop']):
            paths.add(guard)
    records=[dict(path=str(p),sha256=sha(p)) for p in sorted(paths)]
    return dict(fingerprint=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest(),evidence=records)


def next_directory(fresh,prefix):
    numbers=[]
    for path in fresh.glob(prefix+'*'):
        match=re.fullmatch(re.escape(prefix)+r'(\d+)',path.name)
        if match:numbers.append(int(match[1]))
    return fresh/(prefix+f'{max(numbers,default=0)+1:02d}')


def live_launch(path):
    launch=read(path)
    current=process_identity(launch['pid'])
    return current is not None and current['start_ticks']==str(launch['start_ticks']) and current['command']==launch['command']


def upstream_state(fresh):
    records=[]
    for pattern in ['capacity_generation_queue*/launch.json','automatic_binding_followup*/launch.json','mask_to_generation_followup*/launch.json']:
        for p in sorted(fresh.glob(pattern)):
            status=p.parent/'status.json';value=read(status) if status.exists() else {}
            records.append(dict(path=str(p),live=live_launch(p),state=value.get('state')))
    return records


def production_state(fresh):
    counts=Counter();queued=0;running=0
    for p in sorted(fresh.glob('joint*/queue.json')):
        if revoked_queue(p):continue
        launch=p.parent/'launch.json'
        if launch.exists() and live_launch(launch):running+=1
        for job in read(p)['jobs']:
            queued+=1;folder=Path(job['output'])
            status=folder/'pipeline_status.json'
            if (folder/'save_receipt.json').exists():counts['saved']+=1
            elif status.exists() and read(status).get('state')=='deferred':counts['deferred']+=1
            else:counts['pending']+=1
    return dict(jobs=queued,running_controllers=running,**counts)


def launch_joint(queue,workers,batch_save=False):
    folder=queue.parent
    with (folder/'.launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if revoked_queue(queue):raise ValueError('Revoked queue must never be relaunched')
        if (folder/'launch.json').exists():
            existing=read(folder/'launch.json')
            assert existing['queue_sha256']==sha(queue), 'Existing launch belongs to a changed queue'
            return existing
        config=read(queue);validate_queue(config)
        command=[sys.executable,'-B',str(ROOT/'tools/run_rigid_dataset_pipeline.py'),'--queue',str(queue),
                 '--shared-gpus',*map(str,range(8)),'--maximum-workers',str(workers),'--minimum-free-gpu-mib','6144']
        if batch_save:command.append('--batch-save')
        env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT/'tools'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        with (folder/'controller.log').open('ab') as log:
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        identity=process_identity(child.pid);assert identity is not None
        result=dict(pid=child.pid,start_ticks=identity['start_ticks'],command=command,started=time.time(),
                    jobs=len(config['jobs']),gpus=list(range(8)),shared_with_other_tasks=True,maximum_workers=workers,
                    parent_followup=os.getpid(),queue_sha256=sha(queue),minimum_free_gpu_mib=6144,minimum_free_gib=5)
        write(folder/'launch.json',result)
        return result


def continuation_state(fresh,resume_snapshot=None):
    """Recover committed scans and include every existing queue without resubmission."""
    owned=sorted(fresh.glob('joint*/queue.json'))
    if resume_snapshot is None:return [],owned,None,False,None
    previous=read(resume_snapshot)
    if previous['state'] not in ['waiting_terminal_asset_decisions_or_production','new_capture_queue_frozen','waiting_disk_for_new_intake',
            'upstream_terminal_incomplete_preserved','completed_automatic_followup_pending_final_scope_audit']:
        raise ValueError('Cannot resume an unfinished admission writer')
    scans=previous['scans']
    for scan in scans:
        summary=Path(scan['admission'])/'summary.json'
        if sha(summary)!=scan['summary_sha256']:raise ValueError('Completed admission evidence changed')
        if Path(scan['joint'])/'queue.json' not in owned:raise ValueError('A committed queue is missing')
    if any(Path(p) not in owned for p in previous['owned_joint_queues']):
        raise ValueError('A previously owned queue is missing')
    fingerprint=scans[-1]['input_fingerprint'] if scans else None
    more=bool(scans and read(Path(scans[-1]['admission'])/'summary.json')['next_capacity_batch_needed']>0)
    return scans,owned,fingerprint,more,dict(path=str(resume_snapshot),sha256=sha(resume_snapshot))


def active_limit(fresh,fallback):
    path=fresh/'parallel_resource_authorization_20261130.json'
    value=read(path).get('automatic_capture_maximum_active_joint_queues',fallback) if path.exists() else fallback
    if type(value) is not int or not 1<=value<=8:raise ValueError('Automatic queue capacity must be 1..8')
    return value


def run(fresh,native,output,limit,maximum_active,resume_snapshot=None):
    output.mkdir(parents=True,exist_ok=True)
    lock=(output/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (output/'status.json').exists(),'Existing followup must be inspected; no blind restart'
    # A single watcher owns all automatic expansions in this fresh cohort.
    owner=(fresh/'.capture_admission_followup.lock').open('a');fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
    scans,owned,last_fingerprint,needs_more,resumed=continuation_state(fresh,resume_snapshot)
    capacity=active_limit(fresh,maximum_active)
    def status(state,**extra):
        write(output/'status.json',dict(state=state,pid=os.getpid(),updated=time.time(),scans=scans,
            owned_joint_queues=[str(p) for p in owned],maximum_active_joint_queues=capacity,
            resumed_from=resumed,goal_complete=False,**extra))
    while True:
        capacity=active_limit(fresh,maximum_active)
        owned=sorted(set(owned)|set(fresh.glob('joint*/queue.json')))
        upstream=upstream_state(fresh)
        operational=[p for p in owned if not revoked_queue(p)]
        active=sum((p.parent/'launch.json').exists() and live_launch(p.parent/'launch.json') for p in operational)
        for queue in operational:
            if active>=capacity:break
            if not (queue.parent/'launch.json').exists() and read(queue)['jobs']:
                launch_joint(queue,1)
                if live_launch(queue.parent/'launch.json'):active+=1
        decision=terminal_inputs(fresh)
        if decision['fingerprint']!=last_fingerprint or needs_more:
            if shutil.disk_usage(fresh).free/2**30<6.25:
                status('waiting_disk_for_new_intake',upstreams=upstream,production=production_state(fresh));time.sleep(15);continue
            admission=next_directory(fresh,'automatic_capture_admission')
            joint=next_directory(fresh,'joint')
            inputs=output/f'inputs_{len(scans)+1:04d}.json';write(inputs,decision)
            command=[sys.executable,'-B',str(ROOT/'tools/build_automatic_capture_admission.py'),
                     '--fresh',str(fresh),'--native-root',str(native),'--output',str(admission),'--joint',str(joint),
                     '--limit',str(limit),'--gpu','0']
            with (output/f'scan_{len(scans)+1:04d}.log').open('ab') as log:
                child=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT/'tools'),
                    OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                while child.poll() is None:
                    status('building_full_scope_admission',child_pid=child.pid,admission=str(admission),joint=str(joint),
                           inputs=dict(path=str(inputs),sha256=sha(inputs)),upstreams=upstream)
                    time.sleep(3)
            if child.returncode:
                status('admission_system_error_preserved_no_retry',returncode=child.returncode,
                       admission=str(admission),joint=str(joint),upstreams=upstream);return 1
            summary=read(admission/'summary.json')
            scans.append(dict(admission=str(admission),summary_sha256=sha(admission/'summary.json'),
                joint=str(joint),frozen_captures=summary['frozen_singleframes'],input_fingerprint=decision['fingerprint'],finished=time.time()))
            last_fingerprint=decision['fingerprint'];needs_more=summary['next_capacity_batch_needed']>0
            if summary['frozen_singleframes']:
                owned.append(joint/'queue.json')
                if active<capacity:launch_joint(joint/'queue.json',1)
            status('new_capture_queue_frozen',upstreams=upstream,production=production_state(fresh))
            continue
        production=production_state(fresh)
        upstream=upstream_state(fresh)
        if upstream and not any(x['live'] for x in upstream):
            incomplete=[x for x in upstream if not (str(x['state']).startswith('completed') or x['state']=='submitted_large_generation_batches_and_binding')]
            if incomplete:
                status('upstream_terminal_incomplete_preserved',upstreams=upstream,production=production);return 2
            if production.get('pending',0)==0:
                status('completed_automatic_followup_pending_final_scope_audit',upstreams=upstream,production=production);return 0
        status('waiting_terminal_asset_decisions_or_production',upstreams=upstream,production=production)
        time.sleep(15)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fresh',type=Path,required=True);p.add_argument('--native-root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--limit',type=int,default=512)
    p.add_argument('--maximum-active-joint-queues',type=int,default=2)
    p.add_argument('--resume-snapshot',type=Path,help='Immutable committed state from a quiescent predecessor')
    a=p.parse_args();assert a.limit>0 and a.maximum_active_joint_queues>0
    raise SystemExit(run(a.fresh.resolve(),a.native_root.resolve(),a.output.resolve(),a.limit,a.maximum_active_joint_queues,
                         a.resume_snapshot.resolve() if a.resume_snapshot else None))
