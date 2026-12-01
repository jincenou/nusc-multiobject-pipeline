"""Adopt a single-worker queue only while its completed render waits for append.

The handoff process holds the exact append lock throughout, so the stopped
waiter cannot enter publication. Active rendering, preparation, auditing and
publication are ineligible. Completed render files are untouched.
"""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha
from tools.run_rigid_dataset_pipeline import process_identity,validate_queue
from tools.resume_waiting_shared_gpu_queues import children
from tools.save_completed_rigid_clip import completed_render


def append_lock_rows(lock_path,pid,lock_text):
    stat=Path(lock_path).stat()
    device_inode=(os.major(stat.st_dev),os.minor(stat.st_dev),stat.st_ino)
    waiting=[];holding=[]
    for line in lock_text.splitlines():
        fields=line.split();blocked=len(fields)>1 and fields[1]=='->'
        fields=fields[2:] if blocked else fields[1:]
        if len(fields)<7 or fields[:3]!=['FLOCK','ADVISORY','WRITE']:continue
        major,minor,inode=fields[4].split(':')
        if int(fields[3])!=pid or (int(major,16),int(minor,16),int(inode))!=device_inode:continue
        (waiting if blocked else holding).append(line)
    return device_inode,waiting,holding


def append_wait_evidence(lock_path,pid,lock_text):
    device_inode,waiting,holding=append_lock_rows(lock_path,pid,lock_text)
    if len(waiting)!=1 or holding:
        raise ValueError('Process is not solely waiting for the exact append lock')
    return dict(path=str(lock_path),device_inode=list(device_inode),kernel_wait=waiting[0])


def append_owner_evidence(lock_path,pid,lock_text):
    device_inode,waiting,holding=append_lock_rows(lock_path,pid,lock_text)
    if len(holding)!=1 or waiting:raise ValueError('Handoff process does not own the exact append lock')
    return dict(path=str(lock_path),device_inode=list(device_inode),kernel_owner=holding[0],pid=pid)


def waiting_snapshot(folder,pid,lock_text=None,gate_owner_pid=None,require_wait=True):
    queue=read(folder/'queue.json');active=[];saved=[]
    state=read(folder/'pipeline/status.json')
    workers=[read(p) for p in (folder/'pipeline').glob('gpu*.json')]
    if state['state']!='running' or len(workers)!=1 or workers[0]['state']!='running':
        raise ValueError('Only one active queue worker may be adopted')
    for job in queue['jobs']:
        output=Path(job['output']);status=output/'pipeline_status.json'
        if not status.exists():continue
        value=read(status)
        if value['state'] in ['saved','saved_reused','deferred']:
            receipt=output/'save_receipt.json'
            if receipt.exists():saved.append(dict(path=str(receipt),sha256=sha(receipt)))
            continue
        if value['state']!='saving':raise ValueError('An active prepare/render/batch stage must finish')
        if (output/'save_receipt.json').exists():raise ValueError('Save has already committed')
        active.append(dict(job=job,status=value))
    if len(active)!=1:raise ValueError('Expected exactly one completed render awaiting save')
    if children(pid):raise ValueError('A child stage is still active')
    locks=Path('/proc/locks').read_text() if lock_text is None else lock_text
    lock_path=Path(queue['dataset'])/'.append.lock'
    gate=append_owner_evidence(lock_path,gate_owner_pid,locks) if gate_owner_pid is not None else None
    if not require_wait and gate is None:raise ValueError('Stopped waiter requires an owned append gate')
    wait=append_wait_evidence(lock_path,pid,locks) if require_wait else None
    return dict(active=active[0],saved_receipts=saved,workers=workers,append_wait=wait,append_gate=gate)


def all_threads_stopped(pid):
    tasks=list(Path('/proc',str(pid),'task').glob('*/stat'))
    return bool(tasks) and all(p.read_text().rsplit(')',1)[1].split()[0] in ['T','t'] for p in tasks)


def render_finishing(folder):
    """Enter the append queue before the target's next save, after GPU work."""
    workers=list((folder/'pipeline').glob('gpu*.json'))
    if len(workers)!=1:return None
    for job in read(folder/'queue.json')['jobs']:
        output=Path(job['output']);status=output/'pipeline_status.json'
        if not status.exists() or read(status)['state']!='rendering':continue
        pilot=output/'pilot/status.json'
        if pilot.exists():
            value=read(pilot)
            if value.get('state')=='finished_candidates' and not value.get('counters',{}).get('failed'):
                return dict(output=str(output),pilot_status_sha256=sha(pilot))
    return None


def attempt(folder,workers=2):
    folder=Path(folder).resolve()
    with (folder/'.launch.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        launch=read(folder/'launch.json');parent=process_identity(launch['pid'])
        if not parent or parent['start_ticks']!=str(launch['start_ticks']) or parent['command']!=launch['command']:
            raise ValueError('Original controller identity is no longer live')
        before=waiting_snapshot(folder,parent['pid'],gate_owner_pid=os.getpid())
        validate_queue(read(folder/'queue.json'))
        stopped=False;terminated=False
        try:
            if process_identity(parent['pid'])!=parent:raise ValueError('Controller identity changed')
            os.kill(parent['pid'],signal.SIGSTOP);stopped=True
            for _ in range(100):
                if all_threads_stopped(parent['pid']):break
                time.sleep(.01)
            if not all_threads_stopped(parent['pid']):raise ValueError('Not all controller threads have stopped')
            # SIGSTOP can remove a blocked flock request. Our continuously held
            # append lock proves the waiter never entered the save critical
            # section, even after that kernel wait record disappears.
            snapshot=waiting_snapshot(folder,parent['pid'],gate_owner_pid=os.getpid(),require_wait=False)
            output=Path(snapshot['active']['job']['output'])
            # No member reduction or failed render may be adopted as successful.
            completed=completed_render(output)
            preserved=[output/'manifest.json',output/'pilot_receipt.json',*completed['paths']]
            marker=output/'pipeline_render_process.json'
            if marker.exists():preserved.append(marker)
            history=folder/'publication_wait_handoff01';number=1
            while history.exists():number+=1;history=folder/f'publication_wait_handoff{number:02d}'
            history.mkdir()
            proof=dict(created=time.time(),state='kernel_verified_wait_before_any_save_work',
                previous_identity=parent,queue_sha256=sha(folder/'queue.json'),waiting_snapshot=snapshot,
                before_stop_waiting_snapshot=before,
                all_threads_stopped=True,no_child_stage=True,active_capture_output=str(output),
                preserved_render_evidence=[dict(path=str(p),sha256=sha(p)) for p in preserved],
                no_render_or_generation_restart=True,maximum_workers=workers,render_batch_size=10)
            write(history/'proof.json',proof)
            os.kill(parent['pid'],signal.SIGTERM);os.kill(parent['pid'],signal.SIGCONT)
            for _ in range(100):
                if process_identity(parent['pid']) is None:break
                time.sleep(.1)
            if process_identity(parent['pid']) is not None:raise RuntimeError('Old controller has not exited')
            terminated=True
            (folder/'launch.json').rename(history/'launch.json')
            (folder/'pipeline').rename(history/'pipeline')
            command=[sys.executable,'-B',str(ROOT/'tools/run_rigid_dataset_pipeline.py'),'--queue',str(folder/'queue.json'),
                '--shared-gpus',*map(str,range(8)),'--maximum-workers',str(workers),
                '--minimum-free-gpu-mib','6144','--render-batch-size','10','--batch-save']
            env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT/'tools'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
            with (folder/'controller_shared.log').open('ab') as log:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            identity=process_identity(child.pid)
            if identity is None:raise RuntimeError('Replacement controller did not stay live')
            write(folder/'launch.json',dict(launch,pid=child.pid,start_ticks=identity['start_ticks'],command=command,
                started=time.time(),gpus=list(range(8)),maximum_workers=workers,minimum_free_gpu_mib=6144,
                shared_with_other_tasks=True,publication_wait_handoff=str(history)))
            proof.update(state='adopted_completed_render_and_original_queue',new_identity=identity,finished=time.time())
            write(history/'proof.json',proof)
            return proof
        finally:
            if stopped and not terminated and process_identity(parent['pid'])==parent:
                os.kill(parent['pid'],signal.SIGCONT)


def run(folder,output,seconds):
    output.mkdir(parents=True,exist_ok=False)
    original=read(folder/'launch.json');deadline=time.monotonic()+seconds
    write(output/'status.json',dict(state='observing_original_controller',pid=os.getpid(),original=original,updated=time.time()))
    gate_path=Path(read(folder/'queue.json')['dataset'])/'.append.lock'
    with gate_path.open('a') as gate:
        gate_started=None
        while time.monotonic()<deadline:
            launch=read(folder/'launch.json');identity=process_identity(launch['pid'])
            if launch!=original or identity is None:
                write(output/'status.json',dict(state='finished_without_handoff_original_controller_changed_or_ended',updated=time.time()))
                return 0
            if gate_started is None:
                ready=render_finishing(folder)
                if ready is None:
                    write(output/'status.json',dict(state='waiting_for_target_render_completion',pid=os.getpid(),
                        observed_identity=identity,updated=time.time()))
                    time.sleep(.1);continue
                # Join the kernel's wait queue: nonblocking probes can starve
                # indefinitely behind the existing continuous publishers.
                write(output/'status.json',dict(state='waiting_for_append_gate',pid=os.getpid(),
                    observed_identity=identity,render_finishing=ready,updated=time.time()))
                def expired(signum,frame):raise TimeoutError('Append gate observation deadline')
                previous_handler=signal.signal(signal.SIGALRM,expired)
                signal.setitimer(signal.ITIMER_REAL,max(.001,deadline-time.monotonic()))
                try:fcntl.flock(gate,fcntl.LOCK_EX)
                except TimeoutError:break
                finally:
                    signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous_handler)
                gate_started=time.monotonic()
            # One bounded reservation per invocation. GPU work continues; do
            # not repeatedly stall publication if no boundary appears.
            if time.monotonic()-gate_started>45:break
            try:result=attempt(folder)
            except (ValueError,BlockingIOError,AssertionError) as error:
                write(output/'status.json',dict(state='waiting_verified_append_lock_boundary',pid=os.getpid(),
                      observed_identity=identity,reason=str(error),append_gate_held=True,updated=time.time()))
                time.sleep(.5)
            else:
                write(output/'status.json',dict(state='completed_handoff',pid=os.getpid(),proof=result,updated=time.time()))
                print(result['state'],result['new_identity']['pid'],flush=True);return 0
    write(output/'status.json',dict(state='observation_finished_without_handoff',pid=os.getpid(),updated=time.time()))
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queue-directory',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--observation-seconds',type=int,default=600)
    a=p.parse_args();raise SystemExit(run(a.queue_directory.resolve(),a.output.resolve(),a.observation_seconds))
