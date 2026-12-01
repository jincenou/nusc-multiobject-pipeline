"""Replace only a quiescent admission scheduler; leave all GPU jobs running."""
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
from tools.run_rigid_dataset_pipeline import process_identity
from tools.follow_capture_admission import continuation_state


def assert_quiescent(state,children):
    if state['state'] not in ['waiting_terminal_asset_decisions_or_production','new_capture_queue_frozen','waiting_disk_for_new_intake']:
        raise ValueError('Admission scheduler is still writing; preserve it and wait')
    for child in children:
        if str(ROOT/'tools/run_rigid_dataset_pipeline.py') not in child['command']:
            raise ValueError('A non-render child is active; no scheduler handoff')


def child_identities(pid):
    ids=set()
    for path in Path('/proc',str(pid),'task').glob('*/children'):
        ids.update(map(int,path.read_text().split()))
    return [identity for child in sorted(ids) if (identity:=process_identity(child)) is not None]


def handoff(fresh,previous,output,maximum_active):
    with (fresh/'.capture_dispatch_transition.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if output.exists():raise ValueError('Handoff output already exists; inspect its receipt')
        launch=read(previous/'launch.json');identity=process_identity(launch['pid'])
        if not identity or identity['start_ticks']!=str(launch['start_ticks']) or identity['command']!=launch['command']:
            raise ValueError('Original scheduler identity is not live')
        command=identity['command']
        if str(ROOT/'tools/follow_capture_admission.py') not in command:raise ValueError('Wrong scheduler executable')
        assert_quiescent(read(previous/'status.json'),child_identities(identity['pid']))
        stopped=False;terminated=False
        try:
            os.kill(identity['pid'],signal.SIGSTOP);stopped=True
            for _ in range(100):
                state=Path('/proc',str(identity['pid']),'stat').read_text().rsplit(')',1)[1].split()[0]
                if state in ['T','t']:break
                time.sleep(.01)
            else:raise RuntimeError('Scheduler did not stop at the inspection boundary')
            if process_identity(identity['pid'])!=identity:raise ValueError('Scheduler identity changed')
            snapshot=read(previous/'status.json');children=child_identities(identity['pid'])
            assert_quiescent(snapshot,children)
            output.mkdir(parents=True)
            snapshot_path=output/'predecessor_status.json';write(snapshot_path,snapshot)
            write(output/'predecessor_launch.json',launch)
            continuation_state(fresh,snapshot_path)
            proof=dict(created=time.time(),original_scheduler=identity,untouched_children=children,
                predecessor_status=dict(path=str(snapshot_path),sha256=sha(snapshot_path)),
                signal_scope='Only the exact quiescent scheduler PID; no process-group signal',
                no_generation_or_render_restart=True,maximum_active_joint_queues=maximum_active)
            write(output/'handoff_proof.json',proof)
            os.kill(identity['pid'],signal.SIGTERM);os.kill(identity['pid'],signal.SIGCONT)
            for _ in range(100):
                if process_identity(identity['pid']) is None:break
                time.sleep(.05)
            else:raise RuntimeError('Original scheduler still live')
            terminated=True
        finally:
            if stopped and not terminated and process_identity(identity['pid'])==identity:
                os.kill(identity['pid'],signal.SIGCONT)
        native=command[command.index('--native-root')+1]
        limit=command[command.index('--limit')+1]
        new_command=[sys.executable,'-B',str(ROOT/'tools/follow_capture_admission.py'),
            '--fresh',str(fresh),'--native-root',native,'--output',str(output),'--limit',limit,
            '--maximum-active-joint-queues',str(maximum_active),'--resume-snapshot',str(snapshot_path)]
        env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT/'tools'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        with (output/'controller.log').open('ab') as log:
            child=subprocess.Popen(new_command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        new_identity=process_identity(child.pid)
        if new_identity is None:raise RuntimeError('New scheduler exited; inspect controller.log, never restart GPU jobs')
        receipt=dict(pid=child.pid,start_ticks=new_identity['start_ticks'],command=new_command,started=time.time(),
            predecessor=str(previous),handoff_proof=dict(path=str(output/'handoff_proof.json'),sha256=sha(output/'handoff_proof.json')),
            maximum_active_joint_queues=maximum_active,gpus=list(range(8)),shared_with_other_tasks=True)
        write(output/'launch.json',receipt)
        write(previous/'status.json',dict(snapshot,state='completed_scheduler_handoff',updated=time.time(),successor=str(output),
            unfinished_generation_and_render_jobs_preserved=True,goal_complete=False))
        return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['fresh','previous','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--maximum-active',type=int,default=8)
    a=p.parse_args();assert 1<=a.maximum_active<=8
    print(handoff(a.fresh.resolve(),a.previous.resolve(),a.output.resolve(),a.maximum_active))
