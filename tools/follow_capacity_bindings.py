"""Bind each newly packaged capacity batch once, while other GPU stages continue."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha


def alive(launch):
    try:
        fields=Path('/proc',str(launch['pid']),'stat').read_text().rsplit(')',1)[1].split()
        return fields[0]!='Z' and fields[19]==launch['start_ticks']
    except (FileNotFoundError,ProcessLookupError):return False


def run(queue_path,native,output):
    output.mkdir(parents=True,exist_ok=True)
    lock=(output/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (output/'status.json').exists(),'Inspect the existing followup; do not restart blindly'
    queue=read(queue_path);upstream=read(queue_path.parent/'launch.json');outcomes=[];done=set()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(ROOT)+':'+str(ROOT/'tools'),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='2')
    def state(value,**extra):write(output/'status.json',dict(state=value,pid=os.getpid(),updated=time.time(),outcomes=outcomes,
        queue=dict(path=str(queue_path),sha256=sha(queue_path)),native_readiness=dict(path=str(native/'native_readiness.json'),sha256=sha(native/'native_readiness.json')),**extra))
    while len(done)<len(queue['batches']):
        changed=False
        for entry in queue['batches']:
            batch=Path(entry['batch'])
            if str(batch) in done:continue
            receipt=batch/'capacity_queue_outcome.json'
            if not receipt.exists():continue
            result=read(receipt)
            if result['state']!='completed_generation_geometry_packaging':
                outcomes.append(dict(batch=str(batch),state='upstream_deferred_no_retry',evidence=dict(path=str(receipt),sha256=sha(receipt))));done.add(str(batch));changed=True;continue
            binding=batch/'bindings'
            if (binding/'launch.json').exists():
                launch=read(binding/'launch.json')
                if alive(launch):continue
                if (binding/'status.json').exists() and read(binding/'status.json').get('state')=='completed':
                    status=read(binding/'status.json');outcomes.append(dict(batch=str(batch),state='existing_binding_completed',bound=status['bound'],native_missing=status['native_missing']))
                else:outcomes.append(dict(batch=str(batch),state='existing_attempt_incomplete_no_automatic_retry'))
                done.add(str(batch));changed=True;continue
            binding.mkdir(exist_ok=True)
            # Record the plan and launch under the same lock used by direct launchers.
            with (binding/'.launch.lock').open('a') as lease:
                fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
                assert not (binding/'launch.json').exists() and not (binding/'status.json').exists()
                plan=binding/'binding_plan.json'
                if not plan.exists():
                    cmd=[sys.executable,'-B',str(ROOT/'tools/bind_fresh_asset_batch.py'),'--batch',str(batch),
                         '--captures',str(native/'captures.json'),'--readiness',str(native/'native_readiness.json'),'--output',str(binding)]
                    state('planning_binding',batch=str(batch))
                    with (binding/'planning.log').open('ab') as log:code=subprocess.call(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    if code:
                        outcomes.append(dict(batch=str(batch),state='planning_failed_no_retry',returncode=code));done.add(str(batch));changed=True;continue
                cmd=[sys.executable,'-B',str(ROOT/'tools/bind_fresh_asset_batch.py'),'--execute-plan',str(plan),'--output',str(binding)]
                with (binding/'controller.log').open('ab') as log:
                    child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    fields=Path('/proc',str(child.pid),'stat').read_text().rsplit(')',1)[1].split()
                    write(binding/'launch.json',dict(pid=child.pid,start_ticks=fields[19],started=time.time(),command=cmd,
                        parent_controller=os.getpid(),generation_not_repeated=True,objects=read(plan)['counts']['native_supported']))
                    while child.poll() is None:
                        state('binding',batch=str(batch),child_pid=child.pid);time.sleep(3)
                status=read(binding/'status.json') if (binding/'status.json').exists() else {}
                outcomes.append(dict(batch=str(batch),state='bound' if child.returncode==0 else 'binding_failed_no_retry',
                    returncode=child.returncode,bound=status.get('bound',0),native_missing=status.get('native_missing'),
                    evidence=dict(path=str(binding/'status.json'),sha256=sha(binding/'status.json')) if status else None))
                done.add(str(batch));changed=True
        if len(done)==len(queue['batches']):break
        if not alive(upstream):
            state('upstream_terminal_remaining_unstarted',remaining=[r['batch'] for r in queue['batches'] if r['batch'] not in done]);return
        state('waiting_new_packaged_batches',upstream_pid=upstream['pid'],completed_batches=len(done))
        if not changed:time.sleep(15)
    state('completed_binding_followup')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--queue',type=Path,required=True);p.add_argument('--native-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();run(a.queue.resolve(),a.native_root.resolve(),a.output.resolve())
