"""Consume immutable fresh batches once, when shared GPU and disk capacity permit."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read, write, sha
from tools.capacity_generation_adoption import validate_adoption, wait_for_adopted_guard


def run(queue_path):
    queue = read(queue_path)
    work = queue_path.parent
    lock = (work/'.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (work/'status.json').exists(), 'Existing attempt: inspect its process and receipts; no automatic restart'
    outcomes = []
    def state(value, **extra):
        write(work/'status.json',dict(state=value,pid=os.getpid(),updated=time.time(),
                                    queue_sha256=sha(queue_path),outcomes=outcomes,**extra))
    def memory():
        raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
        return {int(i):int(v) for i,v in (line.split(',') for line in raw.splitlines())}
    for entry in queue['batches']:
        batch = Path(entry['batch'])
        assert sha(batch/'asset_routes.json') == entry['routes_sha256']
        adoption = validate_adoption(entry, batch, queue['gpus']) if entry.get('adopt_guard') else None
        if not adoption:
            assert not (batch/'launch.json').exists() and not (batch/'guard_status.json').exists(), 'Existing generation must not be resubmitted'
        # Reserve room for the already queued joint renders as well as this batch.
        required = queue['minimum_free_gib'] + queue['stop_margin_gib'] + queue['production_reserve_gib'] + entry['objects']*queue['estimated_batch_gib_per_object']
        leases = []
        while not leases:
            free = shutil.disk_usage(work).free/2**30
            available = memory()
            if free >= required or adoption:
                for gpu in queue['gpus']:
                    if not adoption and available.get(gpu,0) < queue['minimum_free_gpu_mib']:
                        continue
                    handle = (Path(queue['gpu_leases'])/f'{gpu}.lock').open('a')
                    try:
                        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        handle.close()
                        continue
                    leases.append((gpu,handle))
                    if len(leases) >= queue['maximum_parallel_gpus']:
                        break
            if not leases:
                state('waiting_capacity',next_batch=str(batch),free_gib=free,required_gib=required,free_gpu_mib=available)
                time.sleep(15)
        gpus = [g for g,h in leases]
        env = dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT/'tools'),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
                   CUDA_VISIBLE_DEVICES=str(gpus[0]))
        def stage(name,command,record_launch=False):
            with (batch/(name+'.queue.log')).open('ab') as log:
                child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                start=Path('/proc',str(child.pid),'stat').read_text().rsplit(')',1)[1].split()[19]
                if record_launch:
                    write(batch/'launch.json',dict(pid=child.pid,start_ticks=start,started=time.time(),command=command,
                          objects=entry['objects'],gpus=gpus,lease_owner_pid=os.getpid(),minimum_free_gib=queue['minimum_free_gib']))
                while child.poll() is None:
                    free=shutil.disk_usage(work).free/2**30
                    state(name,batch=str(batch),child_pid=child.pid,child_start_ticks=start,gpus=gpus,free_gib=free)
                    # The generation guard owns separate worker process groups
                    # and must remain alive long enough to stop those workers.
                    if free < queue['minimum_free_gib']+queue['stop_margin_gib'] and not record_launch:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=10)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                        return 75
                    time.sleep(3)
            return child.returncode
        try:
            py=sys.executable
            commands=[('generation_and_previews',[py,'-B',str(ROOT/'tools/run_guarded_supplement.py'),
                       '--batch',str(batch),'--gpus',*map(str,gpus),'--gt-source-only','--fresh-cohort',queue['cohort']],True),
                      ('automatic_geometry_scoring',[py,'-B',str(ROOT/'tools/score_generated_geometry_batch.py'),
                       '--batch',str(batch),'--output',str(batch/'automatic_geometry_scores'),
                       '--research-report',queue['research_report'],'--device','cuda','--batch-size','16'],False),
                      ('automatic_geometry_decisions',[py,'-B',str(ROOT/'tools/write_automatic_geometry_reviews.py'),
                       '--batch',str(batch),'--scores',str(batch/'automatic_geometry_scores/scores.json')],False),
                      ('packaging_automatic_passes',[queue['packaging_python'],'-B',str(ROOT/'tools/package_reviewed_supplement.py'),
                       '--batch',str(batch),'--scope-manifest',queue['scope_manifest']],False)]
            code=0
            for name,command,record in commands:
                # The generation driver controls its own physical GPU mapping.
                if name=='generation_and_previews':env.pop('CUDA_VISIBLE_DEVICES',None)
                else:env['CUDA_VISIBLE_DEVICES']=str(gpus[0])
                if name=='generation_and_previews' and adoption:
                    code=wait_for_adopted_guard(batch,adoption,state)
                else:
                    code=stage(name,command,record)
                if code:break
            outcome=dict(batch=str(batch),state='completed_generation_geometry_packaging' if code==0 else 'deferred_no_automatic_retry',
                         returncode=code,last_stage=name,objects=entry['objects'],
                         packaged=len(list((batch/'vehicle_packages').glob('*/asset.json'))),finished=time.time())
            write(batch/'capacity_queue_outcome.json',outcome)
            outcomes.append(outcome)
            if code==75:
                state('stopped_disk_reserve');return 75
        finally:
            for gpu,handle in leases:
                fcntl.flock(handle,fcntl.LOCK_UN);handle.close()
    state('completed_batches_pending_binding_and_joint_output')
    return 0


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--queue',type=Path,required=True)
    a=p.parse_args();raise SystemExit(run(a.queue.resolve()))
