"""Launch two separate, source-bound static-actor reconstruction pilot versions.

Uses the unchanged training entrypoint and snapshot. Never resumes an old actor
registry or edits the active 84-scene queue. Idempotent receipt prevents duplicates.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--gpus',type=int,nargs=2,required=True)
    a=p.parse_args();root=a.pilot.resolve();run=a.run.resolve()
    lock=(root/'.registration_launch.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipt=root/'registration_launch.json'
    if receipt.exists():
        print(receipt.read_text());return
    plans=json.loads((root/'registration_plan.json').read_text())
    if len(plans)!=2 or len(set(a.gpus))!=2:
        raise ValueError('Expected two distinct pilot slots')
    free=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    free={int(i):int(m) for i,m in (x.split(',') for x in free.splitlines())}
    if any(free[g]<26000 for g in a.gpus):
        raise RuntimeError('Insufficient shared GPU headroom')
    if shutil.disk_usage(root).free < 13*1024**3:
        raise RuntimeError('Preserve 5 GiB base plus two checkpoint budgets')
    python=json.loads((run/'queue_manifest.json').read_text())['python']
    jobs=[]
    # Write intent before launching, so even partial launch is not retried blindly.
    state=dict(status='launching',created=time.time(),jobs=jobs,
               original_queue_sha256=sha(run/'queue_manifest.json'),
               purpose='Static actor ownership pilot; separate fresh models, not replacements for in-flight models.')
    receipt.write_text(json.dumps(state,indent=2)+'\n')
    for plan,gpu in zip(plans,a.gpus):
        prepared=Path(plan['prepared']);record=json.loads(prepared.read_text())
        if sha(prepared)!=plan['prepared_sha256']:
            raise ValueError('Registration changed')
        parent=record['supplement_registry']
        if sha(Path(parent['parent_prepared']))!=parent['parent_sha256']:
            raise ValueError('Parent registry changed')
        model=root/'registration_models'/record['scene']
        if model.exists():
            raise ValueError('Refusing to overwrite or resume a prior pilot')
        log=root/'registration_v2'/record['scene']/'training.log'
        command=[python,'-u','-B',str(run/'code/train_reconstruction.py'),
            '--prepared',str(prepared),'--source',str(run/'source'),
            '--output',str(root/'registration_models'),'--iterations','30001',
            '--setup-lock',str(run/'.setup.lock'),'--setup-slots','3',
            '--runtime-status',str(prepared.parent/'runtime_status.json'),
            '--disable-thp','--audit-script',str(run/'code/audit_reconstruction.py'),
            '--hasim','/mnt/ojc/workplace1/Hasim_trajectory_assets']
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',
            MAX_JOBS='2',NUMPY_MADVISE_HUGEPAGE='0',
            TORCH_EXTENSIONS_DIR=str(run/'torch_extensions'),MPLCONFIGDIR=str(run/'mpl_cache'),
            PATH=str(Path(python).parent)+':'+os.environ['PATH'])
        with log.open('ab') as stream:
            proc=subprocess.Popen(command,cwd=run,env=env,stdin=subprocess.DEVNULL,
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        jobs.append(dict(scene=record['scene'],gpu=gpu,pid=proc.pid,command=command,
            log=str(log),prepared_sha256=sha(prepared),status='launched',launched=time.time()))
        receipt.write_text(json.dumps(state,indent=2)+'\n')
    state['status']='launched'
    receipt.write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(state,indent=2))


if __name__=='__main__':main()
