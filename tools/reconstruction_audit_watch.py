"""Audit retained first-wave trainers after completion, without restarting them."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    a=parser.parse_args();root=a.root.resolve()
    lock=(root/'.legacy_audit.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=json.loads((root/'legacy_audit_manifest.json').read_text())
    for name,digest in plan['file_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen audit input changed: '+name)
    path=root/'legacy_audit_status.json'
    state=json.loads(path.read_text()) if path.exists() else dict(jobs={})
    state.update(pid=os.getpid(),status='running',quality_approved=False)
    for scene in plan['scenes']:
        row=state['jobs'].setdefault(scene,dict(status='waiting_for_training'))
        if row['status']=='auditing':row['status']='waiting_for_training'
    while True:
        source=json.loads((root/'queue_status.json').read_text())
        for scene in plan['scenes']:
            row=state['jobs'][scene]
            if row['status']!='waiting_for_training':continue
            training=source['jobs'][scene]
            if training['status']=='failed':
                row.update(status='held_training_failed');continue
            if training['status']!='trained_pending_audit':continue
            gpu=training['attempts'][-1]['gpu']
            try:
                result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free',
                                       '--format=csv,noheader,nounits'],check=True,capture_output=True,text=True)
                available={int(i):int(m) for i,m in (line.split(',') for line in result.stdout.splitlines())}
            except (OSError,subprocess.SubprocessError):continue
            if available.get(gpu,0)<plan['minimum_free_gpu_mib']:continue
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MAX_JOBS='2',
                NUMPY_MADVISE_HUGEPAGE='0',TORCH_EXTENSIONS_DIR=str(root/'torch_extensions'),MPLCONFIGDIR=str(root/'mpl_cache'))
            env['PATH']=str(Path(plan['python']).parent)+':'+env.get('PATH','')
            command=[plan['python'],'-B',str(root/'code/audit_reconstruction.py'),
                     '--run',str(root/'models'/scene/'splatad/reconstruction'),
                     '--raw',str(root/'scenes'/scene/'data'),'--source',str(root/'source'),
                     '--prepared',str(root/'scenes'/scene/'prepared.json'),'--hasim',plan['hasim'],
                     '--output',str(root/'scenes'/scene/'quality')]
            row.update(status='auditing',gpu=gpu,started=time.time(),command=command)
            write(path,state)
            with (root/'logs'/(scene+'_audit.log')).open('a') as log:
                process=subprocess.Popen(command,env=env,cwd=root,stdin=subprocess.DEVNULL,
                                         stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
                row['pid']=process.pid;write(path,state);code=process.wait()
            report=root/'scenes'/scene/'quality/summary.json'
            row.update(status='needs_visual_and_per_asset_review' if code==0 and report.exists() else 'audit_failed',
                       finished=time.time(),exit_code=code,report=str(report))
        done=all(x['status'] not in ('waiting_for_training','auditing') for x in state['jobs'].values())
        state.update(updated=time.time(),status='finished_pending_review' if done else 'running')
        write(path,state)
        if done:return
        time.sleep(20)


if __name__=='__main__':main()
