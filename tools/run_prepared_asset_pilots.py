"""One sequential representative-review scene worker per physical GPU."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(data,indent=2)+'\n');temporary.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--queue',type=Path,required=True);p.add_argument('--gpu',type=int,required=True)
    a=p.parse_args();assert a.gpu in range(8)
    queue=read(a.queue);root=a.queue.resolve().parent;worker=root/'workers'/str(a.gpu);worker.mkdir(parents=True,exist_ok=True)
    renderer=queue.get('renderer', 'render_object_subsets_v8.py')
    if renderer not in {'render_object_subsets_v8.py', 'render_object_subsets_v9.py'}:
        raise ValueError('Unsupported representative renderer')
    lease=(worker/'.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    jobs=[job for job in queue['jobs'] if job['gpu']==a.gpu]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',
             PYTHONPATH=str(REPO/'experiments/full_frame_20261124/source')+':'+str(REPO),
             TORCH_EXTENSIONS_DIR=str(REPO/'cache/torch_extensions'),MAX_JOBS='2',NUMPY_MADVISE_HUGEPAGE='0')
    env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env['PATH']
    outcomes=[]
    def status(state,**extra):
        write(worker/'status.json',dict(pid=os.getpid(),gpu=a.gpu,state=state,updated=time.time(),jobs=len(jobs),outcomes=outcomes,**extra))
    for job in jobs:
        folder=Path(job['manifest']).parent;receipt=folder/'pilot_receipt.json'
        if receipt.exists() and read(receipt)['state']=='finished':
            outcomes.append(read(receipt));continue
        command=[sys.executable,str(REPO/'tools'/renderer),'--manifest',job['manifest'],
            '--output',str(folder/'pilot'),'--source',str(REPO/'experiments/full_frame_20261124/source'),
            '--hasim','/mnt/ojc/workplace1/Hasim_trajectory_assets','--seed','20261125',
            '--additional-subsets','0','--minimum-free-gib',str(queue['minimum_free_gib']),'--local-edit-envelope']
        if 'temporal_max_gap_us' in queue:
            if renderer!='render_object_subsets_v9.py':raise ValueError('Explicit capture gap requires renderer v9')
            command+=['--temporal-max-gap-us',str(queue['temporal_max_gap_us'])]
        while True:
            free_disk=shutil.disk_usage(root).free/2**30
            free_gpu=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            if free_disk<queue['minimum_free_gib'] or free_gpu<queue['minimum_free_gpu_mib']:
                status('waiting_capacity',scene=job['scene'],free_disk_gib=free_disk,free_gpu_mib=free_gpu)
                time.sleep(15);continue
            log_path=folder/'pilot.log'
            with log_path.open('ab') as log:
                offset=log.tell()
                child=subprocess.Popen(command,cwd=REPO,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                status('rendering',scene=job['scene'],child_pid=child.pid,command=command)
                code=child.wait()
            with log_path.open('rb') as log:
                log.seek(max(offset,log_path.stat().st_size-8192));tail=log.read().decode(errors='replace')
            if code and 'Disk reserve reached; safe to resume' in tail:
                status('waiting_disk_resume',scene=job['scene']);time.sleep(15);continue
            break
        render_status=read(folder/'pilot/status.json') if (folder/'pilot/status.json').exists() else {}
        outcome=dict(scene=job['scene'],gpu=a.gpu,returncode=code,render_status=render_status,
                     requested_assets=job['requested_assets'],candidate_groups=len(list((folder/'pilot/groups').glob('*/audit.json'))),
                     skipped_combinations=len(list((folder/'pilot/groups').glob('*/signal.json'))),
                     state='finished' if code==0 and render_status.get('state')=='finished_candidates' else 'needs_attention')
        if outcome['candidate_groups'] and queue.get('build_review_panels', True):
            status('building_review_panels',scene=job['scene'])
            with (folder/'review.log').open('a') as log:
                review_code=subprocess.call([sys.executable,str(REPO/'tools/review_continuation_scene.py'),'--scene',str(folder),'--stage','pilot'],cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
            outcome['review_returncode']=review_code
            if review_code:outcome['state']='needs_attention'
        elif outcome['candidate_groups']:
            outcome['visual_review_state']='not_required_per_clip_save_completed_output'
        write(receipt,outcome);outcomes.append(outcome);status('scene_finished',scene=job['scene'])
    status('finished',training_quality_certified=False)


if __name__=='__main__':
    main()
