"""Move only verified, pre-render waiting controllers onto shared GPU scheduling."""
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


def children(pid):
    result=[]
    for task in Path('/proc',str(pid),'task').glob('*/children'):
        result.extend(int(x) for x in task.read_text().split())
    return set(result)


def verify_waiting_states(folder,waiting_folders):
    """No child process alone does not prove idleness: saving runs in the parent."""
    waiting_folders={Path(p).resolve() for p in waiting_folders}
    active=[]
    for job in read(folder/'queue.json')['jobs']:
        path=Path(job['output'])/'pipeline_status.json'
        if not path.exists():continue
        state=read(path)['state']
        if state in ['saved','saved_reused','deferred']:continue
        assert path.parent.resolve() in waiting_folders and state=='rendering', 'Active preparation, rendering or CPU saving must finish'
        active.append(str(path.parent))
    workers=[read(p) for p in (folder/'pipeline').glob('gpu*.json')]
    assert workers, 'Missing controller worker evidence'
    if not waiting_folders:
        assert any(w['state']=='waiting_shared_capacity' for w in workers), 'Controller is not waiting for capacity'
        assert all(w['state'] in ['waiting_shared_capacity','finished'] for w in workers), 'A controller worker is active'
    else:
        assert len(active)==len(waiting_folders), 'Waiting renderer and parent job state disagree'
        # Shared controllers identify the active spec; reject another running
        # worker even if it has just finished a job and has no child yet.
        spec_folders={j['spec']:Path(j['output']).resolve() for j in read(folder/'queue.json')['jobs']}
        for worker in workers:
            if worker['state'] in ['waiting_shared_capacity','finished']:continue
            if 'worker_slot' in worker:
                assert spec_folders.get(worker.get('spec')) in waiting_folders, 'Another shared worker is active'
    return dict(active_waiting_jobs=active,workers=workers)


def resume(folder,workers,render_batch_size=None):
    folder=folder.resolve()
    guard=(folder/'.launch.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    history=folder/'shared_gpu_resume01'
    number=1
    while history.exists():
        number+=1;history=folder/f'shared_gpu_resume{number:02d}'
    launch=read(folder/'launch.json');parent=process_identity(launch['pid'])
    assert parent and parent['start_ticks']==str(launch['start_ticks'])
    assert parent['command']==launch['command']
    validate_queue(read(folder/'queue.json'))
    waiting=[]
    for marker in folder.glob('*/pipeline_render_process.json'):
        r=read(marker)
        if r.get('returncode') is not None:continue
        identity=process_identity(r['pid'])
        if identity is None:continue
        assert identity==r['identity']
        statuses=[p for p in marker.parent.glob('workers/*/status.json') if read(p).get('pid')==r['pid']]
        assert len(statuses)==1 and read(statuses[0])['state']=='waiting_capacity'
        assert not children(r['pid']), 'An actual GPU renderer has already started'
        assert not (marker.parent/'pilot_receipt.json').exists()
        waiting.append((marker,r,statuses[0]))
    assert children(parent['pid'])=={r['pid'] for _,r,_ in waiting}, 'Unexpected active stage'
    verify_waiting_states(folder,[marker.parent for marker,r,status in waiting])
    stopped=[]
    try:
        for identity in [parent]+[r['identity'] for _,r,_ in waiting]:
            assert process_identity(identity['pid'])==identity
            os.kill(identity['pid'],signal.SIGSTOP);stopped.append(identity)
        for marker,r,status in waiting:
            assert read(status)['state']=='waiting_capacity' and not children(r['pid'])
        assert children(parent['pid'])=={r['pid'] for _,r,_ in waiting}
        states=verify_waiting_states(folder,[marker.parent for marker,r,status in waiting])
        history.mkdir()
        write(history/'proof.json',dict(reason='User authorizes all eight GPUs concurrently with other tasks',
            stopped_identities=stopped,waiting_workers=[read(s) for _,_,s in waiting],
            queue_sha256=sha(folder/'queue.json'),no_renderer_started=True,
            completed_outputs_preserved=True,parent_waiting_proof=states,minimum_free_gpu_mib=6144,created=time.time()))
        for identity in stopped:
            os.kill(identity['pid'],signal.SIGTERM)
            os.kill(identity['pid'],signal.SIGCONT)
        for _ in range(100):
            if all(process_identity(i['pid']) is None for i in stopped):break
            time.sleep(.1)
        assert all(process_identity(i['pid']) is None for i in stopped), 'Old controller still live'
    except BaseException:
        for identity in stopped:
            if process_identity(identity['pid'])==identity:os.kill(identity['pid'],signal.SIGCONT)
        raise
    for marker,r,status in waiting:
        dest=history/marker.parent.name;dest.mkdir()
        marker.rename(dest/marker.name)
        write(dest/'worker_status.json',read(status))
    (folder/'launch.json').rename(history/'launch.json')
    (folder/'pipeline').rename(history/'pipeline')
    command=[sys.executable,'-B',str(ROOT/'tools/run_rigid_dataset_pipeline.py'),'--queue',str(folder/'queue.json'),
             '--shared-gpus',*map(str,range(8)),'--maximum-workers',str(workers),'--minimum-free-gpu-mib','6144']
    if render_batch_size is not None:command+=['--render-batch-size',str(render_batch_size)]
    env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT/'tools'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
    with (folder/'controller_shared.log').open('ab') as log:
        child=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    identity=process_identity(child.pid);assert identity
    write(folder/'launch.json',dict(launch,pid=child.pid,start_ticks=identity['start_ticks'],started=time.time(),
        command=command,gpus=list(range(8)),maximum_workers=workers,minimum_free_gpu_mib=6144,
        shared_with_other_tasks=True,resumed_waiting_only=str(history)))
    print(folder.name,child.pid,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--queue-directory',type=Path,required=True)
    p.add_argument('--workers',type=int,default=1);p.add_argument('--render-batch-size',type=int)
    a=p.parse_args();resume(a.queue_directory,a.workers,a.render_batch_size)
