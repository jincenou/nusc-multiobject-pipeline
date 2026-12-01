"""Continue only untouched captures after a verified before-capture GPU wait.

Keep the original queue/specs/output paths, let its worker save its completed
prefix, then send only the never-attempted suffix through the normal pipeline.
"""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
from object_subsets import capture_signature
from tools.source_screening_state import read,write,sha
from tools.run_rigid_dataset_pipeline import process_identity,validate_queue


def context(scene, rows):
    value=dict(scene=scene,exposures=capture_signature(dict(rows=rows)))
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def untouched_suffix(ordered, completed, waiting_phase):
    if len(set(ordered))!=len(ordered) or not completed or len(completed)>=len(ordered):
        raise ValueError('Require a distinct capture list with a nonempty, incomplete prefix')
    count=len(completed)
    if set(ordered[:count])!=set(completed):
        raise ValueError('Completed outputs are not exactly the original prefix')
    if waiting_phase!='before_capture:'+ordered[count]:
        raise ValueError('Wait is not immediately before the first untouched capture')
    return ordered[count:]


def ref(p):return dict(path=str(p),sha256=sha(p))


def snapshot(queue_path,batch):
    config=read(queue_path);manifest=read(batch/'manifest.json')
    assert batch.is_relative_to(queue_path.parent/'render_batches')
    assert manifest['independent_capture_contracts'] is True
    ordered=[context(manifest['scene'],read(b['members'][0]['plan'])['rows']) for b in manifest['bundles']]
    wait=read(batch/'pilot/capacity_wait.json')
    assert wait['state']=='waiting_gpu_memory_before_unattempted_render'
    assert wait['minimum_free_gpu_mib']==4096 and wait['free_gpu_mib']<4096
    assert wait['updated']-wait['started']>=60 and time.time()-wait['updated']<10
    state=read(batch/'pilot/status.json')
    assert state['state']=='running' and state['counters']['failed']==0
    assert state['counters'].get('held_capture_visibility',0)==0
    complete={};files={}
    for folder in (batch/'pilot/groups').iterdir():
        assert folder.is_dir() and (folder/'audit.json').is_file(),'Partial capture output exists'
        audit=read(folder/'audit.json');key=context(audit['scene'],audit['views'])
        assert key not in complete and len(audit['views'])==6
        assert folder.name==hashlib.sha256(json.dumps(audit['recipe'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
        complete[key]=ref(folder/'audit.json');files[str(folder/'audit.json')]=sha(folder/'audit.json')
        for view in audit['views']:
            assert view['restoration_max_error']==0
            assert sorted(view['instance_tokens'])==sorted(audit['recipe']['members'])
            for item in view['files'].values():
                path=folder/item['path'];assert path.resolve().is_relative_to(folder.resolve())
                assert sha(path)==item['sha256'];files[str(path)]=item['sha256']
    pending=untouched_suffix(ordered,complete,wait['phase'])
    jobs={}
    for job in config['jobs']:
        folder=Path(job['output']);status=folder/'pipeline_status.json'
        if not status.exists() or read(status).get('shared_render_batch')!=str(batch):continue
        assert sha(job['spec'])==job['spec_sha256']
        spec=read(job['spec']);frames=spec['temporal_contract']['captures'];assert len(frames)==1
        key=context(frames[0]['scene'],frames[0]['exposures'])
        assert key not in jobs;jobs[key]=job
        if key in pending:
            assert read(status)['state']=='rendering_shared_batch'
            assert not any((folder/name).exists() for name in ['pilot_receipt.json','save_receipt.json','pipeline_render_process.json'])
            assert not list((folder/'pilot/groups').glob('*'))
    assert set(jobs)==set(ordered)
    gpu=read(batch/'queue.json')['jobs'][0]['gpu']
    worker=read(batch/f'workers/{gpu}/status.json');assert worker['state']=='rendering'
    child=process_identity(worker['child_pid']);assert child and child['command']==worker['command']
    assert child['command'][1]==str(ROOT/'tools/render_object_subsets_v9.py')
    assert child['command'][child['command'].index('--manifest')+1]==str(batch/'manifest.json')
    wrapper=process_identity(worker['pid']);assert wrapper
    assert str(batch/'queue.json') in wrapper['command']
    child_parent=int((Path('/proc')/str(child['pid'])/'stat').read_text().rsplit(')',1)[1].split()[1])
    assert child_parent==wrapper['pid']
    controller=read(queue_path.parent/'launch.json');identity=process_identity(controller['pid'])
    assert identity and identity['start_ticks']==str(controller['start_ticks'])
    wrapper_parent=int((Path('/proc')/str(wrapper['pid'])/'stat').read_text().rsplit(')',1)[1].split()[1])
    assert wrapper_parent==controller['pid']
    return dict(queue=ref(queue_path),batch_manifest=ref(batch/'manifest.json'),wait=wait,
        ordered=ordered,completed=complete,pending=pending,jobs=jobs,preserved_files=files,
        child=child,wrapper=wrapper,controller=identity)


def stopped(pid):
    rows=list((Path('/proc')/str(pid)/'task').glob('*/stat'))
    return bool(rows) and all(p.read_text().rsplit(')',1)[1].split()[0] in ['T','t'] for p in rows)


def run(queue_path,batch,output,check=False):
    before=snapshot(queue_path,batch)
    if check:
        print(json.dumps(dict(child=before['child'],completed=len(before['completed']),
            untouched=len(before['pending']),preserved_files=len(before['preserved_files']))));return
    output.mkdir(parents=True,exist_ok=True)
    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (output/'proof.json').exists(),'One handoff attempt; inspect existing proof'
        write(output/'status.json',dict(updated=time.time(),state='verifying_capacity_wait',pid=os.getpid()))
        write(output/'proof.json',dict(created=time.time(),state='verified_wait',before=before))
        child=before['child'];was_stopped=False;terminated=False
        try:
            assert process_identity(child['pid'])==child
            os.kill(child['pid'],signal.SIGSTOP);was_stopped=True
            for _ in range(100):
                if stopped(child['pid']):break
                time.sleep(.01)
            assert stopped(child['pid'])
            after=snapshot(queue_path,batch)
            for key in ['queue','batch_manifest','ordered','completed','pending','jobs','preserved_files','child','wrapper','controller']:
                assert after[key]==before[key],f'Changed during stop: {key}'
            assert after['wait']['phase']==before['wait']['phase']
            write(output/'proof.json',dict(created=time.time(),state='stopped_only_verified_capacity_waiter',
                before=before,after=after,all_renderer_threads_stopped=True,unattempted_capture_count=len(before['pending'])))
            os.kill(child['pid'],signal.SIGTERM);os.kill(child['pid'],signal.SIGCONT)
            for _ in range(100):
                if process_identity(child['pid']) is None:break
                time.sleep(.1)
            assert process_identity(child['pid']) is None
            terminated=True
        finally:
            if was_stopped and not terminated and process_identity(child['pid'])==child:
                os.kill(child['pid'],signal.SIGCONT)
        deadline=time.monotonic()+900
        write(output/'status.json',dict(updated=time.time(),state='waiting_original_prefix_publication',pid=os.getpid()))
        while True:
            ready=all((Path(before['jobs'][k]['output'])/'save_receipt.json').exists() for k in before['completed'])
            if ready and (batch/'batch_receipt.json').exists():break
            assert time.monotonic()<deadline,'Original worker has not saved completed prefix; inspect before continuing'
            time.sleep(2)
        pending_jobs=[before['jobs'][k] for k in before['pending']]
        with ExitStack() as stack:
            for job in sorted(pending_jobs,key=lambda j:j['output']):
                folder=Path(job['output']);handle=stack.enter_context((folder/'.pipeline.lock').open('a'))
                lock_deadline=time.monotonic()+60
                while True:
                    try:
                        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                    except BlockingIOError:
                        assert time.monotonic()<lock_deadline,'Original worker has not released capture ownership'
                        time.sleep(.1)
                status=read(folder/'pipeline_status.json')
                assert status['state']=='deferred' and status['shared_render_batch']==str(batch)
                assert not any((folder/name).exists() for name in ['pilot_receipt.json','save_receipt.json','pipeline_render_process.json'])
                assert not list((folder/'pilot/groups').glob('*'))
                write(output/(folder.name+'_previous_status.json'),status)
                write(folder/'pipeline_status.json',dict(status,state='capacity_continuation_unattempted',
                    capacity_handoff=ref(output/'proof.json'),updated=time.time(),render_attempted=False))
        config=read(queue_path);config['jobs']=pending_jobs
        resume=output/'resume';resume.mkdir()
        target=resume/'queue.json';write(target,config);validate_queue(config)
        command=[sys.executable,'-B',str(ROOT/'tools/run_rigid_dataset_pipeline.py'),'--queue',str(target),
            '--shared-gpus',*map(str,range(8)),'--maximum-workers','1','--minimum-free-gpu-mib','16384',
            '--render-batch-size',str(len(pending_jobs)),'--batch-save']
        with (resume/'controller.log').open('ab') as log:
            worker=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,PYTHONPATH=str(ROOT)+':'+str(ROOT/'tools')),
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            identity=process_identity(worker.pid);assert identity
            write(resume/'launch.json',dict(pid=worker.pid,start_ticks=identity['start_ticks'],command=command,
                original_queue=ref(queue_path),only_unattempted_original_outputs=True))
            write(output/'status.json',dict(updated=time.time(),state='continuing_unattempted_captures',pid=os.getpid(),
                continuation_pid=worker.pid,unattempted_captures=len(pending_jobs)))
            assert worker.wait()==0
        status=read(resume/'pipeline/status.json')
        assert status['state']=='finished' and status['deferred']==0
        receipts=[]
        for key,job in before['jobs'].items():
            receipt=Path(job['output'])/'save_receipt.json';value=read(receipt)
            assert value['state']=='saved' and sha(value['publication']['path'])==value['publication']['sha256']
            receipts.append(ref(receipt))
        for path,digest in before['preserved_files'].items():assert sha(path)==digest
        assert sha(queue_path)==before['queue']['sha256']
        write(output/'verification.json',dict(created=time.time(),state='all_original_captures_saved',
            original_queue=before['queue'],proof=ref(output/'proof.json'),resume_queue=ref(target),
            preserved_completed_captures=len(before['completed']),continued_unattempted_captures=len(before['pending']),
            original_completed_files_unchanged=len(before['preserved_files']),save_receipts=receipts,
            new_assets_generated=0,completed_captures_rerendered=0,new_capture_contracts_created=0))
        write(output/'status.json',dict(updated=time.time(),state='all_original_captures_saved',pid=os.getpid(),
            verification=ref(output/'verification.json')))
        print(json.dumps(dict(state='all_original_captures_saved',preserved=len(before['completed']),continued=len(before['pending']))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['queue','batch','output']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--check',action='store_true');a=p.parse_args()
    run(a.queue.resolve(),a.batch.resolve(),a.output.resolve(),a.check)
