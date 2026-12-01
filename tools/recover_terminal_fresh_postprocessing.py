"""Continue only first-time previews/QA/packaging for a terminal legacy mixed batch."""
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

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha
from tools.fresh_generation_results import terminal_results,PARTIAL_READY
from tools.capacity_generation_adoption import process_matches
from tools.real_instance_identity import canonical_instance


def run(queue_path):
    queue=read(queue_path);work=queue_path.parent;entry,=queue['batches'];batch=Path(entry['batch']);fresh=batch.parent.parent
    out=work/'reconciliation';out.mkdir()
    lock=(work/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    batch_locks=[]
    for name in ['.generation.lock','.guard.lock']:
        handle=(batch/name).open('a');fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);batch_locks.append(handle)
    assert not (work/'status.json').exists() and not (batch/'asset_review').exists()
    assert not process_matches(read(batch/'launch.json')),'Existing guard must be terminal'
    assert sha(batch/'asset_routes.json')==entry['routes_sha256']
    routes=read(batch/'asset_routes.json');generation=batch/'generation/generation.json';generation_sha=sha(generation)
    assert routes['generation_cohort']['sha256']==sha(queue['cohort'])
    old=read(batch/'capacity_queue_outcome.json');assert old['state']=='deferred_no_automatic_retry' and old['last_stage']=='generation_and_previews'
    ref=lambda p:dict(path=str(p),sha256=sha(p))
    def state(value,**kw):write(work/'status.json',dict(state=value,pid=os.getpid(),updated=time.time(),batch=str(batch),**kw))
    state('verifying_terminal_generated_payloads')
    terminal=terminal_results(read(generation),{r['obj_id'] for r in routes['assets']})
    assert terminal['generated']>0 and terminal['failed']>0
    for name in ['capacity_queue_outcome.json','batch_status.json','guard_status.json']:
        shutil.copy2(batch/name,out/name)
    successful=set(terminal['generated_obj_ids']);registry=[]
    for route in routes['assets']:
        token=canonical_instance(route['source']['instance_token']);path=fresh/'source_instance_jobs'/(token+'.json');record=read(path)
        assert record['batch']==str(batch) and record['obj_id']==route['obj_id']
        assert record['generation_receipt']==str(generation)
        registry.append((path,record,route['obj_id'] in successful))
    write(out/'registry_before.json',{str(p):r for p,r,_ in registry})
    receipt=dict(terminal,generation=ref(generation),retry_failed_objects=False,legacy_attempt_policy_unmodified=True,
        previous_batch_status=ref(out/'batch_status.json'),previous_outcome=ref(out/'capacity_queue_outcome.json'),
        source_routes=ref(batch/'asset_routes.json'),generation_process_not_restarted=True)
    write(batch/'fresh_terminal_generation.json',receipt)
    for path,record,ok in registry:
        write(path,dict(record,state='generated_pending_curation' if ok else 'failed_no_automatic_retry',
            updated=time.time(),terminal_reconciliation=ref(batch/'fresh_terminal_generation.json')))
    write(batch/'batch_status.json',dict(stage=PARTIAL_READY,updated=time.time(),returncode=1,
        counts=read(generation)['counts'],held_objects=terminal['failed'],terminal_results=str(batch/'fresh_terminal_generation.json'),library_published=False))
    write(out/'proof.json',dict(created=time.time(),state='successful_terminal_payloads_preserved_failed_members_held',
        generated=terminal['generated'],failed=terminal['failed'],generation=ref(generation),
        registry_before=ref(out/'registry_before.json'),generation_restarted=False))
    leases=[];children=[]
    try:
        while not leases:
            free=shutil.disk_usage(work).free/2**30
            if free<5.25:raise RuntimeError('Disk reserve reached before previews')
            raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
            memory={int(k):int(v) for k,v in (s.split(',') for s in raw.splitlines())}
            for gpu in queue['gpus']:
                if memory.get(gpu,0)<6144:continue
                handle=(Path(queue['gpu_leases'])/f'{gpu}.lock').open('a')
                try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:handle.close();continue
                leases.append((gpu,handle))
            if not leases:state('waiting_preview_capacity');time.sleep(15)
        generated=[r for r in read(generation)['assets'] if r['status']=='generated']
        chunks=[generated[i::len(leases)] for i in range(len(leases))]
        review=batch/'asset_review';review.mkdir()
        for (gpu,_),rows in zip(leases,chunks):
            if not rows:continue
            summary=review/f'summary_gpu{gpu}.json';python=queue['packaging_python']
            command=[python,'-B',str(ROOT/'tools/render_supplement_assets.py'),'--generation',str(generation),'--output',str(review),
                '--summary',str(summary),'--item-indices',*[str(r['item_index']) for r in rows]]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PATH=str(Path(python).parent)+':'+os.environ['PATH'],
                OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',MAX_JOBS='2',TORCH_EXTENSIONS_DIR='/mnt/ojc/workplace1/reconviagen_demo/cache/torch_extensions',
                CPATH='/home/wmj/miniconda3/envs/splatad/include')
            with (work/f'preview_gpu{gpu}.log').open('ab') as log:
                p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            children.append((p,gpu,summary))
        while any(p.poll() is None for p,_,_ in children):
            if shutil.disk_usage(work).free<5.25*2**30:
                for p,_,_ in children:
                    if p.poll() is None:os.killpg(p.pid,signal.SIGTERM)
                for p,_,_ in children:
                    try:p.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                raise RuntimeError('Disk reserve reached during previews')
            state('parallel_first_previews',gpus=[g for _,g,_ in children],workers=[dict(pid=p.pid,gpu=g,returncode=p.poll()) for p,g,_ in children])
            time.sleep(3)
        assert all(p.returncode==0 for p,_,_ in children),'Preview failure is held; no automatic retry'
        assets=[a for _,_,s in children for a in read(s)['assets']]
        assert len(assets)==len(successful) and {a['obj_id'] for a in assets}==successful
        write(review/'summary.json',dict(assets=assets,approved=0))
        write(batch/'asset_review_status.json',dict(returncode=0,gpus=[g for _,g,_ in children],status='pending_visual_review',library_published=False))
    finally:
        for gpu,handle in leases:fcntl.flock(handle,fcntl.LOCK_UN);handle.close()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(ROOT)+':'+str(ROOT/'tools'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='8')
    stages=[('automatic_geometry_scoring',[sys.executable,'-B',str(ROOT/'tools/score_generated_geometry_batch.py'),'--batch',str(batch),
        '--output',str(batch/'automatic_geometry_scores'),'--research-report',queue['research_report'],'--device','cpu','--batch-size','8']),
        ('automatic_geometry_decisions',[sys.executable,'-B',str(ROOT/'tools/write_automatic_geometry_reviews.py'),'--batch',str(batch),
        '--scores',str(batch/'automatic_geometry_scores/scores.json')]),
        ('packaging_automatic_passes',[queue['packaging_python'],'-B',str(ROOT/'tools/package_reviewed_supplement.py'),'--batch',str(batch),'--scope-manifest',queue['scope_manifest']])]
    for stage,command in stages:
        if shutil.disk_usage(work).free<5.25*2**30:raise RuntimeError('Disk reserve reached before CPU processing')
        with (work/(stage+'.log')).open('ab') as log:
            p=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
        while p.poll() is None:
            if shutil.disk_usage(work).free<5.25*2**30:
                os.killpg(p.pid,signal.SIGTERM)
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
                raise RuntimeError('Disk reserve reached during CPU processing')
            state(stage,child_pid=p.pid,gpus=[]);time.sleep(3)
        assert p.returncode==0,f'{stage} failed; inspect without automatic retry'
    assert sha(generation)==generation_sha,'Original generation results changed'
    outcome=dict(batch=str(batch),state='completed_generation_geometry_packaging',returncode=0,last_stage=stage,
        objects=terminal['total'],packaged=len(list((batch/'vehicle_packages').glob('*/asset.json'))),finished=time.time(),
        successful_assets_reused=terminal['generated'],generation_failures_retained=terminal['failed'],
        postprocess_reconciliation=ref(out/'proof.json'),previous_outcome=ref(out/'capacity_queue_outcome.json'),generation_restarted=False)
    write(batch/'capacity_queue_outcome.json',outcome)
    state('completed_batches_pending_binding_and_joint_output',outcomes=[outcome],gpus=[])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--queue',type=Path,required=True)
    a=p.parse_args();run(a.queue.resolve())
