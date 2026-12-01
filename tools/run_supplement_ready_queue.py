"""Drain reviewed assets as final scene checkpoints become available; never alter training."""
import argparse,fcntl,hashlib,json,os,subprocess,time
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source-batch',type=Path,required=True)
    ap.add_argument('--gpus',type=int,nargs='+',default=list(range(8)));a=ap.parse_args()
    if len(set(a.gpus))!=len(a.gpus) or any(g<0 or g>7 for g in a.gpus):
        ap.error('Provide distinct physical GPU indices from 0 through 7')
    b=a.source_batch.resolve();root=Path(__file__).resolve().parents[1];run=root/'experiments/full_frame_20261124'
    lock=(b/'.ready_queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    read=lambda p:json.loads(Path(p).read_text());write=lambda p,v:Path(p).write_text(json.dumps(v,indent=2)+'\n')
    routes=read(b/'asset_routes.json')['assets'];inputs={r['obj_id']:r for r in read(b/'flux_input.json')};selected={r['instance_token']:r for r in read(b/'selected.json')}
    statefile=b/'ready_queue.json';state=read(statefile) if statefile.exists() else dict(completed_ids=[],batches=[],failed_ids=[],status='running')
    py='/mnt/ojc/miniconda3/envs/nuscenes_localization_v2_splatad/bin/python'
    env=dict(os.environ,PYTHONPATH=str(run/'source'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',MPLCONFIGDIR=str(run/'mpl_cache'),TORCH_EXTENSIONS_DIR=str(run/'torch_extensions'))
    while True:
        remaining=[r for r in routes if r['obj_id'] not in set(state['completed_ids']+state['failed_ids'])]
        if not remaining:break
        ready=[]
        for r in remaining:
            scene=r['scene_id'];final=run/'models'/scene/'splatad/reconstruction/nerfstudio_models/step-000030000.ckpt'
            if not final.exists():continue
            native=b/'final_ownership'/scene/'native.json';native.parent.mkdir(parents=True,exist_ok=True)
            previous=b/'ownership'/scene/'native.json'
            if not native.exists() and previous.exists() and Path(read(previous)['checkpoint']).resolve()==final.resolve():
                native.symlink_to(previous.resolve());native.with_suffix('.captures.pt').symlink_to(previous.with_suffix('.captures.pt').resolve())
            if not native.exists():
                with (native.parent/'probe.log').open('a') as log:
                    code=subprocess.call([py,str(root/'tools/probe_native.py'),'--run',str(final.parent.parent),'--raw','/mnt/public_data/nuScenes','--hasim','/mnt/ojc/workplace1/Hasim_trajectory_assets','--output',str(native)],cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
                if code:state.setdefault('probe_failures',{})[scene]=code;continue
            n=read(native);actor=next((x for x in n['actors'] if x['instance_token']==r['source']['instance_token']),None)
            if actor and actor['gaussians']>0:ready.append(r)
            else:state['failed_ids'].append(r['obj_id'])
        state.update(status='waiting_final_checkpoints',waiting=len(remaining)-len(ready),updated=time.time());write(statefile,state)
        if not ready:time.sleep(20);continue
        child=b/'ready_batches'/f'batch_{len(state["batches"]):03d}';child.mkdir(parents=True,exist_ok=True)
        write(child/'flux_input.json',[inputs[r['obj_id']] for r in ready]);write(child/'selected.json',[selected[r['source']['instance_token']] for r in ready])
        write(child/'asset_routes.json',dict(schema_version=2,flux_input=str(child/'flux_input.json'),flux_input_sha256=hashlib.sha256((child/'flux_input.json').read_bytes()).hexdigest(),assets=ready))
        (child/'ownership').mkdir(exist_ok=True)
        for scene in {r['scene_id'] for r in ready}:(child/'ownership'/scene).symlink_to(b/'final_ownership'/scene,target_is_directory=True)
        write(child/'supervisor.json',dict(pid=os.getpid(),started=time.time()))
        state.update(status='generation_running',active_batch=str(child),updated=time.time());write(statefile,state)
        with (child/'supervisor.log').open('a') as log:code=subprocess.call(['/usr/bin/python3',str(root/'tools/run_supplement_batch.py'),'--batch',str(child),'--gpus',*map(str,a.gpus)],cwd=root,stdout=log,stderr=subprocess.STDOUT)
        status=read(child/'batch_status.json') if (child/'batch_status.json').exists() else {}
        ok=code==0 and status.get('stage')=='generated_pending_geometry_and_insertion_review'
        state['batches'].append(dict(path=str(child),count=len(ready),returncode=code,status=status.get('stage')))
        state['completed_ids' if ok else 'failed_ids'] += [r['obj_id'] for r in ready];write(statefile,state)
        if ok:
            with (child/'preview_watcher.log').open('a') as log:
                proc=subprocess.Popen(['/usr/bin/python3',str(root/'tools/review_supplement_batch_when_ready.py'),'--batch',str(child),'--gpus',*map(str,a.gpus)],cwd=root,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
            write(child/'review_worker.json',dict(pid=proc.pid,started=time.time()))
    state.update(status='completed_pending_insertion_review' if not state['failed_ids'] else 'needs_failed_item_repair',updated=time.time());write(statefile,state)

if __name__=='__main__':main()
