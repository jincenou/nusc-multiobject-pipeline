"""Eight-GPU segmentation plus bounded CPU ownership probes for reviewed assets."""
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.source_screening_state import sha, valid_segment, reserve, write, digest

def reusable_segmentation(shard, expected):
    record=Path(shard)/'segmentation/segmentation.json'
    if not record.exists():return False
    previous=json.loads(record.read_text())
    return (previous.get('input_sha256')==sha(Path(shard)/'sources.json') and
            {r['review_id'] for r in previous['assets']}=={r['review_id'] for r in expected} and
            all(r.get('views') and all(valid_segment(v) for v in r['views']) for r in previous['assets']))

def blocked_segmentation_retries(batch):
    """Check the scoped no-retry ledger before any segmentation worker starts."""
    from tools.freeze_reviewed_supplement import batch_deferrals
    deferred=batch_deferrals(batch);blocked={}
    if not deferred:return []
    for shard_index in range(8):
        shard=Path(batch)/f'gpu{shard_index}'
        expected=json.loads((shard/'sources.json').read_text())
        if not expected or reusable_segmentation(shard,expected):continue
        for row in expected:
            token=row['instance_token']
            if token in deferred:blocked[token]=deferred[token]
    return list(blocked.values())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch',type=Path,required=True)
    parser.add_argument('--gpus',type=int,nargs='+',default=list(range(8)))
    parser.add_argument('--segmentation-cache',type=Path)
    parser.add_argument('--segmentation-only',action='store_true',
                        help='Prepare source masks without repeating independent native ownership probes')
    a=parser.parse_args();batch=a.batch.resolve();root=Path(__file__).resolve().parents[1]
    if not a.gpus or len(set(a.gpus))!=len(a.gpus) or any(g<0 or g>7 for g in a.gpus):
        parser.error('Provide distinct physical GPU indices from 0 through 7')
    reserve(batch)
    run=root/'experiments/full_frame_20261124';rows=json.loads((batch/'selected.json').read_text())
    lock=(batch/'.prepare.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    blocked=blocked_segmentation_retries(batch)
    if blocked:
        write(batch/'segmentation_preflight.json',dict(status='deferred_existing_issues_no_retry',objects=blocked,
              model_workers_started=False,source_membership_unchanged=True,checked=time.time()))
        raise SystemExit('Scoped no-retry ledger blocks new segmentation for '+str(len(blocked))+' existing issue(s); reuse or hold these inputs.')
    py='/mnt/ojc/miniconda3/envs/nuscenes_localization_v2_splatad/bin/python'
    sam_py='/mnt/ojc/miniconda3/envs/vllm_vlm/bin/python'
    def command(cmd,folder,gpu=None):
        reserve(batch)
        folder.mkdir(parents=True,exist_ok=True)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',MPLCONFIGDIR=str(run/'mpl_cache'),
            PYTHONPATH=str(run/'source'),TORCH_EXTENSIONS_DIR=str(run/'torch_extensions'),MAX_JOBS='2')
        if gpu is not None:
            while True:
                free=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
                free={int(i):int(m) for i,m in (r.split(',') for r in free.splitlines())}
                if free.get(gpu,0)>8000:break
                time.sleep(5)
            env['CUDA_VISIBLE_DEVICES']=str(gpu)
        with (folder/'worker.log').open('a') as log:
            proc=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            (folder/'worker.json').write_text(json.dumps(dict(pid=proc.pid,command=cmd,gpu=gpu,started=time.time()),indent=2))
            code=proc.wait()
        (folder/'exit.json').write_text(json.dumps(dict(returncode=code,finished=time.time())))
        return code
    def segment(shard_index):
        gpu=a.gpus[shard_index%len(a.gpus)]
        shard=batch/f'gpu{shard_index}';output=shard/'segmentation'
        expected=json.loads((shard/'sources.json').read_text())
        if not expected:return 0
        if reusable_segmentation(shard,expected):return 0
        cmd=[sam_py,'-B',str(root/'tools/segment_asset_supplement.py'),'--input',str(shard/'sources.json'),'--output',str(output)]
        if a.segmentation_cache:cmd+=['--cache',str(a.segmentation_cache)]
        return command(cmd,shard,gpu)
    def probe(row):
        folder=batch/'ownership'/row['scene']
        if (folder/'native.json').exists():
            native=json.loads((folder/'native.json').read_text())
            checkpoint=Path(row['checkpoint'])
            if ((folder/'native.captures.pt').is_file() and native.get('checkpoint')==str(checkpoint) and checkpoint.is_file() and
                    checkpoint.stat().st_mtime_ns <= (folder/'native.json').stat().st_mtime_ns and
                    native.get('actor_position_max_error_m',float('inf'))<1e-5 and
                    native.get('actor_rotation_max_error',float('inf'))<1e-5):return 0
        model=Path(row['checkpoint']).parent.parent
        return command([py,'-B',str(root/'tools/probe_native.py'),'--run',str(model),'--raw','/mnt/public_data/nuScenes',
            '--hasim','/mnt/ojc/workplace1/Hasim_trajectory_assets','--output',str(folder/'native.json')],folder)
    def gpu_shards(offset):
        return max((segment(shard) for shard in range(offset,8,len(a.gpus))),default=0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpus)) as gpu_pool, concurrent.futures.ThreadPoolExecutor(max_workers=2) as cpu_pool:
        tasks=[gpu_pool.submit(gpu_shards,offset) for offset in range(len(a.gpus))]
        if not a.segmentation_only:
            tasks += [cpu_pool.submit(probe,row) for row in {r['scene']:r for r in rows if r.get('checkpoint')}.values()]
        codes=[task.result() for task in tasks]
    # Retain already imported masks while joining newly completed shards. Do
    # not silently lose reusable evidence or import stale members from a shard.
    selected={r['review_id']:r for r in rows};collected={}
    files=[batch/'segmented_assets.json']+[batch/f'gpu{gpu}/segmentation/segmentation.json' for gpu in range(8)]
    for path in files:
        if not path.exists():continue
        content=json.loads(path.read_text());assets=content if isinstance(content,list) else content['assets']
        for result in assets:
            row=selected.get(result['review_id'])
            if not row or result['instance_token']!=row['instance_token']:continue
            allowed={digest([v['sample_data_token'],v['bbox_xyxy'],sha(v['source'])]) for v in [row['selected_view']]+row['source_views']}
            for v in result['views']:
                key=digest([v['sample_data_token'],v['bbox_xyxy'],v['source_sha256']])
                if key in allowed and valid_segment(v):
                    collected.setdefault(row['review_id'],{})[key]=v
    merged=[]
    for rid,views in collected.items():
        row=selected[rid]
        merged.append(dict(review_id=rid,scene=row['scene'],instance_token=row['instance_token'],category=row['category'],
            native_actor_expected=row['native_actor_expected_from_current_parser'],source_review_note=row['source_review_note'],views=list(views.values())))
    write(batch/'segmented_assets.json',merged)
    expected_views=sum(len({v['sample_data_token'] for v in [r['selected_view']]+r['source_views']}) for r in rows)
    completed_views=sum(len(r['views']) for r in merged)
    write(batch/'preparation.json',dict(returncodes=codes,
        status='ready_for_mask_review' if not any(codes) and completed_views==expected_views else 'needs_failed_task_repair',
        segmentation_only=a.segmentation_only,ownership_probes_scheduled=not a.segmentation_only,
        completed_views=completed_views,expected_views=expected_views,automatic_generation_approval=False,finished=time.time()))
    if any(codes) or completed_views!=expected_views:
        raise SystemExit('Segmentation incomplete; do not label missing model outputs as per-object quality failures')

if __name__=='__main__':main()
