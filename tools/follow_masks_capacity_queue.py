"""Freeze a completed mask batch into large disjoint fresh generation batches."""
import argparse
import copy
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha
from tools.real_instance_identity import canonical_instance
from tools.follow_capacity_bindings import alive


def run(fresh,pool,output,master,queue_dir,native,binding_followup,start_index,batch_size):
    output.mkdir(parents=True,exist_ok=True)
    lock=(output/'.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (output/'status.json').exists(),'Do not repeat an existing followup'
    def state(value,**extra):write(output/'status.json',dict(state=value,pid=os.getpid(),updated=time.time(),**extra))
    upstream=read(pool/'launch.json')
    while alive(upstream):state('waiting_actual_source_segmentation_and_QA',upstream_pid=upstream['pid']);time.sleep(10)
    completed=read(pool/'queue_status.json')
    if completed['state']!='completed_masks_and_automatic_checks_pending_capacity_batched_generation':
        state('source_batch_incomplete_no_automatic_retry',upstream=completed);return
    qa=read(pool/'mask_auto_checks/mask_checks.json')
    if not qa['accepted']:state('completed_no_inputs_passed',accepted=0,deferred=qa['deferred']);return
    assert not master.exists() and not queue_dir.exists() and not binding_followup.exists()
    cmd=[sys.executable,'-B',str(ROOT/'tools/freeze_reviewed_supplement.py'),'--pool',str(pool),
         '--reviews',str(pool/'mask_auto_checks/mask_reviews.json'),'--output',str(master),'--gt-source-only','--fresh-cohort',str(fresh/'generation_cohort.json')]
    state('freezing_generation_master',command=cmd)
    with (output/'freeze.log').open('ab') as log:code=subprocess.call(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if code:state('master_freeze_failed',returncode=code);return
    manifest=read(master/'asset_routes.json');assets=manifest['assets']
    if not assets:state('completed_no_new_generation_routes');return
    opportunities={}
    for row in read(native/'native_readiness.json')['captures']:
        for token in row['native_supported']:
            token=canonical_instance(token);opportunities[token]=opportunities.get(token,0)+1
    assets=sorted(assets,key=lambda a:(-opportunities.get(canonical_instance(a['source']['instance_token']),0),a['obj_id']))
    physical=[canonical_instance(a['source']['instance_token']) for a in assets]
    assert len(physical)==len(set(physical))
    sidecars={name:read(master/name) for name in ['flux_input.json','selected.json','segmented_assets.json','mask_visual_reviews.json']}
    entries=[]
    for index,start in enumerate(range(0,len(assets),batch_size),start_index):
        batch=fresh/'generation_batches'/f'batch{index:04d}';assert not batch.exists();batch.mkdir()
        group=assets[start:start+batch_size];tokens={a['source']['instance_token'] for a in group};ids={a['obj_id'] for a in group}
        for name,rows in sidecars.items():
            selected=[r for r in rows if (r['obj_id'] in ids if name=='flux_input.json' else r['instance_token'] in tokens)]
            assert len(selected)==len(group);write(batch/name,selected)
        m=copy.deepcopy(manifest);m.update(assets=group,flux_input=str(batch/'flux_input.json'),flux_input_sha256=sha(batch/'flux_input.json'));write(batch/'asset_routes.json',m)
        for name in ['deferred_objects.json','large_vehicle_exclusions.json','obstacle_source_exclusions.json']:write(batch/name,[])
        write(batch/'existing_asset_reuse.json',read(master/'existing_asset_reuse.json'))
        (batch/'ownership').symlink_to((master/'ownership').resolve(),target_is_directory=True)
        write(batch/'input_derivation.json',dict(parent=dict(path=str(master/'asset_routes.json'),sha256=sha(master/'asset_routes.json')),
            physical_instances=sorted(canonical_instance(t) for t in tokens),only_partitioned=True,generation_not_started=True))
        entries.append(dict(batch=str(batch),objects=len(group),routes_sha256=sha(batch/'asset_routes.json')))
    assert sum(r['objects'] for r in entries)==len(assets)
    queue_dir.mkdir()
    q=dict(batches=entries,gpus=list(range(8)),maximum_parallel_gpus=8,minimum_free_gpu_mib=30000,
        minimum_free_gib=5,stop_margin_gib=.25,production_reserve_gib=2,estimated_batch_gib_per_object=.12,
        gpu_leases='/mnt/ojc/workplace2/harm_data_v2/multiobject_rebuild_v1/.gpu_leases',cohort=str(fresh/'generation_cohort.json'),
        research_report=str(fresh.parent/'full_timelines/screening_research01/report.json'),
        packaging_python='/home/wmj/miniconda3/envs/sim/bin/python',scope_manifest=str(fresh.parent.parent/'scope_scan_v1/scope_manifest.json'))
    write(queue_dir/'queue.json',q)
    def launch(folder,command):
        folder.mkdir(exist_ok=True);assert not (folder/'launch.json').exists()
        with (folder/'controller.log').open('ab') as log:
            child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        fields=Path('/proc',str(child.pid),'stat').read_text().rsplit(')',1)[1].split()
        receipt=dict(pid=child.pid,start_ticks=fields[19],started=time.time(),command=command,parent_followup=os.getpid())
        write(folder/'launch.json',receipt);return receipt
    generation=launch(queue_dir,[sys.executable,'-B',str(ROOT/'tools/run_capacity_fresh_queue.py'),'--queue',str(queue_dir/'queue.json')])
    binding=launch(binding_followup,[sys.executable,'-B',str(ROOT/'tools/follow_capacity_bindings.py'),
        '--queue',str(queue_dir/'queue.json'),'--native-root',str(native),'--output',str(binding_followup)])
    state('submitted_large_generation_batches_and_binding',objects=len(assets),batches=len(entries),batch_size=batch_size,
          masks_accepted=qa['accepted'],masks_held=qa['deferred'],generation_controller=generation,binding_controller=binding,
          unique_physical_instances=len(set(physical)),legacy_3D_asset_lookup=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['fresh','pool','output','master','queue-dir','native-root','binding-followup']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--start-index',type=int,required=True);p.add_argument('--batch-size',type=int,default=128)
    a=p.parse_args();assert a.batch_size>0
    run(a.fresh.resolve(),a.pool.resolve(),a.output.resolve(),a.master.resolve(),a.queue_dir.resolve(),a.native_root.resolve(),a.binding_followup.resolve(),a.start_index,a.batch_size)
