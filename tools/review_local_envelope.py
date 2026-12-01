"""Render bounded native-edit experiments, preserving original candidates.

Uses existing exact motion exports. Every group must pass background/capture
comparison before becoming a candidate; visual certification remains separate.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from batch_worker import lock,verified_group,write_json,deduplicate_images
from audit_local_envelope import compare,equivalent_motion_manifests

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',required=True)
    p.add_argument('--sample-count',type=int,default=3,help='Evenly distributed groups; 0 means every group')
    a=p.parse_args()
    if a.sample_count<0:raise ValueError('Negative sample count')
    config=json.loads(a.config.read_text());job=json.loads(a.job.read_text());source=Path(job['output'])
    if job['asset']['kind'] not in {'rigid','human'}:raise ValueError('Require a verified rigid or human actor job')
    root=a.output.resolve();output=root/'assets'/source.name
    if root==Path(config['run_root']).resolve() or source.resolve().is_relative_to(root):raise ValueError('Use independent experiment output')
    plans=sorted(source.glob('groups/*/plan.json'),key=lambda f:min(r['timestamp_us'] for r in json.loads(f.read_text())['rows']))
    if not plans:raise ValueError('No completed source plans')
    if a.sample_count and len(plans)>a.sample_count:
        indices=[round(i*(len(plans)-1)/max(1,a.sample_count-1)) for i in range(a.sample_count)]
        plans=[plans[i] for i in indices]
    digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    recipe=dict(source_job_sha256=digest(a.job),config_sha256=digest(a.config),
        plans={str(plan):dict(plan_sha256=digest(plan),motion_sha256=digest(plan.parent/'motion/manifest.json'),
            audit_sha256=digest(plan.parent/'rendered/audit.json')) for plan in plans},
        code_sha256={name:digest(ROOT/name) for name in ['tools/review_local_envelope.py','tools/audit_local_envelope.py','tools/render_human_pilot.py','tools/export_human_motion.py','human_selection.py','editing_envelope.py','native.py']})
    with lock(root/'.lock'):
        if (root/'recipe.json').exists() and json.loads((root/'recipe.json').read_text())!=recipe:raise ValueError('Changed experiment recipe')
        write_json(root/'recipe.json',recipe)
        write_json(root/'jobs'/a.job.name,dict(job,output=str(output)))
        captures=Path(config['run_root'])/'captures'/(job['asset']['scene']+'.captures.pt')
        (root/'captures').mkdir(exist_ok=True);link=root/'captures'/captures.name
        if not link.exists():link.symlink_to(captures)
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=a.gpu,OMP_NUM_THREADS='4',MAX_JOBS='4',
            TORCH_EXTENSIONS_DIR=config['torch_extensions'],MPLCONFIGDIR=config['mpl_config'])
        env['PATH']=str(Path(config['scene_python']).parent)+os.pathsep+env['PATH']
        progress=dict(state='running',asset_id=job['asset']['asset_id'],pid=os.getpid(),gpu=a.gpu,
            groups=len(plans),completed_groups=0,started=time.time(),training_quality_certified=False)
        def status(stage):
            progress.update(stage=stage,updated=time.time());write_json(root/'status.json',progress)
        try:
            results=[]
            for plan in plans:
                original=plan.parent;group=output/'groups'/original.name
                if not verified_group(original):raise ValueError('Original candidate integrity failure')
                if not verified_group(group):
                    while True:
                        free=int(subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                        if free>=config['minimum_free_gpu_mib'] and shutil.disk_usage(root).free/1024**3>=config['minimum_free_gib']:break
                        status('waiting_for_resources');time.sleep(15)
                    group.mkdir(parents=True,exist_ok=True);shutil.copyfile(plan,group/'plan.json')
                    motion=group/'motion'
                    source_motion=json.loads((original/'motion/manifest.json').read_text())
                    if all(Path(row['path']).is_file() for row in source_motion['rows']):
                        if not motion.exists():motion.symlink_to((original/'motion').resolve(),target_is_directory=True)
                    elif job['asset']['kind']=='human':
                        if motion.is_symlink():raise ValueError('Regenerate motion in an independent directory')
                        status('regenerating_pruned_human_motion')
                        current=env.copy();current['PATH']=config['human_cuda_home']+'/bin:'+current['PATH']
                        current.update(CUDA_HOME=config['human_cuda_home'],CC=config['cc'],CXX=config['cxx'],TORCH_CUDA_ARCH_LIST=config['cuda_arch'],GRID4D_HASH_BUILD=config['grid4d_hash_build'])
                        subprocess.run([config['human_python'],'-B',str(ROOT/'tools/export_human_motion.py'),
                            '--plan',str(group/'plan.json'),'--runtime-source',config['human_runtime'],'--output',str(motion)],
                            env=current,cwd=ROOT,check=True)
                        equivalent_motion_manifests(source_motion,json.loads((motion/'manifest.json').read_text()))
                    else:raise ValueError('Original rigid payload missing')
                    status('rendering_six_physical_cameras')
                    subprocess.run([config['scene_python'],'-B',str(ROOT/'tools/render_human_pilot.py'),
                        '--plan',str(group/'plan.json'),'--captures',str(captures),'--motion',str(motion),
                        '--output',str(group/'rendered'),'--hasim',config['hasim'],'--candidate','--local-edit-envelope'],
                        env=env,cwd=ROOT,check=True)
                comparison=compare(original/'rendered',group/'rendered')
                write_json(group/'comparison.json',comparison)
                record=json.loads((original/'record.json').read_text())
                record.update(repair_source_record=str(original/'record.json'),local_edit_envelope=True,
                    quality_status='pending_local_removal_and_occlusion_review',training_quality_certified=False)
                write_json(group/'record.json',record)
                audit=json.loads((group/'rendered/audit.json').read_text())
                deduplicate_images(group,audit,root,output)
                results.append(dict(group=original.name,comparison=str(group/'comparison.json')))
                progress['completed_groups']=len(results);status('compared')
            progress['state']='finished_pending_visual_review';status('complete')
            write_json(root/'comparison.json',dict(**progress,results=results))
        except Exception as error:
            progress.update(state='failed',error=f'{type(error).__name__}: {error}');status('failed');raise


if __name__=='__main__':main()
