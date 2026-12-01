"""Render all bound groups for one experimental human point subset.

Original candidates and asset runtimes remain untouched. Pixel differences are
reported for review, never converted automatically into quality certification.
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

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job',type=Path,required=True)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--selection',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True,help='New experiment run root')
    p.add_argument('--gpu',required=True)
    a=p.parse_args()
    import numpy as np
    from PIL import Image
    from scipy.ndimage import label
    config=json.loads(a.config.read_text());job=json.loads(a.job.read_text());source=Path(job['output'])
    if job['asset']['kind']!='human':raise ValueError('Human-only repair review')
    root=a.output.resolve();output=root/'assets'/source.name
    if root==Path(config['run_root']).resolve() or source.resolve().is_relative_to(root):raise ValueError('Use an independent experiment directory')
    digest=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
    selection_hash=digest(a.selection)
    recipe=dict(source_job_sha256=digest(a.job),selection_sha256=selection_hash,
        code_sha256={name:digest(ROOT/name) for name in ['tools/review_human_component_repair.py','tools/export_human_motion.py','human_selection.py','tools/render_human_pilot.py']})
    with lock(root/'.lock'):
        if (root/'recipe.json').exists() and json.loads((root/'recipe.json').read_text())!=recipe:raise ValueError('Changed repair recipe')
        write_json(root/'recipe.json',recipe)
        new_job=dict(job,output=str(output));write_json(root/'jobs'/a.job.name,new_job)
        (root/'captures').mkdir(exist_ok=True)
        scene=job['asset']['scene'];captures=Path(config['run_root'])/'captures'/(scene+'.captures.pt')
        link=root/'captures'/captures.name
        if not link.exists():link.symlink_to(captures)
        plans=sorted(source.glob('groups/*/plan.json'),key=lambda f:min(r['timestamp_us'] for r in json.loads(f.read_text())['rows']))
        env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=a.gpu,OMP_NUM_THREADS='4',MAX_JOBS='4',TORCH_EXTENSIONS_DIR=config['torch_extensions'],MPLCONFIGDIR=config['mpl_config'])
        env['PATH']=str(Path(config['scene_python']).parent)+os.pathsep+env['PATH']
        progress=dict(state='running',asset_id=job['asset']['asset_id'],pid=os.getpid(),groups=len(plans),completed_groups=0,started=time.time(),training_quality_certified=False)
        results=[]
        def status(stage):
            progress.update(stage=stage,updated=time.time());write_json(root/'status.json',progress)
        def run(script,*args,human=False):
            current=env.copy();python=config['scene_python']
            if human:
                python=config['human_python'];current['PATH']=config['human_cuda_home']+'/bin:'+current['PATH']
                current.update(CUDA_HOME=config['human_cuda_home'],CC=config['cc'],CXX=config['cxx'],TORCH_CUDA_ARCH_LIST=config['cuda_arch'],GRID4D_HASH_BUILD=config['grid4d_hash_build'])
            subprocess.run([python,'-B',str(ROOT/'tools'/script),*map(str,args)],env=current,cwd=ROOT,check=True)
        try:
            for plan in plans:
                original=plan.parent;group=output/'groups'/original.name
                if not verified_group(original):raise ValueError('Original candidate integrity failure')
                if not verified_group(group):
                    while True:
                        free=int(subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
                        disk=shutil.disk_usage(root).free/1024**3
                        if free>=config['minimum_free_gpu_mib'] and disk>=config['minimum_free_gib']:break
                        status('waiting_for_resources');time.sleep(15)
                    group.mkdir(parents=True,exist_ok=True);shutil.copyfile(plan,group/'plan.json')
                    status('exporting_filtered_motion')
                    run('export_human_motion.py','--plan',group/'plan.json','--runtime-source',config['human_runtime'],'--output',group/'motion','--point-selection',a.selection,human=True)
                    status('rendering_six_physical_cameras')
                    run('render_human_pilot.py','--plan',group/'plan.json','--captures',captures,'--motion',group/'motion','--output',group/'rendered','--hasim',config['hasim'],'--candidate')
                audit=json.loads((group/'rendered/audit.json').read_text())
                if audit.get('point_selection',{}).get('selection_sha256')!=selection_hash:raise ValueError('Wrong point selection in repair output')
                comparisons=[]
                for view in audit['views']:
                    name=view['camera'];before=original/'rendered';after=group/'rendered'
                    for suffix in ['target','gt','removed','native_actor_alpha']:
                        if digest(before/f'{name}_{suffix}.png')!=digest(after/f'{name}_{suffix}.png'):raise ValueError('Repair changed native scene/GT evidence')
                    def pixels(directory,suffix):
                        with Image.open(directory/f'{name}_{suffix}.png') as im:return np.asarray(im).copy()
                    alpha_before=pixels(before,'alpha');alpha_after=pixels(after,'alpha')
                    components,_=label(alpha_before>51);sizes=np.bincount(components.ravel());sizes[0]=0
                    body=components==sizes.argmax() if sizes.max() else np.zeros_like(components,dtype=bool)
                    def detached(alpha):
                        labels,_=label(alpha>51);counts=np.bincount(labels.ravel())[1:]
                        return int(counts.sum()-counts.max()) if len(counts) else 0
                    rgb_before=pixels(before,'input');rgb_after=pixels(after,'input')
                    comparisons.append(dict(camera=name,sample_data_token=view['sample_data_token'],
                        detached_pixels_before=detached(alpha_before),detached_pixels_after=detached(alpha_after),
                        main_body_alpha_changed_pixels=int(((alpha_before!=alpha_after)&body).sum()),
                        main_body_rgb_changed_pixels=int(((rgb_before!=rgb_after).any(-1)&body).sum()),
                        changed_rgb_pixels=int((rgb_before!=rgb_after).any(-1).sum())))
                record=json.loads((original/'record.json').read_text());record.update(repair_source_record=str(original/'record.json'),point_selection_sha256=selection_hash)
                write_json(group/'record.json',record)
                deduplicate_images(group,audit,root,output)
                results.append(dict(group=original.name,views=comparisons))
                write_json(group/'comparison.json',results[-1]);progress['completed_groups']=len(results);status('compared')
            progress['state']='finished_pending_geometry_review';status('complete')
            write_json(root/'comparison.json',dict(**progress,selection_sha256=selection_hash,results=results))
        except Exception as error:
            progress.update(state='failed',error=f'{type(error).__name__}: {error}');status('failed');raise


if __name__=='__main__':main()
