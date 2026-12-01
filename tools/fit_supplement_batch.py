"""Fit one 3D correction per asset to reviewed masks, then rerender six cameras."""
import argparse,concurrent.futures,fcntl,json,os,subprocess,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--batch',type=Path,required=True);p.add_argument('--gpus',nargs='+',type=int,required=True)
    p.add_argument('--variant',default='fit_v1');p.add_argument('--ground-constrained',action='store_true');a=p.parse_args()
    if Path(a.variant).name!=a.variant or a.variant in ('.','..'):raise ValueError('Variant must be a single folder name')
    b=a.batch.resolve();root=Path(__file__).resolve().parents[1];run=root/'experiments/full_frame_20261124'
    lock=(b/'.fit.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    py='/mnt/ojc/miniconda3/envs/nuscenes_localization_v2_splatad/bin/python'
    jobs=[f.parent for f in sorted((b/'insertions').glob('*/masks.json')) if not (f.parent/a.variant/'render/audit.json').exists()]
    def work(gpu,folders):
        records=[];env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(run/'source'),PATH=str(Path(py).parent)+':'+os.environ['PATH'],
            MPLCONFIGDIR=str(run/'mpl_cache'),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MAX_JOBS='2')
        for f in folders:
            plan=json.loads((f/'plan.json').read_text());scene=plan['source_observation']['scene_id'];captures=b/'ownership'/scene/'native.captures.pt';dest=f/a.variant
            with (f/(a.variant+'_worker.log')).open('a') as log:
                command=[py,str(root/'tools/fit_rigid.py'),'--plan',str(f/'plan.json'),'--captures',str(captures),'--motion',str(f/'motion'),
                    '--masks',str(f/'masks.json'),'--output',str(dest),'--scale-range','.8','1.1','--translation-bounds','.4','.5','.25','--yaw-bound-deg','15','--iterations','100']
                if a.ground_constrained:command+=['--ground-report',str(f/'ground_diagnostic/report.json')]
                code=subprocess.call(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
                if code:records.append(dict(asset=f.name,stage='fit_failed',returncode=code));continue
                command=[py,str(root/'tools/render_human_pilot.py'),'--plan',str(dest/'plan.json'),'--captures',str(captures),'--motion',str(dest/'motion'),
                    '--output',str(dest/'render'),'--hasim','/mnt/ojc/workplace1/Hasim_trajectory_assets','--candidate','--local-edit-envelope']
                code=subprocess.call(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
                record=dict(asset=f.name,stage='fit_rendered_pending_review' if code==0 else 'fit_render_failed',returncode=code,gpu=gpu,library_published=False)
                (f/(a.variant+'_status.json')).write_text(json.dumps(record,indent=2)+'\n');records.append(record)
        return records
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures=[pool.submit(work,g,jobs[i::len(a.gpus)]) for i,g in enumerate(a.gpus)]
        result=[row for f in futures for row in f.result()]
    (b/(a.variant+'_status.json')).write_text(json.dumps(dict(assets=result,finished=time.time(),library_published=False),indent=2)+'\n')

if __name__=='__main__':main()
