"""Render reviewed, identity-bound packages concurrently without touching training."""
import argparse,concurrent.futures,fcntl,json,os,shutil,subprocess,time
from pathlib import Path

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--batch',type=Path,required=True);ap.add_argument('--gpus',nargs='+',type=int,required=True);ap.add_argument('--packages',type=Path);a=ap.parse_args()
    b=a.batch.resolve();root=Path(__file__).resolve().parents[1];run=root/'experiments/full_frame_20261124'
    lock=(b/'.insertion.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    py='/mnt/ojc/miniconda3/envs/nuscenes_localization_v2_splatad/bin/python'
    modules=sorted({p.resolve() for p in Path('/home/wmj/miniconda3/envs/sim/lib').glob('python*/site-packages/plyfile.py')})
    if len(modules)!=1:raise ValueError('Expected installed pure Python PLY reader')
    packages=sorted((a.packages or b/'vehicle_packages').glob('*/asset.json'))
    if not packages:raise ValueError('No reviewed packages')
    def worker(gpu,items):
        records=[]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(run/'source'),TORCH_EXTENSIONS_DIR=str(run/'torch_extensions'),
            MPLCONFIGDIR=str(run/'mpl_cache'),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MAX_JOBS='2',PATH=str(Path(py).parent)+':'+os.environ['PATH'])
        for assetfile in items:
            if shutil.disk_usage(b).free < 5*2**30:
                raise RuntimeError('5 GiB disk reserve reached; retain existing work')
            while True:
                memory=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=20)
                if int(memory.strip())>=24000:break
                time.sleep(15)
            asset=json.loads(assetfile.read_text());scene=asset['provenance']['scene_id'];folder=b/'insertions'/assetfile.parent.name
            folder.mkdir(parents=True,exist_ok=True);statusfile=folder/'status.json';captures=b/'ownership'/scene/'native.captures.pt'
            def state(stage,**kw):
                s=dict(stage=stage,gpu=gpu,asset=asset['uid'],updated=time.time(),**kw)
                statusfile.write_text(json.dumps(s,indent=2)+'\n');return s
            if (folder/'render/audit.json').exists():
                records.append(state('render_exists_pending_review',library_published=False));continue
            with (folder/'worker.log').open('a') as log:
                cmd=[py,str(root/'tools/prepare_rigid_pilot.py'),'--asset',str(assetfile.parent/'canonical.ply'),'--captures',str(captures),'--output',str(folder),'--plyfile-module',str(modules[0])]
                state('preparing');code=subprocess.call(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
                if code:
                    records.append(state('proportion_rejected' if code==3 else 'preparation_failed',returncode=code));continue
                if shutil.disk_usage(b).free < 5*2**30:
                    raise RuntimeError('5 GiB disk reserve reached before rendering')
                cmd=[py,str(root/'tools/render_human_pilot.py'),'--plan',str(folder/'plan.json'),'--captures',str(captures),'--motion',str(folder/'motion'),
                    '--output',str(folder/'render'),'--hasim','/mnt/ojc/workplace1/Hasim_trajectory_assets','--candidate','--local-edit-envelope']
                state('rendering');code=subprocess.call(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
                records.append(state('rendered_pending_visual_review' if code==0 else 'render_failed',returncode=code,library_published=False))
        return records
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(a.gpus)) as pool:
        futures=[pool.submit(worker,g,packages[i::len(a.gpus)]) for i,g in enumerate(a.gpus)]
        results=[item for f in futures for item in f.result()]
    (b/'insertion_status.json').write_text(json.dumps(dict(assets=results,library_published=False,finished=time.time()),indent=2)+'\n')

if __name__=='__main__':main()
