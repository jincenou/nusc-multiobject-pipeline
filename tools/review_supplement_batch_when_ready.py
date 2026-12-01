"""Generate inspectable turntables after the eight-GPU generation queue finishes."""
import argparse,json,os,subprocess,time
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.fresh_generation_results import previews_allowed

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--batch',type=Path,required=True)
    ap.add_argument('--gpus',type=int,nargs='+',default=list(range(8)));a=ap.parse_args()
    if len(set(a.gpus))!=len(a.gpus) or any(g<0 or g>7 for g in a.gpus):
        ap.error('Provide distinct physical GPU indices from 0 through 7')
    b=a.batch.resolve();root=Path(__file__).resolve().parents[1]
    while True:
        status=json.loads((b/'batch_status.json').read_text())
        if previews_allowed(status['stage'],(b/'fresh_terminal_generation.json').exists()):break
        if status['stage'] in ['ownership_preparation_failed','generation_needs_repair','generation_failed_no_retry']:return
        pid=json.loads((b/'supervisor.json').read_text())['pid']
        try:os.kill(pid,0)
        except ProcessLookupError:raise RuntimeError('Generation supervisor stopped before completion')
        time.sleep(15)
    free=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    gpu=max((tuple(map(int,row.split(','))) for row in free.splitlines() if int(row.split(',')[0]) in a.gpus),key=lambda row:row[1])[0]
    py='/home/wmj/miniconda3/envs/sim/bin/python'
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PATH=str(Path(py).parent)+':'+os.environ['PATH'],
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='4',MAX_JOBS='2',
        TORCH_EXTENSIONS_DIR='/mnt/ojc/workplace1/reconviagen_demo/cache/torch_extensions',CPATH='/home/wmj/miniconda3/envs/splatad/include')
    cmd=[py,'-B',str(root/'tools/render_supplement_assets.py'),'--generation',str(b/'generation/generation.json'),'--output',str(b/'asset_review')]
    with (b/'asset_review.log').open('a') as log:code=subprocess.call(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
    (b/'asset_review_status.json').write_text(json.dumps(dict(returncode=code,gpu=gpu,status='pending_visual_review' if code==0 else 'render_failed',library_published=False),indent=2)+'\n')

if __name__=='__main__':main()
