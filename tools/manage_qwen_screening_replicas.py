"""Start independent local vLLM replicas on GPUs with enough free memory.

Never stops other jobs. stop only targets processes whose exact recorded
command and process start time still match this pool's receipt.
"""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from tools.source_screening_state import read, write, reserve, sha, digest

PYTHON='/mnt/ojc/miniconda3/envs/vllm_vlm/bin/python'
MODEL=Path('/mnt/ojc/models/qwen3_vl/Qwen3-VL-8B-Instruct')


def process_start(pid):
    return (Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[19]


def owned_process(row):
    try:
        cmd=(Path('/proc')/str(row['pid'])/'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        return cmd==row['command'] and process_start(row['pid'])==row['process_start']
    except (OSError,KeyError):
        return False


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['start','status','stop'])
    p.add_argument('--pool',type=Path,required=True)
    p.add_argument('--gpus',type=int,nargs='+',default=list(range(8)))
    p.add_argument('--first-port',type=int,default=18920)
    p.add_argument('--memory-utilization',type=float,default=.60)
    a=p.parse_args();pool=a.pool.resolve();reserve(pool);pool.mkdir(parents=True,exist_ok=True)
    if len(set(a.gpus))!=len(a.gpus) or any(g<0 or g>7 for g in a.gpus):p.error('Distinct GPUs 0..7 required')
    if not .45<=a.memory_utilization<=.80:p.error('Use memory utilization .45..80 for shared GPUs')
    with (pool/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        receipt=pool/'servers.json';rows=read(receipt) if receipt.exists() else []
        if a.action=='stop':
            for row in rows:
                if owned_process(row):
                    os.killpg(row['pid'],signal.SIGTERM)
                    row['stop_requested_at']=time.time()
            write(receipt,rows)
        elif a.action=='start':
            values=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.total,memory.free','--format=csv,noheader,nounits'],text=True)
            memory={int(i):(int(total),int(free)) for i,total,free in (r.split(',')for r in values.splitlines())}
            revision=dict(config_sha256=sha(MODEL/'config.json'),
                files=[(p.name,p.stat().st_size,p.stat().st_mtime_ns)for p in sorted(MODEL.iterdir())if p.is_file()],
                serving='vllm0.11.0-xgrammar-eager-max_pixels786432-image6')
            revision['revision']=digest(revision);write(pool/'model_revision.json',revision)
            for gpu in a.gpus:
                if any(r['gpu']==gpu and owned_process(r) for r in rows):continue
                total,free=memory[gpu]
                if free<total*a.memory_utilization+2048:
                    print('skip busy GPU',gpu,'free MiB',free,flush=True);continue
                port=a.first_port+gpu
                with socket.socket() as sock:
                    try:sock.bind(('127.0.0.1',port))
                    except OSError:raise RuntimeError('Port already occupied: '+str(port))
                cmd=[PYTHON,'-m','vllm.entrypoints.openai.api_server','--model',str(MODEL),
                     '--served-model-name','Qwen/Qwen3-VL-8B-Instruct','--host','127.0.0.1','--port',str(port),
                     '--tensor-parallel-size','1','--gpu-memory-utilization',str(a.memory_utilization),
                     '--max-model-len','8192','--limit-mm-per-prompt','{"image":6,"video":0}',
                     '--mm-processor-kwargs','{"max_pixels":786432}','--max-num-seqs','8',
                     '--max-num-batched-tokens','8192','--structured-outputs-config','{"backend":"xgrammar"}',
                     '--enforce-eager','--disable-log-requests']
                env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),VLLM_USE_FLASHINFER_SAMPLER='0',
                         OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                         VLLM_NO_USAGE_STATS='1',CUDA_HOME='/mnt/ojc/miniconda3/envs/flux2_klein_harmonization_v2')
                with (pool/f'gpu{gpu}.log').open('a') as log:
                    proc=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                rows.append(dict(pid=proc.pid,process_start=process_start(proc.pid),gpu=gpu,port=port,
                                 command=cmd,started=time.time(),model_revision=revision['revision']))
                write(receipt,rows)
        alive=[r for r in rows if owned_process(r)]
        write(pool/'endpoints.json',dict(base_urls=[f"http://127.0.0.1:{r['port']}/v1"for r in alive],
              status='process_present_health_check_required',servers=alive))
        print({'processes':len(alive),'base_urls':[f"http://127.0.0.1:{r['port']}/v1"for r in alive]})


if __name__=='__main__':main()
