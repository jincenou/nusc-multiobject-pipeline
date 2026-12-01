"""Resume a finite representative batch, attaching to live workers by exact command."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time
import os

REPO=Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text())


def write(p, data):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(p)


def main():
    p=argparse.ArgumentParser()
    for key in ['queue','status','review-output']:
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--accepted-prior-queue',type=Path,action='append',default=[])
    a=p.parse_args();root=a.queue.resolve().parent;queue=read(a.queue)
    lock=(root/'.monitor.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    accepted_queues={str(q.resolve()).encode() for q in [a.queue,*a.accepted_prior_queue]}
    gpus=sorted({j['gpu'] for j in queue['jobs']});children=[];started=set()
    def status(stage,**kw):
        write(a.status,dict(pid=os.getpid(),state=stage,updated=time.time(),queue=str(a.queue),
            new_asset_generation=False,automatic_visual_approval=False,**kw))
    while True:
        states=[];pending=[]
        for gpu in gpus:
            file=root/'workers'/str(gpu)/'status.json'
            state=read(file) if file.exists() else {}
            if state.get('state')=='finished':
                states.append(state);continue
            proc=Path(f"/proc/{state.get('pid',-1)}/cmdline")
            command=proc.read_bytes() if proc.exists() else b''
            live=(str(REPO/'tools/run_prepared_asset_pilots.py').encode() in command and
                  any(q in command for q in accepted_queues))
            if not live:
                if gpu in started:
                    raise RuntimeError(f'Worker {gpu} stopped before writing a terminal receipt')
                cmd=[sys.executable,'-u',str(REPO/'tools/run_prepared_asset_pilots.py'),
                     '--queue',str(a.queue),'--gpu',str(gpu)]
                with (root/f'worker{gpu}.log').open('ab') as log:
                    child=subprocess.Popen(cmd,cwd=REPO,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                children.append(child);started.add(gpu)
                state=dict(gpu=gpu,pid=child.pid,state='starting',outcomes=[])
            states.append(state);pending.append(gpu)
        for child in children:
            child.poll()
        status('rendering_representative_insertions',workers=[dict(gpu=s['gpu'],pid=s['pid'],state=s['state'],
            scene=s.get('scene'),finished_scenes=len(s.get('outcomes',[]))) for s in states],remaining_gpus=pending)
        if not pending:
            break
        time.sleep(15)
    if not (a.review_output/'index.json').exists():
        subprocess.run([sys.executable,str(REPO/'tools/build_existing_asset_review.py'),
            '--queue',str(a.queue),'--output',str(a.review_output)],cwd=REPO,check=True)
    index=read(a.review_output/'index.json')
    failures=[r for state in states for r in state.get('outcomes',[]) if r['state']!='finished']
    status('representatives_collected_for_visual_review',index=str(a.review_output/'index.json'),
           counts=index['counts'],pages=index['pages'],failures=failures)


if __name__=='__main__':
    main()
