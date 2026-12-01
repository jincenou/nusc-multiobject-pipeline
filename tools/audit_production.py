"""Audit a frozen production snapshot on CPU; never launch generation or publish.

Every completed group is checked, except configured excluded scenes and recorded
retired outputs. Missing audit markers are counted as incomplete.
Visual review remains required after the deterministic checks.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import time


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def check_scene(task):
    os.environ['CUDA_VISIBLE_DEVICES']=''
    from audit_subset_locality import audit, digest
    start=time.time()
    try:
        for p, expected in task['audits']:
            if digest(p)!=expected:raise ValueError('Snapshot render audit changed: '+p)
        result=audit(Path(task['manifest']),[Path(p) for p,_ in task['audits']],Path(task['source']),Path(task['output']),
                     final_input_only=task.get('final_input_only',False))
        return dict(scene=task['scene'],state='checked',seconds=time.time()-start,
                    counts=dict(Counter(x['status'] for x in result['results'])),output=task['output'],output_sha256=digest(task['output']))
    except Exception as e:
        return dict(scene=task['scene'],state='audit_failed',seconds=time.time()-start,error=type(e).__name__+': '+str(e))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True);p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--final-input-only',action='store_true',help='Keep full evidence checks; omit intermediate removal locality diagnostics')
    a=p.parse_args()
    if not 1<=a.workers<=4:raise ValueError('Use 1 to 4 CPU workers')
    root=a.run_root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'snapshot.json').exists():raise ValueError('Use a new audit output directory to preserve snapshot provenance')
    config=json.loads((root/'control/config.json').read_text());excluded=set(config.get('excluded_scenes',[]))
    tasks=[];omitted=[];incomplete=[];retired=[]
    for scene in sorted((root/'scenes').iterdir()):
        if not scene.is_dir():continue
        # The checker records canonical paths. Reused rendered directories may
        # be symlinks; freeze the same canonical names in the snapshot so the
        # publisher can compare exact audit coverage without rendering again.
        paths=sorted(x.resolve() for x in scene.glob('rendered/groups/*/audit.json') if not (x.parent/'retired.json').exists())
        for group in sorted(scene.glob('rendered/groups/*')):
            if (group/'retired.json').exists():
                retired.append(str(group));continue
            if group.is_dir() and not (group/'audit.json').exists():incomplete.append(str(group))
        if not paths:continue
        if scene.name in excluded:
            omitted.append(dict(scene=scene.name,groups=len(paths),reason='configured_scene_exclusion'));continue
        tasks.append(dict(scene=scene.name,manifest=str(scene/'manifest.json'),source=str(a.source.resolve()),
                          final_input_only=a.final_input_only,
                          audits=[(str(x),hashlib.sha256(x.read_bytes()).hexdigest()) for x in paths],output=str(out/'scenes'/(scene.name+'.json'))))
    snapshot=dict(created=time.time(),root=str(root),tasks=tasks,excluded=omitted,incomplete=incomplete,retired=retired,
                  completed_groups=sum(len(t['audits']) for t in tasks)+sum(x['groups'] for x in omitted),
                  auditor_sha256=hashlib.sha256(Path(__file__).with_name('audit_subset_locality.py').read_bytes()).hexdigest())
    write(out/'snapshot.json',snapshot)
    state=dict(pid=os.getpid(),started=time.time(),state='running',scenes_total=len(tasks),groups_to_check=sum(len(t['audits']) for t in tasks),
               excluded=omitted,incomplete_groups=len(incomplete),results=[],training_quality_certified=False)
    write(out/'status.json',state)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures={pool.submit(check_scene,t):t for t in tasks}
        for f in as_completed(futures):
            result=f.result();state['results'].append(result);state['updated']=time.time()
            write(out/'status.json',state);print(json.dumps(result),flush=True)
    state['state']='completed' if all(x['state']=='checked' for x in state['results']) else 'completed_with_audit_failures'
    state['finished']=time.time();write(out/'status.json',state)


if __name__=='__main__':main()
