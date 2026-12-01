"""Convert frozen scene versions into hash-verified delta jobs automatically."""
import json,time,hashlib,fcntl,subprocess,os
from pathlib import Path
from plan_scene_delta import build, prior_render_finished
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'experiments/full_frame_20261124'
MERGED=R/'unified_prepared_versions_20261126';OUT=R/'delta_production_20261126'
QUEUES=[R/n/'continuation' for n in ['remaining_scene_preparation_20261126','eight_gpu_preparation_20261125']]
def read(p):return json.loads(p.read_text())
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def alive(receipt):
 try:return (Path('/proc')/str(receipt['pid'])/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')==[x.encode() for x in receipt['command']]
 except (KeyError,FileNotFoundError):return False

def main():
 OUT.mkdir(exist_ok=True)
 with (OUT/'.dispatch.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   states={}
   for latest in sorted(MERGED.glob('scenes/*/latest.json')):
    scene=latest.parent.name;version=read(latest);dest=OUT/scene/('version_'+version['version']);receipt=dest/'dispatch.json'
    if receipt.exists():states[scene]='version_dispatched';continue
    previous=[];waiting=False
    # Freeze legacy queue admission before inspecting it; never stop its live renderer.
    for q in QUEUES:
     folder=q/scene
     if folder.exists():
      write(folder/'delegated.json',dict(to=str(OUT),reason='Merged scene version owns subsequent combinations',updated=time.time()))
      for name in ['pilot','full']:
       launch=folder/(name+'_launch.json')
       if launch.exists() and alive(read(launch)):waiting=True
      status=folder/'full/status.json'
      if status.exists():
       s=read(status)
       if prior_render_finished(s):previous.append(status.parent)
       else:waiting=True
    # Earlier delta requests for this scene must finish before computing another version.
    for q in QUEUES:
     for request in (q/'production_delta_requests').glob('*.json'):
      req=read(request)
      if req.get('scene',request.stem.split('_')[0]) not in [scene,scene.replace('-','')]:continue
      status=q/('delta_'+request.stem)/'delta/status.json'
      if status.exists() and prior_render_finished(read(status)):
       previous.append(status.parent)
      else:waiting=True
    if waiting:states[scene]='waiting_for_prior_render';continue
    try:
     if not (dest/'delta.json').exists():report=build(Path(version['manifest']),previous,dest,combination_policy='all_eligible_once')
     else:report=read(dest/'delta.json')
     if not report['new_groups']:
      write(receipt,dict(state='all_groups_retained',report=str(dest/'delta.json')));states[scene]='all_groups_retained';continue
     q=QUEUES[int(hashlib.sha256(scene.encode()).hexdigest(),16)%2]
     name=scene.replace('-','')+'_'+version['version'];request=q/'production_delta_requests'/(name+'.json');manifest=dest/'manifest.json'
     write(request,dict(scene=scene,manifest=str(manifest),manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),renderer='render_object_subsets_v7.py',kind='production_delta',new_groups=report['new_groups'],retained_groups=report['retained_groups']))
     write(receipt,dict(state='queued',request=str(request),report=str(dest/'delta.json'),updated=time.time()));states[scene]='queued'
    except Exception as e:
     states[scene]='planning_error';write(OUT/scene/'planning_error.json',dict(version=version['version'],error=str(e),updated=time.time()))
    write(OUT/'dispatch_status.json',dict(pid=os.getpid(),updated=time.time(),scenes=states))
   write(OUT/'dispatch_status.json',dict(pid=os.getpid(),updated=time.time(),scenes=states));time.sleep(30)
if __name__=='__main__':main()
