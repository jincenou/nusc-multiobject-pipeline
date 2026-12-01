"""Persistent prepared -> representative renders -> reviewed full render queue."""
import argparse,json,os,subprocess,time,fcntl,hashlib,sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.scene_exclusions import excluded_scenes as global_scene_exclusions

REQUEST_RENDERERS = {f'render_object_subsets_v{version}.py' for version in range(4, 10)}

def read(p):
 return json.loads(p.read_text()) if p.exists() else {}
def write(p,d):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2)+'\n');t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def gpu_can_accept(owned, free_mib, used_mib, limit, minimum_free):
 return owned < limit and free_mib >= minimum_free and (owned > 0 or used_mib <= 1024)
def disk_reserve_exit(result, log):
 """Only retry the renderer's explicit capacity exit, never arbitrary failures."""
 if result.get('returncode') in (None,0) or not log.is_file():return False
 with log.open('rb') as stream:
  stream.seek(max(0,log.stat().st_size-4096));tail=stream.read().rstrip()
 return tail.endswith(b'RuntimeError: Disk reserve reached; safe to resume after capacity is available')

def inherited_capacity_wait(log, free_gib):
 # Caller must first confirm the inherited PID/command is no longer alive.
 return free_gib < 22 and disk_reserve_exit({'returncode':1},log)

def prepare_delta_launch(request_path, destination):
 # Legacy requests migrate, while an already reviewed v8/v9 request keeps its
 # renderer and immutable manifest. Never downgrade v9's capture-local retry fix.
 from tools.migrate_full_combination_request import migrate
 request_path=Path(request_path)
 if read(request_path).get('renderer','render_object_subsets_v4.py') not in REQUEST_RENDERERS:
  raise ValueError('Unknown requested renderer')
 manifest=migrate(request_path,destination)
 renderer=read(request_path)['renderer']
 return manifest,renderer

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--config',type=Path,required=True);a=ap.parse_args();c=read(a.config);root=Path(c['run_root']);out=root/'continuation';out.mkdir(exist_ok=True)
 lease=(out/'.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
 live={};tools=Path(__file__).parent
 while True:
  scene_holds=set(c.get('excluded_scenes',[])) | set(global_scene_exclusions())
  for scene,e in list(live.items()):
   code=e['p'].poll()
   if code is not None:
    e['log'].close();result=read(e['dest']/'status.json');write(out/scene/(e['stage']+'_exit.json'),dict(returncode=code,result=result,updated=time.time()));del live[scene]
  pending=[];states={};inherited=[];requested_renderers={}
  for src in sorted((root/'scenes').glob('*/manifest.json')):
   scene=src.parent.name
   if scene in scene_holds:continue
   if (out/scene/'delegated.json').exists():
    states[scene]='delegated_to_unified_versions'
    for stage_name in ['pilot','full']:
     launch=read(out/scene/(stage_name+'_launch.json'))
     if not launch or scene in live:continue
     try:alive=(Path('/proc')/str(launch['pid'])/'cmdline').read_bytes().rstrip(b'\0').split(b'\0')==[x.encode() for x in launch['command']]
     except FileNotFoundError:alive=False
     if alive:
      states[scene]='delegated_prior_render_running';inherited.append(dict(scene=scene,gpu=launch['gpu'],pid=launch['pid'],stage=stage_name))
    continue
   if read(src.parent/'status.json').get('state')!='prepared':continue
   d=read(src);folder=out/scene;folder.mkdir(exist_ok=True);pilot=folder/'pilot_manifest.json'
   if not pilot.exists():
    bundles=d['bundles'];indices=set()
    # Cover each member at early/middle/late supported observations.
    member_indices={}
    for i,b in enumerate(bundles):
     for m in b['members']:
      token=read(Path(m['plan']))['instance_token'];member_indices.setdefault(token,[]).append(i)
    for ii in member_indices.values():indices.update([ii[0],ii[len(ii)//2],ii[-1]])
    write(pilot,dict(d,bundles=[bundles[i] for i in sorted(indices)]));write(folder/'source.json',dict(manifest=str(src),sha256=sha(src)))
   if read(folder/'source.json')['sha256']!=sha(src):states[scene]='source_changed_requires_review';continue
   pe=read(folder/'pilot_exit.json');fe=read(folder/'full_exit.json');approval=read(folder/'approval.json')
   if fe:states[scene]='full_candidates_finished' if fe['returncode']==0 else 'full_failed';continue
   if not pe:stage='pilot';manifest=pilot
   elif pe['returncode']!=0:states[scene]='pilot_failed';continue
   elif approval.get('approved') is True and approval.get('manifest_sha256')==sha(src) and approval.get('pilot_recipe_sha256')==sha(folder/'pilot/recipe.json') and Path(approval.get('review_evidence','')).is_file():stage='full';manifest=src
   elif c.get('admission_mode')=='prepared_and_pilot_pass':
    holds=[q for pattern in ('review*/visual_review.json','review*/final_review.json') for q in folder.glob(pattern) if read(q).get('approved') is False or str(read(q).get('decision','')).startswith('hold')]
    if holds:
     states[scene]='known_issue_held';continue
    stage='full';manifest=src
    write(folder/'admission.json',dict(mode='prepared_and_pilot_pass',manifest_sha256=sha(src),pilot_recipe_sha256=sha(folder/'pilot/recipe.json'),visual_approval=False,training_quality_certified=False,policy='User authorized production with basically ready assets; do not await asset completion or repeated scene review.',updated=time.time()))
   else:states[scene]='awaiting_visual_review';continue
   launch=read(folder/(stage+'_launch.json'))
   if scene not in live and launch:
    proc=Path('/proc')/str(launch['pid'])/'cmdline'
    try:alive=proc.read_bytes().rstrip(b'\0').split(b'\0')==[x.encode() for x in launch['command']]
    except FileNotFoundError:alive=False
    if alive:
     states[scene]='inherited_running';inherited.append(dict(scene=scene,gpu=launch['gpu'],pid=launch['pid'],stage=stage));continue
    result=read(folder/stage/'status.json')
    if result.get('state')=='finished_candidates':
     write(folder/(stage+'_exit.json'),dict(returncode=0,result=result,recovered=True));continue
   states[scene]=stage+'_running' if scene in live else stage+'_queued'
   if scene not in live:pending.append((scene,stage,manifest))
  # Explicit diagnostic jobs share the same per-GPU occupancy and disk guard.
  for request in sorted(list((out/'diagnostic_requests').glob('*.json'))+list((out/'production_delta_requests').glob('*.json'))):
   req=read(request);stage='delta' if request.parent.name=='production_delta_requests' else 'diagnostic';scene=stage+'_'+request.stem;folder=out/scene
   if any(s.replace('-','') in request.stem.replace('-','') for s in scene_holds):continue
   renderer=req.get('renderer','render_object_subsets_v4.py')
   if renderer not in REQUEST_RENDERERS:raise ValueError('Unknown requested renderer')
   requested_renderers[scene]=renderer
   manifest=Path(req['manifest'])
   if not manifest.is_file() or sha(manifest)!=req['manifest_sha256']:
    states[scene]='diagnostic_manifest_changed';continue
   result=read(folder/(stage+'_exit.json'))
   if result:
    if disk_reserve_exit(result,folder/(stage+'.log')):
     import shutil
     if shutil.disk_usage(out).free/2**30<22:
      states[scene]='waiting_for_disk_capacity';continue
     # Keep the original failure evidence. The launch check below still prevents
     # duplicating any inherited live process; rendering resumes verified groups.
     exit_file=folder/(stage+'_exit.json')
     exit_file.rename(folder/(stage+'_disk_reserve_exit_'+str(time.time_ns())+'.json'))
    else:
     states[scene]=stage+'_finished' if result['returncode']==0 else stage+'_failed';continue
   launch=read(folder/(stage+'_launch.json'))
   if scene not in live and launch:
    proc=Path('/proc')/str(launch['pid'])/'cmdline'
    try:alive=proc.read_bytes().rstrip(b'\0').split(b'\0')==[x.encode() for x in launch['command']]
    except FileNotFoundError:alive=False
    if alive:
     states[scene]='inherited_running';inherited.append(dict(scene=scene,gpu=launch['gpu'],pid=launch['pid'],stage=stage));continue
    completed=read(folder/stage/'status.json')
    if completed.get('state')=='finished_candidates':
     write(folder/(stage+'_exit.json'),dict(returncode=0,result=completed,recovered=True));continue
    import shutil
    if inherited_capacity_wait(folder/(stage+'.log'),shutil.disk_usage(out).free/2**30):
     states[scene]='waiting_for_disk_capacity';continue
   states[scene]='diagnostic_running' if scene in live else 'diagnostic_queued'
   folder.mkdir(exist_ok=True)
   if scene not in live:pending.append((scene,stage,manifest))
  # A finite coverage-priority list advances ready underrepresented scenes;
  # within each tier keep oldest-request-first ordering. Never preempt live jobs.
  priority_file=c.get('coverage_priority_file')
  priority_scenes=set(read(Path(priority_file)).get('scenes',[])) if priority_file else set()
  def request_order(job):
   scene,stage,_=job
   if stage in ['delta','diagnostic']:
    directory='production_delta_requests' if stage=='delta' else 'diagnostic_requests'
    path=out/directory/(scene.removeprefix(stage+'_')+'.json')
    actual_scene=read(path).get('scene')
    return (0 if stage=='delta' else 1,0 if actual_scene in priority_scenes else 1,path.stat().st_mtime_ns,scene)
   return (2,0 if scene in priority_scenes else 1,0,scene)
  pending.sort(key=request_order)
  try:mem=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,memory.used','--format=csv,noheader,nounits'],text=True,timeout=20)
  except (subprocess.SubprocessError,OSError) as error:
   write(out/'poll_error.json',dict(updated=time.time(),error=str(error)));time.sleep(15);continue
  used={int(x.split(',')[0]):int(x.split(',')[2]) for x in mem.splitlines()};free={int(x.split(',')[0]):int(x.split(',')[1]) for x in mem.splitlines()};occupied={e['gpu'] for e in live.values()}|{e['gpu'] for e in inherited}
  import shutil
  if shutil.disk_usage(out).free/2**30>=20:
   for gpu in c['gpus']:
    owned=sum(e['gpu']==gpu for e in live.values())+sum(e['gpu']==gpu for e in inherited)
    if not pending or not gpu_can_accept(owned,free.get(gpu,0),used.get(gpu,0),c.get('max_scenes_per_gpu',1),c.get('minimum_free_gpu_mib',30000)):continue
    scene,stage,manifest=pending.pop(0);dest=out/scene/stage
    if stage=='delta' and not (out/scene/'delta_launch.json').exists():
     manifest,requested_renderers[scene]=prepare_delta_launch(out/'production_delta_requests'/(scene.removeprefix('delta_')+'.json'),out/scene)
    if (dest/'recipe.json').exists() and not (out/scene/(stage+'_launch.json')).exists():raise RuntimeError('Unowned render directory')
    cmd=[c['scene_python'],'-u',str(tools/requested_renderers.get(scene,'render_object_subsets_v4.py')),'--manifest',str(manifest),'--output',str(dest),'--source',c['source'],'--hasim',c['hasim'],'--seed',str(c['seed']),'--additional-subsets',str(c['additional_subsets']),'--minimum-free-gib','20','--local-edit-envelope']
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MAX_JOBS='2',PYTHONPATH=c['source'],TORCH_EXTENSIONS_DIR=c['torch_extensions']);env['PATH']=str(Path(c['scene_python']).parent)+os.pathsep+env['PATH']
    log=(out/scene/(stage+'.log')).open('a');p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env);live[scene]=dict(p=p,log=log,gpu=gpu,stage=stage,dest=dest)
    write(out/scene/(stage+'_launch.json'),dict(pid=p.pid,gpu=gpu,command=cmd,started=time.time()))
  write(out/'status.json',dict(pid=os.getpid(),updated=time.time(),states=states,inherited=inherited,active=[dict(scene=s,pid=e['p'].pid,gpu=e['gpu'],stage=e['stage']) for s,e in live.items()],policy='Persistent polling; admission follows configured mode, explicit known issues remain held; rendering does not certify training quality.'))
  time.sleep(15)
if __name__=='__main__':main()
