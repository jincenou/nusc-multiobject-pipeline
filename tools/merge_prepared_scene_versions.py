"""Freeze merged per-scene assets without changing existing plans or rendered outputs."""
import argparse,hashlib,json,time,fcntl
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from object_subsets import capture_signature

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
def merge(paths, prefer_existing_instances=False):
 groups={};sources=[];base=None;native=None;plans={};settings=None;owners={};alternatives=set();reviews={}
 ordered_paths=list(map(Path,paths)) if prefer_existing_instances else sorted(map(Path,paths))
 for path in ordered_paths:
  spec=read(path);cache=Path(spec['captures']);meta=read(cache.with_suffix('').with_suffix('.json'))
  identity={k:meta[k] for k in ['scene','checkpoint','step','train_from_world','time_offset','sensor_ids']}
  if native is not None and identity!=native:raise ValueError('Conflicting checkpoint/camera coordinate systems')
  native=identity
  if not cache.is_file() or not Path(meta['checkpoint']).is_file():raise ValueError('Missing captures or checkpoint')
  if base is None:base=spec
  if settings is not None and settings!=spec['motion_export']:raise ValueError('Conflicting human export runtime')
  settings=spec['motion_export'];sources.append(dict(path=str(path.resolve()),sha256=sha(path)))
  for review in spec.get('preparation_reviews',[]):
   if sha(review['path'])!=review['sha256']:raise ValueError('Changed preparation review evidence')
   reviews[(review['path'],review['sha256'])]=review
  for bundle in spec['bundles']:
   signature=None
   for member in bundle['members']:
    p=Path(member['plan']);plan=read(p);current=capture_signature(plan)
    if signature is not None and current!=signature:raise ValueError('Different exposures inside source bundle')
    signature=current;key=json.dumps(current);token=plan['instance_token'];digest=sha(p)
    if prefer_existing_instances:
     owner=owners.setdefault(token,str(path))
     if owner!=str(path):
      alternatives.add((token,owner,str(path)))
      continue
    target=groups.setdefault(key,{'signature':current,'members':{}})
    previous=target['members'].get(token)
    if previous and sha(previous['plan'])!=digest:raise ValueError('Conflicting plans for same instance/exposure')
    target['members'][token]=member;plans[str(p.resolve())]=digest
 if base is None:raise ValueError('No prepared inputs')
 ordered=sorted(groups.values(),key=lambda x:(min(v[2] for v in x['signature']),x['signature']))
 result=dict(base,bundles=[dict(members=[g['members'][t] for t in sorted(g['members'])]) for g in ordered])
 if reviews:result['preparation_reviews']=list(reviews.values())
 evidence=dict(scene=native['scene'],native_identity=native,sources=sources,plans=plans,
  capture_groups=len(ordered),unique_instances=sorted({t for g in ordered for t in g['members']}),
  multiobject_groups=sum(len(g['members'])>1 for g in ordered),
  mixed_human_rigid_groups=sum({m['kind'] for m in g['members'].values()}=={'human','rigid'} for g in ordered),
  contract='Plans retain original six exposure timestamps; no retiming or extrapolation; final visibility is determined by rendering',
  production_started=False,quality_certified=False)
 if alternatives:
  evidence['instance_version_choices']=[dict(instance_token=t,selected_source=a,alternative_source=b) for t,a,b in sorted(alternatives)]
  evidence['instance_version_policy']='Configured source order: reuse existing per-instance trajectory; alternatives preserved but never mix versions across frames'
 return result,evidence

def scan(roots,output,excluded):
 scenes={};skipped=[]
 for root in roots:
  for path in sorted((root/'scenes').glob('*/manifest.json')):
   scene=path.parent.name
   if scene in excluded:continue
   status=path.parent/'status.json'
   if not status.exists() or read(status).get('state')!='prepared':continue
   if not read(path).get('bundles'):
    skipped.append(dict(scene=scene,source=str(path),reason='Empty prepared manifest is not production ready'));continue
   holds=[p for p in (root/'continuation'/scene).glob('review*/visual_review.json') if read(p).get('approved') is False]
   if holds:skipped.append(dict(scene=scene,source=str(path),reason='Known visual issue in this source asset set'));continue
   scenes.setdefault(scene,[]).append(path)
 rows=[]
 for scene,paths in sorted(scenes.items()):
  try:
   try:
    manifest,evidence=merge(paths)
   except ValueError as conflict:
    if str(conflict)!='Conflicting plans for same instance/exposure':raise
    manifest,evidence=merge(paths,prefer_existing_instances=True)
   from tools.scene_heading_overrides import apply
   manifest,heading_proofs=apply(manifest,scene,output)
   if heading_proofs:
    evidence['heading_overrides']=heading_proofs
    evidence['plans']={str(Path(m['plan']).resolve()):sha(m['plan']) for b in manifest['bundles'] for m in b['members']}
   version=hashlib.sha256(json.dumps(evidence,sort_keys=True).encode()).hexdigest()[:20];dest=output/'scenes'/scene/'versions'/version
   if not (dest/'manifest.json').exists():write(dest/'manifest.json',manifest);write(dest/'evidence.json',evidence)
   write(output/'scenes'/scene/'latest.json',dict(version=version,manifest=str((dest/'manifest.json').resolve()),manifest_sha256=sha(dest/'manifest.json')))
   rows.append(dict(scene=scene,version=version,groups=evidence['capture_groups'],instances=len(evidence['unique_instances']),multiobject_groups=evidence['multiobject_groups'],mixed_groups=evidence['mixed_human_rigid_groups']))
  except (ValueError,KeyError,OSError) as e:skipped.append(dict(scene=scene,reason=str(e)))
 write(output/'status.json',dict(updated=time.time(),ready=rows,held=skipped,production_started=False,
  next_step='Validate versioned delta combinations and enqueue production; existing renders remain untouched'))
 return rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--roots',nargs='+',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--watch',action='store_true');a=p.parse_args()
 from full_frame_inventory import HISTORICAL_EXCLUSIONS
 a.output.mkdir(parents=True,exist_ok=True)
 with (a.output/'.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   rows=scan(a.roots,a.output,set(HISTORICAL_EXCLUSIONS));print(json.dumps(dict(scenes=len(rows),mixed_groups=sum(r['mixed_groups'] for r in rows))),flush=True)
   if not a.watch:break
   time.sleep(60)
if __name__=='__main__':main()
