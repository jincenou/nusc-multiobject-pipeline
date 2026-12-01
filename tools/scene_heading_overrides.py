"""Apply reviewed per-asset half-turns to new immutable scene plans."""
import hashlib,json,copy
from pathlib import Path

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 text=json.dumps(d,indent=2)+'\n'
 if p.exists():
  if p.read_text()!=text:raise ValueError('Immutable heading output changed')
 else:p.write_text(text)

def apply(manifest,scene,output):
 registry=output/'heading_overrides.json'
 if not registry.exists():return manifest,[]
 overrides=[r for r in read(registry) if r['scene']==scene]
 if not overrides:return manifest,[]
 result=copy.deepcopy(manifest);proof=[]
 for rule in overrides:
  if rule['yaw_degrees']!=180 or sha(rule['review'])!=rule['review_sha256'] or read(rule['review']).get('approved') is not True:
   raise ValueError('Heading correction lacks matching reviewed evidence')
  matched=0
  for b in result['bundles']:
   for member in b['members']:
    plan=read(member['plan'])
    if plan['instance_token']!=rule['instance_token'] or plan.get('asset_id')!=rule['asset_id']:continue
    if member['kind']!='rigid' or plan.get('heading_override'):raise ValueError('Invalid or duplicate heading correction')
    source=Path(member['plan']);digest=sha(source);dest=output/'corrected_plans'/digest
    for row in plan['rows']:
     matrix=row['world_from_native']
     # Local Z half-turn: preserve translation, scale, exposure and box trajectory.
     for i in range(4):
      matrix[i][0]=-matrix[i][0];matrix[i][1]=-matrix[i][1]
    plan['heading_override']=dict(yaw_degrees=180,source_plan=str(source),source_plan_sha256=digest,review=rule['review'],review_sha256=rule['review_sha256'])
    new=dest/'plan.json';put(new,plan)
    motion=read(Path(member['motion'])/'manifest.json');motion['plan_sha256']=sha(new)
    put(dest/'motion/manifest.json',motion)
    member.update(plan=str(new.resolve()),motion=str((dest/'motion').resolve()));matched+=1
  proof.append(dict(rule=rule,matched_plans=matched))
 return result,proof
