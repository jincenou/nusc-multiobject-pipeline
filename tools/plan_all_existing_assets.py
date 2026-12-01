"""Account for every known existing asset; enqueue only unprocessed verified payloads."""
import csv,json,hashlib
from collections import Counter
from pathlib import Path
from full_frame_inventory import HISTORICAL_EXCLUSIONS
ROOT=Path(__file__).resolve().parents[1]; R=ROOT/'experiments/full_frame_20261124'
def read(p):return json.loads(p.read_text())
def write(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,indent=2)+'\n')
def main():
 out=R/'all_existing_preparation_20261126';out.mkdir(exist_ok=True)
 sources=[R/'inventory_reuse_v2/inventory_222.json',R/'inventory_reuse_v2/inventory.json',R/'reuse_pairs_all_v2/inventory.json',R/'eight_gpu_preparation_20261125/inventory.json',R/'remaining_scene_preparation_20261126/inventory.json']
 byid={};scenes={x['scene'] for x in read(sources[0])['scenes']}
 weather=R/'extensions/complex_environment30_20261125'
 for row in csv.DictReader((weather/'selection/scene_plan.csv').open(encoding='utf-8-sig')):
  scenes.add(row.get('scene') or row.get('scene_id') or row.get('scene_name'))
 for src in sources:
  for a in read(src)['assets']:byid[(a['kind'],a['asset_id'])]=dict(a,inventory_origin=str(src))
 # Include current library entries absent from historical inventories, even if unresolved.
 library=Path('/mnt/ojc/workplace1/asset_library')
 for a in read(library/'manifests/asset_library_rigid.json')['assets']:
  key=('rigid',a['uid'])
  if key in byid:continue
  p=a.get('provenance',{});s=p.get('source',{})
  byid[key]=dict(kind='rigid',asset_id=a['uid'],scene=p.get('scene_id') or s.get('scene_id'),instance_token=p.get('instance_token') or s.get('instance_token'),asset_path=str(library/a['source_path']),identity_verified=False,category=a['category'],errors=['current_library_entry_requires_identity_binding'],inventory_origin='current_library')
 # Generated packages are accounted for; only verified native bindings can enter preparation.
 for p in weather.glob('asset_batch_v1/**/vehicle_packages/*/asset.json'):
  a=read(p);prov=a['provenance'];s=prov['source'];key=('rigid',a['uid']);verified=s.get('production_identity',{}).get('status')=='matched'
  if key in byid and byid[key].get('identity_verified'):continue
  byid[key]=dict(kind='rigid',asset_id=a['uid'],scene=prov['scene_id'],instance_token=prov['instance_token'],asset_path=str(p.parent/'canonical.ply'),identity_verified=verified,heading_verified=a['canonical'].get('heading_verified',False),category=a['category'],inventory_origin=str(p))
 attempts={}
 for name in ['eight_gpu_preparation_20261125','remaining_scene_preparation_20261126']:
  for p in (R/name/'scenes').glob('*/status.json'):
   status=read(p)
   for a in status.get('rejected_assets',[]):attempts[a['asset_id']]=dict(state='previous_preparation_failed',reason=a.get('error'),evidence=str(p))
  for p in (R/name/'scenes').glob('*/assets/*/admission.json'):
   a=read(p);attempts[a['asset']['asset_id']]=dict(state='previous_prepared' if a.get('prepared_groups',0)>0 else 'previous_no_supported_groups',evidence=str(p))
 records=[];pending=[]
 for a in byid.values():
  if a['scene'] in HISTORICAL_EXCLUSIONS:state=dict(state='excluded_scene')
  elif not Path(a['asset_path']).is_file():state=dict(state='payload_missing')
  elif a['scene'] not in scenes:state=dict(state='outside_scope_or_scene_unresolved')
  elif not a.get('identity_verified'):state=dict(state='identity_binding_pending')
  elif a['asset_id'] in attempts:state=attempts[a['asset_id']]
  else:state=dict(state='needs_preparation');pending.append(a)
  records.append(dict(asset=a,**state))
 checkpoints=[]
 for base in [R/'models',weather/'models']:
  for p in base.glob('*/splatad/reconstruction/nerfstudio_models/step-000030000.ckpt'):
   config=p.parent.parent/'config.yml'
   if config.exists():checkpoints.append(dict(scene=p.parents[3].name,path=str(p),config=str(config),step=30000))
 # Older original batches have additional valid model locations already recorded.
 for src in sources:
  for c in read(src)['checkpoints']:
   if Path(c['path']).is_file() and not any(x['path']==c['path'] for x in checkpoints):checkpoints.append(c)
 inventory=dict(assets=pending,checkpoints=checkpoints,scenes=sorted(s for s in scenes if s),scope='Existing 222 + 30; prior preparation reused; no regeneration')
 write(out/'inventory.json',inventory);write(out/'coverage.json',dict(counts=dict(Counter(r['state'] for r in records)),records=records,scope_scenes=sorted(s for s in scenes if s)))
 config=read(ROOT/'config/local.remaining_scene_preparation_20261126.json')
 config.update(run_root=str(out),inventory=str(out/'inventory.json'),gpus=[2,3,4,5,6,7],prepare_only=True,exclusive_gpu=False,allow_single_clear=True,excluded_scenes=sorted(HISTORICAL_EXCLUSIONS),require_scene_asset_readiness=False)
 write(ROOT/'config/local.all_existing_preparation_20261126.json',config)
 print(json.dumps(dict(coverage=dict(Counter(r['state'] for r in records)),pending=len(pending),checkpoints=len(checkpoints),scope_scenes=len(scenes))))
if __name__=='__main__':main()
