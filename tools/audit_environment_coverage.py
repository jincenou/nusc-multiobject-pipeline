"""Stage-by-stage environment coverage using explicit official description labels.
Unlabelled descriptions are not claimed to be clear weather. No visual classification.
"""
import json,pathlib,collections,sys,time,hashlib
ROOT=pathlib.Path(__file__).resolve().parents[1];R=ROOT/'experiments/full_frame_20261124';RAW=pathlib.Path('/mnt/public_data/nuScenes/v1.0-trainval');H=pathlib.Path('/mnt/ojc/workplace2/harm_data_v2/production');OUT=R/'environment_coverage_20261126';OUT.mkdir(exist_ok=True)
from audit_published_temporal_contract import array_records

def read(p):return json.loads(p.read_text())
def label(description):
 s=description.lower();night='night' in s;after='after rain' in s;rain='rain' in s
 return 'night_after_rain' if night and after else 'rainy_night' if night and rain else 'night' if night else 'after_rain' if after else 'rain' if rain else 'not_explicitly_labelled'
inv=read(R/'all_existing_preparation_20261126/inventory.json');excluded=set(read(ROOT/'config/local.legacy_bound_reuse_preparation_v3.json')['excluded_scenes']);scope=set(inv['scenes'])-excluded
scenes={s['name']:s for s in read(RAW/'scene.json')};samples={s['token']:s['scene_token'] for s in read(RAW/'sample.json')};name={s['token']:s['name'] for s in scenes.values()};categories={c['token']:c['name'] for c in read(RAW/'category.json')};instances={i['token']:categories[i['category_token']] for i in read(RAW/'instance.json')}
rows={s:dict(scene=s,environment=label(scenes[s]['description']),description=scenes[s]['description'],log_token=scenes[s]['log_token'],raw_priority_instances=set(),library_rigid_assets=set(),inventory_human_assets=set(),prepared_instances=set(),published_instances=set(),published_groups=0,published_exposures=set()) for s in scope}
for a in array_records(RAW/'sample_annotation.json'):
 s=name[samples[a['sample_token']]];cat=instances[a['instance_token']]
 if s in rows and (cat.startswith(('vehicle.car','vehicle.truck','vehicle.bus','human.pedestrian')) or cat in ('movable_object.barrier','movable_object.trafficcone')):rows[s]['raw_priority_instances'].add(a['instance_token'])
catpath=pathlib.Path('/mnt/ojc/workplace1/asset_library/manifests/asset_library_rigid.json')
for a in read(catpath)['assets']:
 s=a.get('provenance',{}).get('scene_id')
 if s in rows and a.get('status') not in ('reject','rejected','deleted') and (catpath.parent.parent/a['source_path']).is_file():rows[s]['library_rigid_assets'].add(a['uid'])
for a in inv['assets']:
 if a['scene'] in rows and a['kind']=='human' and a.get('payload_present'):rows[a['scene']]['inventory_human_assets'].add(a['asset_id'])
seen=set()
for p in (R/'unified_prepared_versions_20261126/scenes').glob('*/latest.json'):
 s=p.parent.name
 if s not in rows:continue
 for bundle in read(pathlib.Path(read(p)['manifest']))['bundles']:
  for m in bundle['members']:
   if m['plan'] in seen:continue
   seen.add(m['plan']);a=read(pathlib.Path(m['plan']));rows[s]['prepared_instances'].add(a['instance_token'])
dataset=(H/'current').resolve();groupfile=H/'training_indexes'/dataset.name/'groups.jsonl'
for line in groupfile.open():
 g=json.loads(line);s=g['scene']
 if s not in rows:raise ValueError('Published scene outside authorized scope: '+s)
 rows[s]['published_groups']+=1;rows[s]['published_instances'].update(g['members']);rows[s]['published_exposures'].update(o['exposure_id'] for o in g['observations'])
summary={}
for env in sorted({r['environment'] for r in rows.values()}):
 subset=[r for r in rows.values() if r['environment']==env];d=dict(selected_scenes=len(subset),selected_logs=len({r['log_token'] for r in subset}))
 for stage in ['raw_priority_instances','library_rigid_assets','inventory_human_assets','prepared_instances','published_instances']:
  d[stage]=sum(len(r[stage]) for r in subset);d[stage+'_scenes']=sum(bool(r[stage]) for r in subset);d[stage+'_logs']=len({r['log_token'] for r in subset if r[stage]})
 d['published_groups']=sum(r['published_groups'] for r in subset);d['published_exposure_pairs']=sum(len(r['published_exposures']) for r in subset);summary[env]=d
serial=[]
for r in rows.values():serial.append({k:sorted(v) if isinstance(v,set) else v for k,v in r.items()})
report=dict(updated=time.time(),dataset=str(dataset),authorized_selected_scenes=len(scope),excluded_scenes=sorted(excluded),raw_split_scene_labels=dict(collections.Counter(label(s['description']) for s in scenes.values())),summary=summary,scenes=sorted(serial,key=lambda r:r['scene']),policy='Environment labels derive only from explicit official scene descriptions; after-rain separate from active-rain labels. Unlabelled is not verified clear weather. Library assets are records with payloads, not usable unique instances. Prepared/published counts deduplicate scene-instance. Published groups are six-camera groups; exposure pairs deduplicate exposure_id. Human inventory is a snapshot; prepared and published reflect current manifests.')
(OUT/'coverage.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(selected_scenes=len(scope),summary=summary),indent=2))
