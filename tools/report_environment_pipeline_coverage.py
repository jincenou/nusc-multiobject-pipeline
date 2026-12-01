"""Measure description-based environment coverage at each dataset stage."""
import json,csv,time
from pathlib import Path
from collections import defaultdict
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'experiments/full_frame_20261124';RAW=Path('/mnt/public_data/nuScenes/v1.0-trainval')
def read(p):return json.loads(Path(p).read_text())
def environment(description):
 d=description.lower();night='night' in d;rain='rain' in d
 return 'night_rain_related' if night and rain else 'night' if night else 'rain_related' if rain else 'other_or_unspecified'
def production_stages(roots):
 """Count unique recorded groups, not repeated versions or six camera files."""
 queued=defaultdict(set);rendered=defaultdict(set);rendered_instances=defaultdict(set)
 for root in roots:
  continuation=root/'continuation'
  for request in (continuation/'production_delta_requests').glob('*.json'):
   req=read(request);folder=continuation/('delta_'+request.stem)/'delta'
   status=read(folder/'status.json') if (folder/'status.json').exists() else {}
   if status.get('state')!='finished_candidates':queued[req['scene']].add(str(request))
  for stage in ('full','delta'):
   for audit in continuation.glob('*/'+stage+'/groups/*/audit.json'):
    a=read(audit);scene=a['scene'];rendered[scene].add(audit.parent.name)
    rendered_instances[scene].update(a['instance_tokens'])
 return queued,rendered,rendered_instances
def main():
 out=R/'environment_pipeline_coverage_20261126';out.mkdir(exist_ok=True)
 scene_rows=read(RAW/'scene.json');scenes={x['name']:x for x in scene_rows};tokens={x['token']:x['name'] for x in scene_rows}
 scope=set(read(R/'all_existing_preparation_20261126/coverage.json')['scope_scenes'])
 from full_frame_inventory import HISTORICAL_EXCLUSIONS
 scope-=set(HISTORICAL_EXCLUSIONS)
 samples={x['token']:tokens[x['scene_token']] for x in read(RAW/'sample.json')}
 categories={x['token']:x['name'] for x in read(RAW/'category.json')}
 instances={x['token']:categories[x['category_token']] for x in read(RAW/'instance.json')}
 raw_objects=defaultdict(set)
 for row in read(RAW/'sample_annotation.json'):
  scene=samples[row['sample_token']];kind=instances[row['instance_token']]
  if kind.startswith(('vehicle.','human.pedestrian.')) or kind in ['movable_object.barrier','movable_object.trafficcone']:
   raw_objects[scene].add(row['instance_token'])
 existing=defaultdict(set);unresolved=defaultdict(set)
 for row in read(R/'all_existing_preparation_20261126/coverage.json')['records']:
  a=row['asset'];scene=a['scene']
  if scene not in scope or not Path(a['asset_path']).is_file():continue
  if a.get('identity_verified'):existing[scene].add(a['instance_token'])
  else:unresolved[scene].add(a['asset_id'])
 prepared=defaultdict(set);planned_groups=defaultdict(int)
 for latest in (R/'unified_prepared_versions_20261126').glob('scenes/*/latest.json'):
  scene=latest.parent.name
  if scene not in scope:continue
  spec=read(read(latest)['manifest']);planned_groups[scene]=len(spec['bundles'])
  for bundle in spec['bundles']:
   for m in bundle['members']:prepared[scene].add(read(m['plan'])['instance_token'])
 queued,rendered,rendered_instances=production_stages([R/'eight_gpu_preparation_20261125',R/'remaining_scene_preparation_20261126'])
 published=defaultdict(set);group_count=defaultdict(int);exposure_count=defaultdict(int)
 current=Path('/mnt/ojc/workplace2/harm_data_v2/production/current').resolve()
 for line in (current/'metadata/groups.jsonl').open():
  a=json.loads(line);group_count[a['scene']]+=1
  # Explicit scene and group counts avoid treating adjacent frames as independent coverage.
 for line in (current/'metadata/exposures.jsonl').open():
  a=json.loads(line);exposure_count[a['scene']]+=1;published[a['scene']].update(a['instance_tokens'])
 rows=[]
 for scene in sorted(scope):
  s=scenes[scene];rows.append(dict(scene=scene,log_token=s['log_token'],environment=environment(s['description']),description=s['description'],raw_candidate_instances=len(raw_objects[scene]),existing_bound_instances=len(existing[scene]),unresolved_existing_records=len(unresolved[scene]),prepared_instances=len(prepared[scene]),planned_capture_groups=planned_groups[scene],pending_or_running_delta_requests=len(queued[scene]),rendered_candidate_groups=len(rendered[scene]),rendered_candidate_instances=len(rendered_instances[scene]),published_instances=len(published[scene]),published_groups=group_count[scene],published_exposure_pairs=exposure_count[scene]))
 summaries=[]
 for env in ['night_rain_related','night','rain_related','other_or_unspecified']:
  relevant=[r for r in rows if r['environment']==env];original=[s for s in scene_rows if environment(s['description'])==env]
  summaries.append(dict(environment=env,raw_dataset_scenes=len(original),raw_dataset_logs=len({s['log_token'] for s in original}),scoped_scenes=len(relevant),scoped_logs=len({r['log_token'] for r in relevant}),scenes_with_bound_assets=sum(r['existing_bound_instances']>0 for r in relevant),scenes_prepared=sum(r['prepared_instances']>0 for r in relevant),scenes_published=sum(r['published_groups']>0 for r in relevant),**{key:sum(r[key] for r in relevant) for key in ['raw_candidate_instances','existing_bound_instances','unresolved_existing_records','prepared_instances','planned_capture_groups','published_instances','published_groups','published_exposure_pairs']}))
  summaries[-1].update(scenes_with_rendered_candidates=sum(r['rendered_candidate_groups']>0 for r in relevant),scenes_pending_or_running=sum(r['pending_or_running_delta_requests']>0 for r in relevant),rendered_candidate_groups=sum(r['rendered_candidate_groups'] for r in relevant),rendered_candidate_instances=sum(r['rendered_candidate_instances'] for r in relevant),prepared_logs=len({r['log_token'] for r in relevant if r['prepared_instances']}),published_logs=len({r['log_token'] for r in relevant if r['published_groups']}))
 report=dict(updated=time.time(),classification='Scene-description keyword proxy only. Rain-related may include before/after rainfall. No fog/extreme-weather inference; no per-frame visual weather certification.',scope_scenes=len(scope),excluded_scenes=HISTORICAL_EXCLUSIONS,production_version=current.name,summary=summaries,limitations=['Raw annotated candidates are not quality-approved assets.','Existing asset stage uses the frozen all-existing coverage registry plus current file presence; newly generated packages not fully catalogued may be absent.','Prepared stage is the latest merged immutable version, not final insertion approval.','Published counts describe current unified dataset only; candidate renders are not counted as published.'],scenes=rows)
 (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
 with (out/'scenes.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 print(json.dumps(summaries,indent=2))
if __name__=='__main__':main()
