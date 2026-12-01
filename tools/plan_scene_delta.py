"""Retain verified existing groups and plan only missing exact object combinations."""
import argparse,hashlib,json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from object_subsets import capture_signature
from temporal_subsets import plan_temporal_subsets
from render_object_subsets_v4 import canonical,sha,verified
from tools.retired_group import retirement

def read(p):return json.loads(Path(p).read_text())
def prior_render_finished(status):
 # Individual failures do not invalidate completed, hash-verified groups.
 # Running/waiting batches must never be reused while their files can change.
 return status.get('state') in {'finished_candidates', 'finished_with_failures'}

def build(manifest,previous,output,seed=20261125,budget=4,combination_policy=None):
 if output.exists():raise ValueError('Delta output must be a new immutable directory')
 spec=read(manifest)
 combination_policy=combination_policy or spec.get('combination_policy','legacy_subsets')
 meta=read(Path(spec['captures']).with_suffix('').with_suffix('.json'));scene=meta['scene'];checkpoint_sha=sha(meta['checkpoint']);config_sha=sha(Path(meta['checkpoint']).parent.parent/'config.yml')
 old={};old_proofs=[];prior_failures=[]
 for root in previous:
  status=read(root/'status.json')
  if not prior_render_finished(status):raise ValueError('Prior render must finish before delta planning')
  if status.get('counters',{}).get('failed'):
   prior_failures.append(dict(root=str(root.resolve()),failed_groups=status['counters']['failed'],policy='Only completed hash-verified groups retained; failed groups are not accepted'))
  for p in sorted((root/'groups').glob('*/audit.json')):
   if retirement(p) is not None:continue
   a=read(p);r=a['recipe'];i=r['scene_identity']
   if r['scene']!=scene or i['checkpoint_sha256']!=checkpoint_sha or i['config_sha256']!=config_sha or not i.get('local_edit_envelope'):raise ValueError('Prior output belongs to different scene/supervision geometry')
   if not verified(p.parent,r):raise ValueError('Changed prior output: '+str(p))
   key=canonical(dict(exposures=r['exposures'],members=r['members']));old[key]=dict(audit=str(p.resolve()),sha256=sha(p));old_proofs.append(old[key])
 inputs=[];byid={}
 for b in spec['bundles']:
  plans=[read(m['plan']) for m in b['members']];signatures=[capture_signature(p) for p in plans]
  if any(s!=signatures[0] for s in signatures):raise ValueError('Mixed exposures')
  cid=canonical(dict(scene=scene,exposures=signatures[0]));byid[cid]=(b,signatures[0])
  inputs.append(dict(capture_id=cid,timestamp_us=min(v[2] for v in signatures[0]),supported_instances=sorted(p['instance_token'] for p in plans)))
 rows=plan_temporal_subsets(inputs,scene=scene,seed=seed,additional_budget=budget,max_gap_us=600000,combination_policy=combination_policy)
 retained=[];pending=0;bundles=[]
 for row in rows:
  b,signature=byid[row['capture_id']];members={read(m['plan'])['instance_token']:m for m in b['members']};wanted=[]
  for subset in row['subsets']:
   evidence={}
   for token in subset:
    m=members[token];motion=Path(m['motion'])/'manifest.json'
    evidence[token]=dict(plan_sha256=sha(m['plan']),motion_sha256=sha(motion) if motion.exists() else None)
   key=canonical(dict(exposures=signature,members=evidence))
   if key in old:retained.append(old[key])
   else:wanted.append(list(subset));pending+=1
  bundles.append(dict(b,requested_subsets=wanted))
 output.mkdir(parents=True)
 (output/'manifest.json').write_text(json.dumps(dict(spec,bundles=bundles,combination_policy=combination_policy),indent=2)+'\n')
 report=dict(scene=scene,source_manifest=str(manifest.resolve()),source_sha256=sha(manifest),seed=seed,additional_subsets=budget,retained=retained,retained_groups=len(retained),new_groups=pending,prior_group_count=len(old_proofs),policy='Retained outputs keep original temporal metadata and renderer version. Only exact exposure, plan and motion matches reused; input/target files verified. No quality certification.')
 report['prior_failures']=prior_failures
 report['combination_policy']=combination_policy
 (output/'delta.json').write_text(json.dumps(report,indent=2)+'\n');return report
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--previous-render',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--combination-policy',choices=['legacy_subsets','all_eligible_once']);a=p.parse_args();r=build(a.manifest,a.previous_render,a.output,combination_policy=a.combination_policy);print(json.dumps({k:r[k] for k in ['scene','retained_groups','new_groups']}))
