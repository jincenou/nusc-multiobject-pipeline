"""Bind completed fresh assets to supported native captures, once per object."""
import argparse
from collections import Counter
import fcntl
import gc
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.source_screening_state import read,write,sha,reserve
from tools.freeze_reviewed_supplement import batch_deferrals
from tools.native_support_selection import effective_native_root


def plan(batch,captures_path,readiness_path,output,prior_statuses=()):
    if batch.parent.name=='generation_batches' and captures_path.parent==readiness_path.parent:
        selected=effective_native_root(batch.parent.parent,captures_path.parent)
        if selected!=captures_path.parent.resolve():
            captures_path=selected/'captures.json';readiness_path=selected/'native_readiness.json'
    captures={r['capture_id']:r for r in read(captures_path)['captures']}
    readiness=read(readiness_path)['captures'];held=batch_deferrals(batch)
    previous={}
    for p in prior_statuses:
        status=read(p)
        if status.get('state')!='completed':raise ValueError('Prior binding attempt must be terminal before expanding support')
        for row in status.get('outcomes',[]):
            previous[row['instance_token']]=dict(outcome=row,evidence=dict(path=str(p),sha256=sha(p)))
    packages=[]
    for p in sorted((batch/'vehicle_packages').glob('*/asset.json')):
        a=read(p);token=a['provenance']['instance_token']
        if token not in held and token not in previous:packages.append((token,a['provenance']['scene_id'],p,a))
    tokens={t for t,s,p,a in packages}
    readiness_score={r['capture_id']:len((set(r['members'])&tokens)-set(r['native_missing'])-set(r['native_interval_unsupported'])) for r in readiness}
    tasks=[];deferred=[];native_cache={}
    for token,scene,p,a in packages:
        candidates=[r for r in readiness if r['scene']==scene and token in r['members']
            and token not in r['native_missing'] and token not in r['native_interval_unsupported']]
        if not candidates:
            deferred.append(dict(instance_token=token,scene=scene,state='deferred_native_support_missing',
                reason='No supported native actor in the currently source-admitted captures; input and generated package retained.',
                evidence=dict(path=str(readiness_path),sha256=sha(readiness_path))))
            continue
        target=min(candidates,key=lambda r:(bool(r['prior_publication']),-readiness_score[r['capture_id']],
            abs(captures[r['capture_id']]['timestamp_us']-a['provenance']['source']['timestamp_us'])))
        ref=target['native'];path=Path(ref['path'])
        if str(path) not in native_cache:
            assert sha(path)==ref['sha256'],'Native proof changed'
            native_cache[str(path)]=read(path)
        native=native_cache[str(path)]
        actor=next(x for x in native['actors'] if x['instance_token']==token)
        assert actor['gaussians']>0
        frame=captures[target['capture_id']]
        times=[e['timestamp_us']/1e6-native['time_offset'] for e in frame['exposures']]
        assert min(times)>=min(actor['timestamps'])-1e-5 and max(times)<=max(actor['timestamps'])+1e-5
        assert Path(target['captures']).is_file() and Path(native['checkpoint']).is_file()
        tasks.append(dict(instance_token=token,scene=scene,package=str(p),package_sha256=sha(p),
            target=target,frame=frame,output=str(output/token)))
    return dict(batch=str(batch),captures=dict(path=str(captures_path),sha256=sha(captures_path)),
        readiness=dict(path=str(readiness_path),sha256=sha(readiness_path)),
        generation_cohort=read(batch/'asset_routes.json')['generation_cohort'],
        tasks=tasks,deferred=deferred,excluded_existing_issues=list(held.values()),previous_binding_attempts=previous,
        counts=dict(usable_packages=len(packages),native_supported=len(tasks),native_missing=len(deferred)),
        legacy_asset_lookup=False)


def run(plan_path,output):
    from tools.prepare_rigid_pilot import prepare_one,parser
    config=read(plan_path);output.mkdir(parents=True,exist_ok=True)
    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (output/'status.json').exists():raise ValueError('Existing binding attempt; inspect it instead of restarting')
        shared={};last_scene=None;objects=[];checks=[];outcomes=[]
        for task in sorted(config['tasks'],key=lambda t:(t['scene'],t['instance_token'])):
            token=task['instance_token'];out=Path(task['output']);package=Path(task['package'])
            if task['scene']!=last_scene:
                shared.clear();gc.collect();last_scene=task['scene']
            try:
                reserve(output,minimum_gib=5.5)
                assert sha(package)==task['package_sha256'],'Frozen package changed'
                if token in batch_deferrals(Path(config['batch'])):raise ValueError('New explicit issue hold before binding')
                assert not out.exists(),'Existing per-object binding is not a fresh attempt'
                source=read(package)['provenance']['source'];frame=task['frame']
                camera='CAM_'+source['camera_name'].upper();exposure=next(e for e in frame['exposures'] if e['camera']==camera)
                args=['--asset',str(package.parent/'canonical.ply'),'--captures',task['target']['captures'],
                    '--output',str(out),'--group-key',frame['capture_group_key'],'--sample-data-token',exposure['sample_data_token'],
                    '--plyfile-module','/mnt/ojc/miniconda3/envs/4dgaussians/lib/python3.10/site-packages/plyfile.py']
                prepare_one(parser().parse_args(args),shared)
                binding=read(out/'plan.json');motion=read(out/'motion/manifest.json')
                assert binding['instance_token']==token and len(binding['rows'])==6
                assert motion['plan_sha256']==sha(out/'plan.json') and len({r['sha256'] for r in motion['rows']})==1
                assert sha(motion['rows'][0]['path'])==motion['rows'][0]['sha256']
                assert {(r['camera'],r['sample_data_token'],r['timestamp_us']) for r in binding['rows']}=={
                    (r['camera'],r['sample_data_token'],r['timestamp_us']) for r in frame['exposures']}
                assert all(r['width']==1600 and r['height']==900 for r in binding['rows'])
                check=dict(instance_token=token,native=task['target']['native'],target_capture=task['target']['capture_id'],
                    plan=dict(path=str(out/'plan.json'),sha256=sha(out/'plan.json')),
                    motion=dict(path=str(out/'motion/manifest.json'),sha256=sha(out/'motion/manifest.json')))
                validation=out/'binding_validation.json';write(validation,check);checks.append(check)
                objects.append(dict(scene=task['scene'],instance_token=token,package=str(package),package_sha256=sha(package),
                    prior_plan=str(out/'plan.json'),prior_plan_sha256=sha(out/'plan.json'),prior_motion=str(out/'motion'),
                    prior_motion_manifest_sha256=sha(out/'motion/manifest.json'),
                    placement_review=dict(path=str(validation),sha256=sha(validation)),
                    placement_status='native_binding_checked_pending_joint_render',ready_for_complete_source_clip_assembly=True,
                    individually_visually_viewed=False,final_membership_approved=False,retained_times_assigned=False))
                outcomes.append(dict(instance_token=token,scene=task['scene'],state='bound',target_capture=task['target']['capture_id']))
            except (Exception,SystemExit) as e:
                outcomes.append(dict(instance_token=token,scene=task['scene'],state='deferred_binding_issue_no_retry',
                    error=str(e),error_type=type(e).__name__,traceback=traceback.format_exc()))
            write(output/'status.json',dict(state='running',updated=time.time(),pid=__import__('os').getpid(),
                expected=len(config['tasks']),completed=len(outcomes),outcomes=outcomes))
        write(output/'validation.json',dict(plan=dict(path=str(plan_path),sha256=sha(plan_path)),checks=checks,outcomes=outcomes,
            excluded_missing_native=config['deferred'],automatic_joint_save_enabled=True))
        write(output/'asset_handoff.json',dict(objects=objects,instances=len(objects),generation_cohort=config['generation_cohort'],legacy_asset_reuse=False))
        result=dict(state='completed',updated=time.time(),expected=len(config['tasks']),bound=len(objects),
            deferred=len(outcomes)-len(objects),native_missing=len(config['deferred']),outcomes=outcomes)
        write(output/'status.json',result);print(result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=Path);p.add_argument('--captures',type=Path)
    p.add_argument('--readiness',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--execute-plan',type=Path)
    p.add_argument('--prior-binding-status',type=Path,action='append',default=[])
    a=p.parse_args()
    if a.execute_plan:run(a.execute_plan.resolve(),a.output.resolve())
    else:
        result=plan(a.batch.resolve(),a.captures.resolve(),a.readiness.resolve(),a.output.resolve(),[p.resolve() for p in a.prior_binding_status])
        path=a.output/'binding_plan.json'
        if path.exists():raise ValueError('Existing immutable binding plan')
        write(path,result);print(result['counts'])
