"""Eight-GPU scene-resident candidate production with full supported intervals.

Admission is identity/availability screening, not visual quality certification.
Each worker prepares one scene, then renders all its object subsets with one model.
"""
import argparse
from collections import Counter, defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from batch_worker import CAMERAS, lock, write_json
from rigid_evidence import source_policy
from scene_asset_readiness import readiness_reasons
from tools.scene_exclusions import excluded_scenes as global_scene_exclusions


def held_instances(config):
    """Explicit review holds remain until a new review releases them."""
    result = {}
    for row in config.get('quality_held_instances', []):
        if not all(isinstance(row.get(k), str) and row[k] for k in ['scene', 'instance_token', 'reason']):
            raise ValueError('Malformed quality-held instance')
        key = (row['scene'], row['instance_token'])
        if key in result:
            raise ValueError('Duplicate quality-held instance')
        result[key] = row['reason']
    return result


def job_quality_holds(config, job):
    """Check saved manifests too: re-admission cannot sanitize an old resume."""
    if job['scene'] in config.get('excluded_scenes', []) or job['scene'] in global_scene_exclusions():
        return ['scene_explicitly_excluded']
    holds = held_instances(config)
    if not any(scene == job['scene'] for scene, _ in holds):
        return []
    tokens = {asset['instance_token'] for asset in job['assets']}
    manifest = Path(job['output']) / 'manifest.json'
    if manifest.exists():
        spec = json.loads(manifest.read_text())
        plans = {member['plan'] for bundle in spec['bundles'] for member in bundle['members']}
        tokens.update(json.loads(Path(path).read_text())['instance_token'] for path in plans)
    return [token + ': ' + holds[(job['scene'], token)] for token in sorted(tokens)
            if (job['scene'], token) in holds]


def plan_jobs(config):
    quality_holds = held_instances(config)
    inventory = json.loads(Path(config['inventory']).read_text())
    checkpoints = {}
    for item in inventory['checkpoints']:
        if item['step'] == 30000 and Path(item['path']).exists() and 'train_split_fraction: 1.0' in Path(item['config']).read_text():
            checkpoints.setdefault(item['scene'], item)
    prior_tokens = Counter()
    for line in Path(config['prior_records']).open():
        prior_tokens[json.loads(line)['instance_token']] += 1
    scenes, held, seen = defaultdict(list), [], set()
    for asset in inventory['assets']:
        reason = None
        key = (asset['scene'], asset['instance_token'])
        if asset['scene'] in config.get('excluded_scenes', []) or asset['scene'] in global_scene_exclusions():
            reason = 'scene_explicitly_excluded'
        elif key in quality_holds:
            reason = 'visual_quality_hold: ' + quality_holds[key]
        elif not asset['identity_verified']:
            reason = 'official_identity_unresolved'
        elif asset['scene'] not in checkpoints:
            reason = 'no_completed_full_scene_checkpoint'
        elif key in seen:
            reason = 'duplicate_physical_instance'
        else:
            report = Path(config['reconstruction_root'])/'scenes'/asset['scene']/'quality/summary.json'
            if report.exists():
                quality = json.loads(report.read_text())
                if not quality.get('finite_weights') or quality.get('actor_position_max_error_m', 1) >= 1e-5 or quality.get('actor_rotation_max_error', 1) >= 1e-5:
                    reason = 'reconstruction_recovery_check_failed'
                elif quality['gaussians_per_target'].get(asset['instance_token'], 1) <= 0:
                    # A new library instance can be absent from an older target
                    # report. Only an explicit zero proves it empty; the worker
                    # recovers actual checkpoint ownership for every candidate.
                    reason = 'empty_native_instance'
            if reason is None and asset['kind'] == 'human' and prior_tokens[asset['instance_token']] < 2:
                reason = 'no_existing_verified_human_trajectory'
            if reason is None and asset['kind'] == 'rigid':
                source = Path(asset['asset_path']).parent/'source_camera.json'
                refs = json.loads(source.read_text()).get('real_images', []) if source.exists() else []
                policy = source_policy(refs, config.get('allow_reviewed_mild', False), config.get('allow_single_clear', False),
                                       config.get('allow_single_reviewed_source', False))
                if not asset.get('heading_verified') or policy['mode'] == 'insufficient':
                    reason = 'insufficient_verified_rigid_source_views'
                else:
                    asset = dict(asset, source_evidence_mode=policy['mode'])
        if reason:
            held.append(dict(asset_id=asset['asset_id'], scene=asset['scene'], kind=asset['kind'], reason=reason))
        else:
            seen.add(key)
            scenes[asset['scene']].append(asset)
    root = Path(config['run_root'])
    jobs = []
    # Mix rigid/human scenes into the first wave; keep all remaining scenes queued.
    ordered = sorted(scenes, key=lambda s: (not any(a['kind']=='rigid' for a in scenes[s]), len(scenes[s]), s))
    rigid_scenes = [s for s in ordered if any(a['kind']=='rigid' for a in scenes[s])]
    human_scenes = [s for s in ordered if s not in rigid_scenes]
    ordered = []
    while rigid_scenes or human_scenes:
        if rigid_scenes: ordered.append(rigid_scenes.pop(0))
        if human_scenes: ordered.append(human_scenes.pop(0))
    for scene in ordered:
        job = dict(scene=scene, assets=scenes[scene], checkpoint=checkpoints[scene], output=str(root/'scenes'/scene))
        path = root/'jobs'/(scene+'.json')
        write_json(path, job)
        jobs.append((path, job))
    write_json(root/'control/admission.json', dict(scenes=len(jobs), assets=sum(map(len,scenes.values())),
        kinds=dict(Counter(a['kind'] for group in scenes.values() for a in group)),
        held_counts=dict(Counter(a['reason'] for a in held)), held=held,
        quality_certified=False, note='Per-scene ownership, source geometry and action intervals are checked again by workers.'))
    return jobs


def worker(config, job, gpu):
    holds = job_quality_holds(config, job)
    if holds:
        output = Path(job['output'])
        output.mkdir(parents=True, exist_ok=True)
        with lock(output / '.worker.lock'):
            write_json(output / 'status.json', dict(scene=job['scene'], state='held',
                stage='quality_hold_before_model_load', reasons=holds, updated=time.time(),
                quality_certified=False,
                note='Saved manifest contains a held instance. Review or prepare a new version; do not silently rewrite immutable plans.'))
        return
    readiness = readiness_reasons(config, job)
    if readiness:
        output = Path(job['output'])
        with lock(output / '.worker.lock'):
            write_json(output / 'status.json', dict(scene=job['scene'], state='waiting_for_assets',
                reasons=readiness, updated=time.time(), quality_certified=False))
        return
    import numpy as np
    import torch
    import yaml
    from nerfstudio.model_components.dynamic_actors import DynamicActors
    from prepare_human_pilot import prepare as prepare_human
    torch.set_num_threads(4)
    output = Path(job['output']); output.mkdir(parents=True, exist_ok=True)
    progress = dict(scene=job['scene'], gpu=gpu, pid=os.getpid(), state='running', started=time.time(),
                    stage='preparing_scene', prepared_assets=0, planned_bundles=0, rejected_assets=[], quality_certified=False)
    def stage(name):
        progress.update(stage=name, updated=time.time()); write_json(output/'status.json', progress)
    def run(script, *args):
        subprocess.run([config['scene_python'], '-B', str(ROOT/'tools'/script), *map(str,args)], check=True, timeout=1800)
    def render_scene(manifest):
        stage('rendering_scene_resident')
        renderer=config.get('renderer','render_object_subsets.py')
        if renderer not in {'render_object_subsets.py','render_object_subsets_v2.py'}:
            raise ValueError('Unknown versioned scene renderer')
        command=[config['scene_python'],'-B',str(ROOT/'tools'/renderer),'--manifest',str(manifest),
            '--output',str(output/'rendered'),'--source',config['source'],'--hasim',config['hasim'],
            '--additional-subsets',str(config['additional_subsets']),'--seed',str(config['seed']),
            '--minimum-free-gib',str(config['minimum_free_gib'])]
        if config.get('local_edit_envelope'):
            command.append('--local-edit-envelope')
        subprocess.run(command,check=True)
        result=json.loads((output/'rendered/status.json').read_text())
        if renderer=='render_object_subsets_v2.py' and (result['counters']['completed']+result['counters']['resumed']):
            stage('indexing_instance_visibility')
            run('index_object_visibility.py','--render',output/'rendered','--output',output/'visibility')
        progress.update(state=result['state'],render=result)
        stage('finished_pending_quality_review')
    with lock(output/'.worker.lock'):
        try:
            # Preserve plan and payload identities when resuming; the renderer
            # verifies immutable inputs and every previously completed group.
            if (output/'manifest.json').exists() and (output/'rendered/recipe.json').exists():
                manifest=output/'manifest.json'
                progress['planned_bundles']=len(json.loads(manifest.read_text())['bundles'])
                render_scene(manifest)
                return
            if ((output/'manifest.json').exists() and config.get('prepare_only')
                    and json.loads((output/'manifest.json').read_text()).get('bundles')):
                progress['planned_bundles']=len(json.loads((output/'manifest.json').read_text())['bundles'])
                progress['state']='prepared'
                stage('prepared_pending_pilot_review')
                return
            stage('recover_scene')
            cfg = yaml.load(Path(job['checkpoint']['config']).read_text(), Loader=yaml.Loader)
            raw = Path(cfg.pipeline.datamanager.dataparser.data)
            if not (raw/'v1.0-trainval/scene.json').exists(): raw = Path(config['raw'])
            report = output/'captures.json'; captures = report.with_suffix('.captures.pt')
            run('probe_native.py', '--run', Path(job['checkpoint']['config']).parent,
                '--raw', raw, '--hasim', config['hasim'], '--output', report)
            cache = torch.load(captures, map_location='cpu', weights_only=False)
            meta = cache['result']; actors = {a['instance_token']:a for a in meta['actors']}
            saved = torch.load(meta['checkpoint'], map_location='cpu', weights_only=False)
            dynamic = DynamicActors.__new__(DynamicActors); torch.nn.Module.__init__(dynamic)
            for k,v in saved['pipeline'].items():
                if k.startswith('_model.dynamic_actors.'): dynamic.register_buffer(k.removeprefix('_model.dynamic_actors.'),v)
            dynamic.n_times,dynamic.n_actors = dynamic.actor_positions.shape[:2]
            dynamic.actor_editing = dict(lateral=0.,longitudinal=0.,rotation=0.,index=-1.,height=0.)
            dynamic.eval(); del saved
            lookup = {Path(p).name:i for i,p in enumerate(cache['images'])}
            world_from_train = np.linalg.inv(np.asarray(meta['train_from_world']))
            samples = {r['token']:r['timestamp'] for r in json.loads((raw/'v1.0-trainval/sample.json').read_text())}
            intervals = defaultdict(list)
            for row in json.loads((raw/'v1.0-trainval/sample_annotation.json').read_text()):
                intervals[row['instance_token']].append(samples[row['sample_token']])
            prior = defaultdict(list)
            for line in Path(config['prior_records']).open():
                row=json.loads(line); prior[row['instance_token']].append(row)
            bundles=defaultdict(list)
            groups=cache['capture_groups']
            ordered=sorted(groups,key=lambda t:cache['rows'][groups[t]['CAM_FRONT']]['timestamp'])
            for asset in job['assets']:
                token=asset['instance_token']; dest=output/'assets'/hashlib.sha256(token.encode()).hexdigest()[:16]
                dest.mkdir(parents=True,exist_ok=True); stage('prepare_asset:'+asset['asset_id'])
                try:
                    actor=actors.get(token)
                    if actor is None or actor['gaussians'] <= 0: raise ValueError('No owned native Gaussians')
                    rigid=asset['kind']=='rigid'
                    if rigid:
                        masks=dest/'source_masks.json'
                        policy_args=['--allow-reviewed-mild'] if config.get('allow_reviewed_mild') else []
                        if config.get('allow_single_clear'):policy_args.append('--allow-single-clear')
                        if config.get('allow_single_reviewed_source'):policy_args.append('--allow-single-reviewed')
                        run('bind_source_masks.py','--asset',Path(asset['asset_path']).parent,'--captures',captures,'--output',masks,*policy_args)
                        reader=['--plyfile-module',config['plyfile_module']] if config.get('plyfile_module') else []
                        initial=dest/'initial'
                        initial_group_args=[]
                        if config.get('select_supported_initial_capture', False):
                            from rigid_capture_support import select_supported_capture
                            source=json.loads((Path(asset['asset_path']).parent/'asset.json').read_text())['provenance']['source']
                            candidates=[]
                            for key in ordered:
                                observations=[]
                                for camera_name in CAMERAS:
                                    row=cache['rows'][groups[key][camera_name]]
                                    camera_index=lookup[Path(row['filename']).name]
                                    camera=cache['cameras'][camera_index:camera_index+1]
                                    observations.append(dict(camera=camera_name, timestamp_us=row['timestamp'],
                                        sample_data_token=row['token'], native_time=float(camera.times.item())))
                                candidates.append((key,observations))
                            times=intervals[token]
                            key,evidence=select_supported_capture(candidates,source['timestamp_us'],
                                (actor['timestamps'][0],actor['timestamps'][-1]),(min(times),max(times)))
                            write_json(dest/'initial_capture_selection.json',evidence)
                            initial_group_args=['--group-key',key]
                        run('prepare_rigid_pilot.py','--asset',asset['asset_path'],'--captures',captures,'--output',initial,*reader,*initial_group_args)
                        fitted=dest/'fitted'
                        ground_args=[]
                        if config.get('ground_constrained'):
                            ground=dest/'ground_diagnostic'
                            run('diagnose_rigid_grounding.py','--plans',initial/'plan.json',
                                '--captures',captures,'--output',ground,'--sweep-window-ms','100')
                            from rigid_ground_constraint import registration_ground_args
                            ground_args=registration_ground_args(ground/'report.json',initial/'plan.json',
                                maximum=config.get('adaptive_ground_z_limit_m'),
                                allow_stable=config.get('allow_stable_near_native_ground',False),
                                allow_native_fallback=config.get('allow_native_pose_ground_fallback',False))
                        run('fit_rigid.py','--plan',initial/'plan.json','--captures',captures,'--motion',initial/'motion',
                            '--masks',masks,'--output',fitted,*ground_args)
                        template=json.loads((fitted/'plan.json').read_text()); registration=template['registration']
                        threshold=max(config['minimum_source_silhouette_iou'],registration.get('minimum_source_iou',.75))
                        below_threshold=any(v['silhouette_iou']<threshold for v in registration['after'])
                        advisory=config.get('source_silhouette_advisory_only',False)
                        write_json(dest/'source_silhouette_assessment.json',dict(
                            threshold=threshold, observations=registration['after'],
                            below_threshold=below_threshold, advisory_only=advisory,
                            policy='Source silhouette is advisory under lightweight review; check major scale, heading, position and exposure errors in final insertion.'))
                        if below_threshold and not advisory:
                            raise ValueError('Source silhouette fit below geometry admission threshold')
                        scale=template['uniform_scale'];height=template['native_dimensions_wlh'][2]
                        base=np.array([[0.,-scale,0.,0.],[scale,0.,0.,0.],[0.,0.,scale,-height/2],[0.,0.,0.,1.]])
                        if 'initial_box_from_asset' in template:
                            base=np.asarray(template['initial_box_from_asset'],dtype=float)
                        box_from_asset=np.asarray(registration['box_correction'])@base
                        static=json.loads((initial/'motion/manifest.json').read_text())['rows'][0]
                        times=intervals[token]; lower,upper=min(times),max(times)
                    elif asset.get('runtime_format')=='hasim_asset_runtime_v1':
                        from baked_human_runtime import build_binding, interpolate_alignment
                        package=Path(asset['metadata']).parent
                        maintenance=package.parent.parent/'maintenance/human_batch_minimal_20261105/inplace'
                        binding_path=dest/'baked_binding.json'
                        baked=build_binding(package,maintenance/'journal.json',
                            maintenance/'committed'/('nuscenes_grid4d_'+asset['asset_id']+'.json'),
                            Path(config['prior_records']),binding_path)
                        if baked['instance_token']!=token or baked['scene']!=job['scene']:
                            raise ValueError('Baked human binding disagrees with inventory identity')
                        lower=baked['alignment'][0]['timestamp_us'];upper=baked['alignment'][-1]['timestamp_us']
                    else:
                        package=Path(asset['manifest']).parent; manifest=json.loads(Path(asset['manifest']).read_text())
                        primary=manifest['provenance']['selection']['camera']
                        rows=[x for x in prior[token] if x['camera']==primary and x.get('asset_id',asset['asset_id'])==asset['asset_id']]
                        if len(rows)<2: raise ValueError('No supported primary-camera human world trajectory')
                        mapping=json.loads((package/'refs/frame_mapping.json').read_text())['frames']
                        origin=json.loads((package/'refs/native.json').read_text())['frames'][0]['frame_timestamp_micros']
                        lower=max(min(x['timestamp_us'] for x in rows),origin+mapping[0]['source_relative_exposure_seconds']*1e6)
                        upper=min(max(x['timestamp_us'] for x in rows),origin+mapping[-1]['source_relative_exposure_seconds']*1e6)
                    prepared=[]; rejected=[]
                    for key in ordered:
                        timestamps=[cache['rows'][groups[key][n]]['timestamp'] for n in CAMERAS]
                        if min(timestamps)<lower or max(timestamps)>upper: continue
                        groupdir=dest/'groups'/key; groupdir.mkdir(parents=True,exist_ok=True)
                        try:
                            views=[]
                            for name in CAMERAS:
                                row=cache['rows'][groups[key][name]];index=lookup[Path(row['filename']).name]
                                camera=cache['cameras'][index:index+1]
                                if not actor['timestamps'][0]<=float(camera.times.item())<=actor['timestamps'][-1]:
                                    raise ValueError('Outside native actor interval')
                                with torch.no_grad():poses,_,ids=dynamic.get_boxes2world(camera.times,flatten=True)
                                selection=poses[ids==actor['actor_id']]
                                if len(selection)!=1:raise ValueError('Native actor absent at exposure')
                                view=dict(camera=name,sample_data_token=row['token'],timestamp_us=row['timestamp'],
                                    source=str(cache['images'][index]),width=int(camera.width.item()),height=int(camera.height.item()),
                                    K=camera.get_intrinsics_matrices().tolist(),model_camera_to_world=camera.camera_to_worlds.tolist())
                                if rigid:view.update(asset_frame=0.,world_from_native=(world_from_train@selection[0].numpy()@box_from_asset).tolist())
                                views.append(view)
                            plan=groupdir/'plan.json';motion=groupdir/'motion'
                            if rigid:
                                result=dict(template,rows=views,capture_group_key=key)
                                write_json(plan,result)
                                write_json(motion/'manifest.json',dict(plan_sha256=hashlib.sha256(plan.read_bytes()).hexdigest(),
                                    rows=[dict(static,camera=v['camera'],timestamp_us=v['timestamp_us'],asset_frame=0.) for v in views]))
                            elif asset.get('runtime_format')=='hasim_asset_runtime_v1':
                                for view in views:
                                    world,slot=interpolate_alignment(baked['alignment'],view['timestamp_us'],baked['reference_from_native'],baked['frame_count'])
                                    view.update(world_from_native=world.tolist(),asset_frame=slot)
                                write_json(plan,dict(instance_token=token,asset_id=asset['asset_id'],capture_group_key=key,rows=views,
                                    baked_human_binding=dict(path=str(binding_path.resolve()),sha256=hashlib.sha256(binding_path.read_bytes()).hexdigest()),
                                    runtime_hasim=config['hasim'],quality_approved=False,
                                    policy='Preserved original exposure/action alignment; no looping or extrapolation'))
                            else:
                                probe=groupdir/'capture_plan.json';write_json(probe,dict(views=views,capture_group_key=key))
                                prepare_human(SimpleNamespace(asset=package,probe=probe,prior_records=Path(config['prior_records']),output=plan))
                            prepared.append((key,dict(plan=str(plan),motion=str(motion),kind=asset['kind'],temporary_motion=not rigid)))
                        except Exception as error:
                            rejected.append(dict(group=key,error=str(error)))
                    for key,member in prepared:bundles[key].append(member)
                    write_json(dest/'admission.json',dict(asset=asset,prepared_groups=len(prepared),rejected_groups=rejected,
                        interval_us=[lower,upper],quality_certified=False))
                    if not prepared:raise ValueError('No complete six-camera groups inside supported interval')
                    progress['prepared_assets']+=1
                except Exception as error:
                    progress['rejected_assets'].append(dict(asset_id=asset['asset_id'],error=str(error)))
                    write_json(dest/'failure.json',progress['rejected_assets'][-1])
                stage('asset_prepared')
            spec=dict(captures=str(captures),raw=str(raw),bundles=[dict(members=bundles[k]) for k in ordered if k in bundles],
                motion_export={k:config[k] for k in ['human_python','human_cuda_home','human_runtime','cc','cxx','cuda_arch','grid4d_hash_build']})
            manifest=output/'manifest.json';write_json(manifest,spec)
            progress['planned_bundles']=len(spec['bundles'])
            del cache,dynamic,prior
            if not spec['bundles']:
                progress['state']='held';stage('no_eligible_bundles');return
            if config.get('prepare_only'):
                progress['state']='prepared';stage('prepared_pending_pilot_review');return
            render_scene(manifest)
        except Exception as error:
            progress.update(state='failed',error=type(error).__name__+': '+str(error));stage('failed');raise


def serve(config, config_path, jobs):
    root=Path(config['run_root']);live={};stop=False
    per_gpu=config.get('max_scenes_per_gpu',1)
    if not isinstance(per_gpu,int) or not 1<=per_gpu<=2:
        raise ValueError('max_scenes_per_gpu must be 1 or 2')
    def drain(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGTERM,drain);signal.signal(signal.SIGINT,drain)
    with (root/'.service.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            for scene,entry in list(live.items()):
                code=entry['process'].poll()
                if code is not None:
                    entry['log'].close(); path=Path(entry['job']['output'])/'status.json'
                    state=json.loads(path.read_text()) if path.exists() else {}
                    if state.get('state') in [None,'running']:
                        state.update(state='failed',error='Worker exited '+str(code),updated=time.time());write_json(path,state)
                    del live[scene]
            states=Counter();pending=[];external=[];groups=0;waiting_assets=0
            for path,job in jobs:
                out=Path(job['output']);out.mkdir(parents=True,exist_ok=True)
                status=out/'status.json';state=json.loads(status.read_text()) if status.exists() else {}
                if state.get('state') == 'failed' and (out/'rendered/recipe.json').exists():
                    log_path=out/'worker.log'
                    if log_path.exists():
                        with log_path.open('rb') as handle:
                            handle.seek(max(0,log_path.stat().st_size-12000))
                            reserve_error=b'Disk reserve reached; safe to resume after capacity is available' in handle.read()
                        if reserve_error:
                            state.update(state='waiting_for_disk',updated=time.time())
                            write_json(status,state)
                states[state.get('state','pending')]+=1
                render=out/'rendered/status.json'
                if render.exists():
                    d=json.loads(render.read_text());groups+=d['counters']['completed']+d['counters'].get('resumed',0)
                if job['scene'] not in live and state.get('state','pending') in ['pending','running','waiting_for_disk','waiting_for_assets']:
                    with (out/'.worker.lock').open('a') as check:
                        try:fcntl.flock(check,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        except BlockingIOError:
                            launch=out/'launch.json';external.append(json.loads(launch.read_text()) if launch.exists() else {})
                        else:
                            readiness = readiness_reasons(config, job)
                            if readiness:
                                waiting_assets += 1
                                if state.get('state') != 'waiting_for_assets' or state.get('reasons') != readiness:
                                    write_json(status, dict(scene=job['scene'], state='waiting_for_assets',
                                        reasons=readiness, updated=time.time(), quality_certified=False))
                            else:
                                pending.append((path,job))
            from gpu_reservations import live_reservations
            reserved=live_reservations(config.get('gpu_reservation_receipts',[]))
            free=shutil.disk_usage(root).free/2**30
            reason=None
            if stop or (root/'STOP_AFTER_CURRENT').exists():stop=True;reason='draining'
            elif free<config['minimum_free_gib']+config.get('admission_extra_free_gib',8):reason='waiting_for_disk'
            elif pending:
                result=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=20)
                memory={int(line.split(',')[0]):int(line.split(',')[1]) for line in result.stdout.splitlines()}
                used={int(line.split(',')[0]):int(line.split(',')[2]) for line in result.stdout.splitlines()}
                occupancy=Counter(e['gpu'] for e in live.values())
                occupancy.update(int(e['gpu']) for e in external if 'gpu' in e)
                occupancy.update(e['gpu'] for e in reserved)
                for gpu in config['gpus']:
                    if not pending or len(live)+len(external)>=config['parallel_scenes']:break
                    if config.get('exclusive_gpu') and used.get(gpu,0)>1024:continue
                    if occupancy[gpu]>=per_gpu or memory.get(gpu,0)<config['minimum_free_gpu_mib']:continue
                    path,job=pending.pop(0);out=Path(job['output']);log=(out/'worker.log').open('a')
                    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MAX_JOBS='2',
                        NUMPY_MADVISE_HUGEPAGE='0',TORCH_EXTENSIONS_DIR=config['torch_extensions'],MPLCONFIGDIR=config['mpl_config'])
                    env['PATH']=str(Path(config['scene_python']).parent)+os.pathsep+env['PATH']
                    env['PYTHONPATH']=config['source']+os.pathsep+str(ROOT)
                    cmd=[config['scene_python'],'-u','-B',str(Path(__file__).resolve()),'--config',str(config_path),'--job',str(path),'--gpu',str(gpu)]
                    process=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,cwd=ROOT)
                    live[job['scene']]=dict(process=process,log=log,gpu=gpu,job=job)
                    occupancy[gpu]+=1
                    write_json(out/'launch.json',dict(pid=process.pid,gpu=gpu,started=time.time(),command=cmd))
            state=reason or 'running'
            if not live and not external and (stop or not pending):
                state='stopped' if stop else ('waiting_for_assets' if waiting_assets else 'finished')
            write_json(root/'service_status.json',dict(pid=os.getpid(),state=state,updated=time.time(),jobs=len(jobs),
                job_states=dict(states),completed_candidate_groups=groups,quality_certified=False,free_disk_gib=free,
                max_scenes_per_gpu=per_gpu,
                scenes_waiting_for_assets=waiting_assets,
                active=[dict(scene=s,gpu=e['gpu'],pid=e['process'].pid) for s,e in live.items()],inherited_workers=external,
                other_pair_workers=reserved))
            if state in ['finished','stopped']:break
            time.sleep(config.get('poll_seconds',15))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--job',type=Path);parser.add_argument('--gpu',type=int)
    args=parser.parse_args();config=json.loads(args.config.read_text())
    if args.job:
        worker(config,json.loads(args.job.read_text()),args.gpu)
    else:
        jobs=plan_jobs(config)
        if args.plan_only:print('Planned',len(jobs),'scenes')
        else:serve(config,args.config.resolve(),jobs)


if __name__=='__main__':main()
