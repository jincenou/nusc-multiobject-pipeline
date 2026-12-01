"""Resume a restored scene through preparation and bounded joint pair rendering."""
import argparse
import bisect
from collections import defaultdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def select_short_clip(manifest, prepared, output):
    """Rank actual observations; placement remains the exposure-aligned plan."""
    import math
    from prepare_asset_supplement_review import project
    spec = read(manifest)
    meta = Path(read(prepared)['data'])/'v1.0-trainval'
    table = lambda name: {x['token']: x for x in read(meta/(name+'.json'))}
    samples, exposures, poses, calibrations = [table(n) for n in ('sample','sample_data','ego_pose','calibrated_sensor')]
    tracks = defaultdict(list)
    for ann in read(meta/'sample_annotation.json'):
        tracks[ann['instance_token']].append((samples[ann['sample_token']]['timestamp'],ann))
    for values in tracks.values():
        values.sort(key=lambda x:x[0])
    candidates = []
    for bundle in spec['bundles']:
        members, areas, times = [], [], []
        for member in bundle['members']:
            plan = read(member['plan'])
            times.extend(v['timestamp_us'] for v in plan['rows'])
            if member['kind'] == 'human':
                members.append(member); areas.append(1000.); continue
            track = tracks[plan['instance_token']]
            ts = [v[0] for v in track]
            best = 0.
            for view in plan['rows']:
                at = bisect.bisect_left(ts, view['timestamp_us'])
                ann = min(track[max(0,at-1):min(len(track),at+1)], key=lambda x:abs(x[0]-view['timestamp_us']))[1]
                if int(ann['visibility_token']) < 2:
                    continue
                sd = exposures[view['sample_data_token']]
                box = project(ann, calibrations[sd['calibrated_sensor_token']], poses[sd['ego_pose_token']],1600,900)
                if box:
                    best = max(best,(box[2]-box[0])*(box[3]-box[1]))
            if best >= 1000:
                members.append(member); areas.append(best)
        if members:
            candidates.append(dict(time=min(times), members=members, score=10*len(members)+sum(math.log1p(min(x,150000)) for x in areas)))
    candidates.sort(key=lambda x:x['time'])
    if not candidates:
        raise ValueError('No visible restoration clip; do not create empty pairs')
    segments = [[]]
    for row in candidates:
        if segments[-1] and row['time']-segments[-1][-1]['time'] > 200000:
            segments.append([])
        segments[-1].append(row)
    windows=[]
    for segment in segments:
        length=min(10,len(segment))
        windows.extend(segment[i:i+length] for i in range(len(segment)-length+1))
    chosen=max(windows,key=lambda rows:(sum(x['score'] for x in rows)/len(rows),len(rows)))
    spec.update(bundles=[dict(members=r['members']) for r in chosen], combination_policy='all_eligible_once')
    spec.pop('requested_subsets',None)
    write(output,spec)
    selected_times=[r['time'] for r in chosen]
    receipt=dict(max_unique_times_per_instance=10,frames=len(chosen),timestamps_us=selected_times,
        reference_time_us=selected_times[len(chosen)//2], sampling='native capture cadence, consecutive supported groups; no artificial resampling',
        candidate_groups=len(candidates), source_manifest_sha256=sha(manifest), output_sha256=sha(output),
        ranking='Joint useful object count and projected size; final visible alpha/occlusion checked by existing renderer',
        singleton_exception='Restore the previously deleted same-instance pairs requested by user',
        member_count=[len(r['members']) for r in chosen])
    write(output.parent/'clip_selection.json',receipt)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--scene',choices=['scene-0012','scene-1004'],required=True)
    p.add_argument('--gpu',type=int,required=True)
    a=p.parse_args();root=a.root.resolve()
    scene=root/'pair_restoration/scenes'/a.scene;scene.mkdir(parents=True,exist_ok=True)
    lease=(scene/'.restore.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MAX_JOBS='2',
        PYTHONPATH=str(root/'source')+os.pathsep+str(REPO),CC='/usr/bin/gcc-9',CXX='/usr/bin/g++-9')
    env['PATH']=str(Path(sys.executable).parent)+os.pathsep+env.get('PATH','')
    def state(stage,**kw):
        write(scene/'continuation_status.json',dict(scene=a.scene,pid=os.getpid(),gpu=a.gpu,stage=stage,updated=time.time(),**kw))
    def command(args):
        with (scene/'continuation.log').open('a') as log:
            child=subprocess.Popen(args,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
            state('running_stage',command=args,child_pid=child.pid)
            code=child.wait()
        if code:
            raise RuntimeError('Stage exit '+str(code)+': '+args[2])
    try:
        ready=root/'asset_recovery/ready_scenes'/(a.scene+'.json')
        checkpoint=root/'models'/a.scene/'splatad/reconstruction/nerfstudio_models/step-000030000.ckpt'
        quality=root/'scenes'/a.scene/'quality/summary.json'
        runtime=root/'scenes'/a.scene/'runtime_status.json'
        while True:
            phase=read(runtime).get('phase','') if runtime.exists() else ''
            if phase.startswith('failed'):
                raise RuntimeError('Reconstruction failed: '+phase)
            if ready.exists() and checkpoint.exists() and quality.exists() and phase=='training_finished_pending_visual_review':
                break
            state('waiting_reconstruction_or_asset_recovery',checkpoint_ready=checkpoint.exists(),asset_set_ready=ready.exists(),training_phase=phase)
            time.sleep(30)
        q=read(quality)
        if not q.get('finite_weights') or q.get('actor_position_max_error_m',1)>=1e-5 or q.get('actor_rotation_max_error',1)>=1e-5:
            raise ValueError('Reconstruction identity/geometry validation failed')
        approval=read(ready);assets=[]
        for row in approval['packages']:
            if sha(row['metadata']) != row['metadata_sha256']:
                raise ValueError('Reviewed package changed')
            asset=read(row['metadata']);payload=Path(row['metadata']).parent/'canonical.ply'
            if sha(payload)!=asset['canonical']['sha256']:
                raise ValueError('Reviewed asset payload changed')
            assets.append(dict(asset_id=asset['uid'],kind='rigid',asset_path=str(payload),instance_token=asset['provenance']['instance_token'],scene=a.scene,identity_verified=True,heading_verified=True))
        if not assets:
            raise ValueError('No usable restored asset; do not generate empty pairs')
        while True:
            free=int(subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            if free>=18000 and shutil.disk_usage(root).free/2**30>=7:
                break
            state('waiting_capacity',free_gpu_mib=free,reserve_gib=5)
            time.sleep(30)
        config_path=root/'pair_restoration/control/config.json'
        config=read(config_path)
        job=dict(scene=a.scene,assets=assets,output=str(scene/'preparation'),checkpoint=dict(path=str(checkpoint),config=str(checkpoint.parent.parent/'config.yml'),step=30000))
        write(scene/'job.json',job)
        state('preparing_pairs',assets=len(assets))
        command([sys.executable,'-u',str(REPO/'tools/scene_pair_service.py'),'--config',str(config_path),'--job',str(scene/'job.json'),'--gpu',str(a.gpu)])
        prepared=scene/'preparation/manifest.json'
        if not prepared.exists() or not read(prepared)['bundles']:
            raise ValueError('No usable plans after per-object preparation; inspect preparation/status.json')
        selection=select_short_clip(prepared,root/'scenes'/a.scene/'prepared.json',scene/'manifest.json')
        state('rendering_restored_pairs',selection=selection)
        command([sys.executable,'-u',str(REPO/'tools/render_object_subsets_v9.py'),'--manifest',str(scene/'manifest.json'),
            '--output',str(scene/'full'),'--source',str(root/'source'),'--hasim',config['hasim'],
            '--seed','20261128','--additional-subsets','0','--minimum-free-gib','5','--local-edit-envelope'])
        audits=sorted((scene/'full/groups').glob('*/audit.json'))
        if not audits:
            raise ValueError('No visible pair passed existing per-object signal checks')
        command([sys.executable,'-u',str(REPO/'tools/audit_subset_locality.py'),'--manifest',str(scene/'manifest.json'),
            '--audits',*map(str,audits),'--source',str(root/'source'),'--output',str(scene/'pair_integrity.json')])
        command([sys.executable,'-u',str(REPO/'tools/review_continuation_scene.py'),'--scene',str(scene),'--stage','full'])
        state('pairs_restored_pending_final_image_review',groups=len(audits),camera_pairs=6*len(audits),
            output=str(scene/'full'),review=str(scene/'review_full'),published_to_final_dataset=False)
    except Exception as exc:
        state('needs_attention',error=repr(exc))
        raise


if __name__=='__main__':
    main()
