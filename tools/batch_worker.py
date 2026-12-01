"""One isolated asset job. Completed triplets remain candidates until reviewed."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CAMERAS = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def verified_group(directory):
    audit = directory / 'rendered/audit.json'
    if not audit.exists():
        return False
    try:
        value = json.loads(audit.read_text())
        if len(value['views']) != 6 or {v['camera'] for v in value['views']} != set(CAMERAS):
            return False
        if hashlib.sha256((directory / 'plan.json').read_bytes()).hexdigest() != value['plan_sha256']:
            return False
        for view in value['views']:
            if view['restoration_max_error'] != 0:
                return False
            if set(view['files']) != {'input', 'target', 'gt', 'alpha', 'removed', 'native_actor_alpha'}:
                return False
            for file in view['files'].values():
                path = directory / 'rendered' / file['path']
                if hashlib.sha256(path.read_bytes()).hexdigest() != file['sha256']:
                    return False
        return True
    except (KeyError, ValueError, OSError):
        return False


def deduplicate_images(directory, audit, run_root, asset_output):
    """Link identical exposure images; never merge different edited instances."""
    for view in audit['views']:
        token=view['sample_data_token']
        for suffix, entry in view['files'].items():
            base=run_root/'shared_images'/audit['scene'] if suffix in ['target','gt'] else asset_output/'exposures'
            dest=base/token/(suffix+'.png')
            dest.parent.mkdir(parents=True,exist_ok=True)
            source=directory/'rendered'/entry['path']
            try:
                os.link(source,dest)
            except FileExistsError:
                if hashlib.sha256(dest.read_bytes()).hexdigest()!=entry['sha256']:
                    raise ValueError('Repeated physical exposure has inconsistent pixels: '+str(dest))
                temporary=source.with_suffix('.linktmp')
                if temporary.exists():temporary.unlink()
                os.link(dest,temporary)
                temporary.replace(source)


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--gpu', required=True)
    a = p.parse_args()
    config = json.loads(a.config.read_text())
    job = json.loads(a.job.read_text())
    output = Path(job['output'])
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=a.gpu, OMP_NUM_THREADS='4', MAX_JOBS='4',
               TORCH_EXTENSIONS_DIR=config['torch_extensions'], MPLCONFIGDIR=config['mpl_config'])
    env['PATH'] = str(Path(config['scene_python']).parent) + os.pathsep + env['PATH']
    started = time.time()
    progress = dict(asset_id=job['asset']['asset_id'], kind=job['asset']['kind'],
                    scene=job['asset']['scene'], gpu=a.gpu, started=started,
                    state='running', completed_groups=0, rejected_groups=[])

    def stage(name):
        progress.update(stage=name, updated=time.time())
        write_json(output / 'status.json', progress)
        print(name, flush=True)

    def run(script, *args, human=False):
        current = env.copy()
        python = config['human_python'] if human else config['scene_python']
        if human:
            current['PATH'] = config['human_cuda_home'] + '/bin:' + current['PATH']
            current.update(CUDA_HOME=config['human_cuda_home'], CC=config['cc'], CXX=config['cxx'],
                           TORCH_CUDA_ARCH_LIST=config['cuda_arch'], GRID4D_HASH_BUILD=config['grid4d_hash_build'])
        command = [python, '-B', str(ROOT / 'tools' / script)] + [str(x) for x in args]
        subprocess.run(command, env=current, check=True, cwd=ROOT)

    try:
        with lock(output / '.lock'):
            asset = job['asset']
            scene = asset['scene']
            report = Path(config['run_root']) / 'captures' / (scene + '.json')
            captures = report.with_suffix('.captures.pt')
            stage('recover_native_scene')
            # Scene-specific input subsets preserve parser behavior and avoid
            # loading the full nuScenes annotation table for each worker.
            import torch
            import yaml
            settings = yaml.load(Path(job['checkpoint']['config']).read_text(), Loader=yaml.Loader)
            original_raw = Path(settings.pipeline.datamanager.dataparser.data)
            raw = original_raw if (original_raw / 'v1.0-trainval/scene.json').exists() else Path(config['raw'])
            with lock(report.with_suffix('.lock')):
                run('probe_native.py', '--run', Path(job['checkpoint']['config']).parent,
                    '--raw', raw, '--hasim', config['hasim'], '--output', report)
            cache = torch.load(captures, map_location='cpu', weights_only=False)
            actors = [x for x in cache['result']['actors'] if x['instance_token'] == asset['instance_token'] and x['gaussians'] > 0]
            if len(actors) != 1:
                progress.update(state='rejected', reason='No unique native dynamic ownership; static removal unresolved')
                return
            lookup = {Path(path).name: i for i, path in enumerate(cache['images'])}
            all_groups = cache['capture_groups'] if config.get('include_non_keyframes',True) else cache['groups']
            if config.get('only_non_keyframes',False):
                all_groups = {key:group for key,group in all_groups.items() if key.startswith('capture_')}
            registration = None
            reuse_motion = None
            selected_groups = []
            if asset['kind'] == 'rigid':
                stage('bind_source_masks')
                masks = output / 'source_masks.json'
                run('bind_source_masks.py', '--asset', Path(asset['asset_path']).parent,
                    '--captures', captures, '--output', masks)
                observations = json.loads(masks.read_text())['views']
                if len([r for r in observations if r.get('occlusion') in ['none', None]]) < 2:
                    progress.update(state='rejected', reason='Fewer than two usable hash-bound source views')
                    return
                initial = output / 'initial'
                reader = ['--plyfile-module', config['plyfile_module']] if config.get('plyfile_module') else []
                stage('prepare_rigid')
                run('prepare_rigid_pilot.py', '--asset', asset['asset_path'], '--captures', captures,
                    '--output', initial, *reader)
                stage('fit_shared_rigid_geometry')
                fitted = output / 'fitted'
                run('fit_rigid.py', '--plan', initial / 'plan.json', '--captures', captures,
                    '--motion', initial / 'motion', '--masks', masks, '--output', fitted)
                registration = fitted / 'plan.json'
                fit = json.loads(registration.read_text())['registration']
                threshold = config.get('minimum_source_silhouette_iou', .75)
                if any(v['silhouette_iou'] < threshold for v in fit['after']):
                    progress.update(state='rejected', reason='Source silhouette fit below configured geometry threshold', registration=fit)
                    return
                reuse_motion = initial / 'motion'
                samples = {r['token']:r['timestamp'] for r in json.loads((raw/'v1.0-trainval/sample.json').read_text())}
                annotations = json.loads((raw/'v1.0-trainval/sample_annotation.json').read_text())
                observed_times = [samples[r['sample_token']] for r in annotations if r['instance_token']==asset['instance_token']]
                if not observed_times:raise ValueError('No official observed object interval')
                lower,upper = min(observed_times),max(observed_times)
                for token, group in all_groups.items():
                    timestamps = [cache['rows'][group[name]]['timestamp'] for name in CAMERAS]
                    if min(timestamps)>=lower and max(timestamps)<=upper:
                        selected_groups.append(token)
            else:
                package = Path(asset['manifest']).parent
                manifest = json.loads(Path(asset['manifest']).read_text())
                primary = manifest['provenance']['selection']['camera']
                prior = []
                with Path(config['prior_records']).open() as file:
                    for line in file:
                        if asset['instance_token'] in line:
                            row = json.loads(line)
                            if row['instance_token'] == asset['instance_token'] and row['camera'] == primary:
                                prior.append(row)
                if len(prior) < 2:
                    progress.update(state='rejected', reason='No supported shared human world trajectory')
                    return
                lower, upper = min(r['timestamp_us'] for r in prior), max(r['timestamp_us'] for r in prior)
                for token, group in all_groups.items():
                    times = [cache['rows'][group[name]]['timestamp'] for name in CAMERAS]
                    if min(times) >= lower and max(times) <= upper:
                        selected_groups.append(token)
            selected_groups = sorted(set(selected_groups), key=lambda token: cache['rows'][all_groups[token]['CAM_FRONT']]['timestamp'])
            limit = config.get('max_groups_per_asset', 0)
            if limit and len(selected_groups) > limit:
                # Evenly cover the supported interval for commissioning runs.
                import numpy as np
                selected_groups = [selected_groups[i] for i in np.linspace(0, len(selected_groups) - 1, limit).round().astype(int)]
            progress['planned_groups'] = len(selected_groups)
            from nuscenes.utils.splits import create_splits_scenes
            splits = create_splits_scenes()
            split = 'train' if scene in splits['train'] else 'val' if scene in splits['val'] else None
            if split is None:
                raise ValueError('Scene not in official train/validation split')
            for token in selected_groups:
                directory = output / 'groups' / token
                if (directory / 'record.json').exists() and verified_group(directory):
                    progress['completed_groups'] += 1
                    continue
                while shutil.disk_usage(output).free / 2**30 < config.get('minimum_free_gib', 40):
                    stage('waiting_for_disk')
                    time.sleep(30)
                stage('render_group:' + token)
                try:
                    if asset['kind'] == 'rigid':
                        run('prepare_rigid_pilot.py', '--asset', asset['asset_path'], '--captures', captures,
                            '--output', directory, '--group-key', token,
                            '--registration', registration, '--reuse-motion', reuse_motion, *reader)
                    else:
                        views = []
                        for name in CAMERAS:
                            row = cache['rows'][all_groups[token][name]]
                            index = lookup[Path(row['filename']).name]
                            camera = cache['cameras'][index:index + 1]
                            views.append(dict(camera=name, sample_data_token=row['token'], timestamp_us=row['timestamp'],
                                source=str(cache['images'][index]), width=int(camera.width.item()), height=int(camera.height.item()),
                                K=camera.get_intrinsics_matrices().tolist(), model_camera_to_world=camera.camera_to_worlds.tolist()))
                        write_json(directory / 'capture_plan.json', dict(views=views,capture_group_key=token))
                        run('prepare_human_pilot.py', '--asset', package, '--probe', directory / 'capture_plan.json',
                            '--prior-records', config['prior_records'], '--output', directory / 'plan.json')
                        run('export_human_motion.py', '--plan', directory / 'plan.json', '--runtime-source', config['human_runtime'],
                            '--output', directory / 'motion', human=True)
                    run('render_human_pilot.py', '--plan', directory / 'plan.json', '--captures', captures,
                        '--motion', directory / 'motion', '--output', directory / 'rendered', '--hasim', config['hasim'], '--candidate')
                    if not verified_group(directory):
                        raise ValueError('Independent output hash/contract audit failed')
                    audit = json.loads((directory / 'rendered/audit.json').read_text())
                    deduplicate_images(directory,audit,Path(config['run_root']),output)
                    description=cache['capture_group_descriptions'][token]
                    write_json(directory / 'record.json', dict(scene=scene, split=split, sample_token=description['official_sample_token'],
                        capture_group_key=token,capture_group=description,
                        instance_tokens=[asset['instance_token']], asset_id=asset['asset_id'],
                        sample_keys=[f"{scene}:{r['sample_data_token']}:{asset['instance_token']}" for r in audit['views']],
                        quality_status='pending_visual_removal_and_occlusion_review', training_quality_certified=False,
                        audit='rendered/audit.json'))
                    progress['completed_groups'] += 1
                    # Exported human arrays are reproducible intermediate files;
                    # preserve their manifest and source model, release only these new arrays.
                    if asset['kind'] == 'human':
                        for file in (directory / 'motion').glob('CAM_*.npz'):
                            file.unlink()
                except subprocess.CalledProcessError as error:
                    progress['rejected_groups'].append(dict(sample_token=token, reason=f'Stage exited {error.returncode}; see worker log'))
                    write_json(directory / 'failure.json', progress['rejected_groups'][-1])
                stage('group_finished')
            progress['state'] = 'completed_candidates' if progress['completed_groups'] else 'rejected'
            if not progress['completed_groups']:
                progress['reason'] = 'No complete six-camera groups in supported interval'
    except subprocess.CalledProcessError as error:
        if error.returncode==3:
            evidence=output/'initial/rejection.json'
            reason=json.loads(evidence.read_text())['reason'] if evidence.exists() else 'Preparation eligibility rejected; see worker log'
            progress.update(state='rejected',reason=reason)
        else:
            progress.update(state='failed',reason=f'{type(error).__name__}: {error}')
            raise
    except Exception as error:
        progress.update(state='failed', reason=f'{type(error).__name__}: {error}')
        raise
    finally:
        progress['updated'] = time.time()
        progress['seconds'] = progress['updated'] - started
        write_json(output / 'status.json', progress)


if __name__ == '__main__':
    main()
