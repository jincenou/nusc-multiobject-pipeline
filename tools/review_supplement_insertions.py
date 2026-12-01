"""Prepare reviewed candidates, fit where evidence permits, and render once.

Failure of optional source/ground fitting retains the native-box placement for
visual review; it never certifies a candidate or publishes an asset.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from supplement_library_dedup import library_index


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch', type=Path, required=True)
    p.add_argument('--gpu', type=int, required=True)
    p.add_argument('--variant', default='review_v1')
    p.add_argument('--instance-token', action='append', default=[])
    p.add_argument('--anchor-overrides', type=Path)
    p.add_argument('--adaptive-ground-z-limit-m', type=float)
    a = p.parse_args()
    if Path(a.variant).name != a.variant or a.variant in ('.', '..'):
        raise ValueError('Variant must be a single folder name')
    if a.adaptive_ground_z_limit_m is not None and not .15 <= a.adaptive_ground_z_limit_m <= .35:
        raise ValueError('Ground-informed z limit must be between 0.15 and 0.35 m')
    anchors = json.loads(a.anchor_overrides.read_text()) if a.anchor_overrides else {}
    b = a.batch.resolve()
    root = Path(__file__).resolve().parents[1]
    run = root/'experiments/full_frame_20261124'
    lease = (b/'.review_insertions.lock').open('a')
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    py = '/mnt/ojc/miniconda3/envs/nuscenes_localization_v2_splatad/bin/python'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu), PYTHONPATH=str(run/'source'),
        MPLCONFIGDIR=str(run/'mpl_cache'), OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1',
        MAX_JOBS='2', PATH=str(Path(py).parent)+':'+os.environ['PATH'])
    jobs = sorted(b.glob('ready_batches/*/vehicle_packages/*/asset.json'))
    if a.instance_token:
        jobs = [f for f in jobs if json.loads(f.read_text())['provenance']['instance_token'] in a.instance_token]
        if {json.loads(f.read_text())['provenance']['instance_token'] for f in jobs} != set(a.instance_token):
            raise ValueError('Requested instance missing from packaged batch')
    status_path = b/('insertion_review_status.json' if a.variant == 'review_v1' else a.variant+'_status.json')
    results = []
    for file in jobs:
        if (b/'STOP_INSERTION_REVIEW').exists():
            break
        if shutil.disk_usage(b).free/2**30 < 160:
            raise RuntimeError('Disk reserve reached; reviewed candidates remain on disk')
        meta = json.loads(file.read_text())
        token = meta['provenance']['instance_token']
        scene = meta['provenance']['scene_id']
        folder = b/'insertions'/file.parent.name
        out = folder/a.variant
        out.mkdir(parents=True, exist_ok=True)
        state = dict(asset=meta['uid'], scene=scene, instance_token=token, gpu=a.gpu,
                     quality_approved=False, library_published=False)
        def stage(name, **extra):
            state.update(stage=name, updated=time.time(), **extra)
            write(out/'status.json', state)
        if (out/'render/audit.json').exists():
            # Preserve finished evidence for review; no automatic re-render.
            results.append(dict(state, stage='existing_render_pending_review'))
            continue
        index, _ = library_index()
        if index.get(token):
            stage('reuse_existing', matches=index[token])
            results.append(dict(state))
            continue
        while True:
            if (b/'STOP_INSERTION_REVIEW').exists():
                return
            memory = subprocess.check_output(['nvidia-smi', '-i', str(a.gpu),
                '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True, timeout=20)
            if int(memory.strip()) >= 24000:
                break
            stage('waiting_for_gpu_headroom')
            time.sleep(15)
        captures = file.parents[2]/'ownership'/scene/'native.captures.pt'
        initial = out/'initial'
        chosen = initial
        with (out/'worker.log').open('a') as log:
            def invoke(script, *arguments):
                return subprocess.run([py, str(root/'tools'/script), *map(str, arguments)],
                    cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800).returncode
            try:
                stage('prepare_native_box_placement')
                anchor_args = ['--sample-data-token', anchors[token]] if token in anchors else []
                code = invoke('prepare_rigid_pilot.py', '--asset', file.parent/'canonical.ply',
                    '--captures', captures, '--output', initial, '--plyfile-module',
                    '/mnt/ojc/miniconda3/envs/4dgaussians/lib/python3.10/site-packages/plyfile.py', *anchor_args)
                if code:
                    stage('proportion_review_required' if code == 3 else 'prepare_failed', returncode=code)
                    results.append(dict(state))
                    continue
                stage('bind_independent_source_masks')
                mask_code = invoke('bind_source_masks.py', '--asset', file.parent, '--captures', captures,
                                   '--output', out/'masks.json', '--allow-reviewed-mild')
                if not mask_code:
                    stage('diagnose_ground')
                    ground_code = invoke('diagnose_rigid_grounding.py', '--plans', initial/'plan.json',
                        '--captures', captures, '--output', out/'ground', '--sweep-window-ms', '100')
                    if not ground_code:
                        stage('fit_shared_3d_registration')
                        ground_args = []
                        if a.adaptive_ground_z_limit_m is not None:
                            from rigid_ground_constraint import load_ground_constraint, evidence_z_bound
                            plan = json.loads((initial/'plan.json').read_text())
                            constraint = load_ground_constraint(out/'ground/report.json', initial/'plan.json')
                            bottom = [row[3] for row in plan['initial_box_from_asset'][:3]]
                            bound = evidence_z_bound(bottom, constraint, a.adaptive_ground_z_limit_m)
                            ground_args = ['--translation-bounds', '.30', '.40', str(bound)]
                        fit_code = invoke('fit_rigid.py', '--plan', initial/'plan.json', '--captures', captures,
                            '--motion', initial/'motion', '--masks', out/'masks.json', '--output', out/'fitted',
                            '--ground-report', out/'ground/report.json', *ground_args)
                        if not fit_code:
                            chosen = out/'fitted'
                        else:
                            state['fit_limitation'] = 'Ground/source fit failed; native-box placement retained for review only'
                    else:
                        state['fit_limitation'] = 'Ground diagnostic failed; native-box placement retained for review only'
                else:
                    state['fit_limitation'] = 'Insufficient bound source views; native-box placement retained for review only'
                stage('render_joint_native_opacity', selected_plan=str(chosen/'plan.json'))
                code = invoke('render_human_pilot.py', '--plan', chosen/'plan.json', '--captures', captures,
                    '--motion', chosen/'motion', '--output', out/'render', '--hasim',
                    '/mnt/ojc/workplace1/Hasim_trajectory_assets', '--candidate', '--local-edit-envelope')
                stage('rendered_pending_visual_review' if code == 0 else 'render_failed', returncode=code)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                stage('worker_error', error=str(error))
        results.append(dict(state))
        write(status_path, dict(results=results, planned=len(jobs), updated=time.time(), quality_approved=False))
    write(status_path, dict(results=results, planned=len(jobs), finished=time.time(), quality_approved=False))


if __name__ == '__main__':
    main()
