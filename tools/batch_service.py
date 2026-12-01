"""Resumable, GPU-aware candidate generation; never auto-certifies quality."""
import argparse
from collections import Counter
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

from batch_worker import write_json, verified_group

ROOT = Path(__file__).resolve().parents[1]


def source_digest():
    sources = sorted(ROOT.glob('*.py')) + sorted((ROOT / 'tools').glob('*.py'))
    return hashlib.sha256(b''.join(str(p.relative_to(ROOT)).encode() + p.read_bytes() for p in sources)).hexdigest()


def build_jobs(config):
    inventory = json.loads(Path(config['inventory']).read_text())
    checkpoints = {}
    for checkpoint in inventory['checkpoints']:
        if checkpoint['step'] < 30000:
            continue
        # Prefer full-scene training; never choose an arbitrary half-train run.
        text = Path(checkpoint['config']).read_text()
        if 'train_split_fraction: 1.0' not in text:
            continue
        old = checkpoints.get(checkpoint['scene'])
        if old is None or checkpoint['step'] > old['step']:
            checkpoints[checkpoint['scene']] = checkpoint
    run_root = Path(config['run_root'])
    allow = set(config.get('asset_allowlist', []))
    jobs = []
    seen = set()
    for asset in inventory['assets']:
        key = (asset['scene'], asset['instance_token'])
        if not asset['identity_verified'] or asset['scene'] not in checkpoints or key in seen:
            continue
        if allow and asset['asset_id'] not in allow:
            continue
        if asset['kind'] == 'rigid':
            path = Path(asset['asset_path']).parent / 'source_camera.json'
            if not path.exists() or not asset.get('heading_verified'):
                continue
            refs = json.loads(path.read_text())['real_images']
            count = sum(r.get('real_view_eligible', False) and r.get('quality_review', {}).get('review', {}).get('occlusion') in ['none', None] for r in refs)
            if count < 2:
                continue
        seen.add(key)
        identifier = hashlib.sha256(':'.join(key).encode()).hexdigest()[:16]
        job = dict(asset=asset, checkpoint=checkpoints[asset['scene']], id=identifier,
                   output=str(run_root / 'assets' / identifier))
        job_path = run_root / 'jobs' / (identifier + '.json')
        write_json(job_path, job)
        jobs.append((job_path, job))
    # Prefer known commissioning cases, then interleave kinds by scene.
    priority = config.get('priority_instances', [])
    jobs.sort(key=lambda pair: (priority.index(pair[1]['asset']['instance_token']) if pair[1]['asset']['instance_token'] in priority else len(priority), pair[1]['asset']['scene'], pair[1]['asset']['kind']))
    return jobs


def gpu_memory():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, check=True, timeout=20)
    return {line.split(',')[0].strip(): int(line.split(',')[1]) for line in result.stdout.splitlines()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--plan-only', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config['run_root'])
    root.mkdir(parents=True, exist_ok=True)
    if args.plan_only:
        jobs = build_jobs(config)
        print(json.dumps(dict(jobs=len(jobs), kinds=dict(Counter(j['asset']['kind'] for _, j in jobs)), run_root=str(root))))
        return
    with (root / '.service.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fingerprint = hashlib.sha256(args.config.read_bytes() + source_digest().encode()).hexdigest()
        identity = root / 'recipe.json'
        if identity.exists() and json.loads(identity.read_text())['fingerprint'] != fingerprint:
            raise ValueError('Code or configuration changed: use a new run_root to preserve reproducibility')
        write_json(identity, dict(fingerprint=fingerprint, source_sha256=source_digest(), config=str(args.config.resolve())))
        jobs = build_jobs(config)
        live = {}
        stop = False
        started = time.time()
        last_gallery_groups = -1

        def finish_current(signum, frame):
            nonlocal stop
            stop = True

        signal.signal(signal.SIGTERM, finish_current)
        signal.signal(signal.SIGINT, finish_current)
        # A crash may leave live children. Their per-job flock prevents duplicate
        # generation; process identities in status are informational only.
        while True:
            for key, entry in list(live.items()):
                code = entry['process'].poll()
                if code is not None:
                    entry['log'].close()
                    status_path = Path(entry['job']['output']) / 'status.json'
                    status = json.loads(status_path.read_text()) if status_path.exists() else {}
                    if status.get('state') in [None, 'running']:
                        status.update(state='failed', reason=f'Worker exited {code}', updated=time.time())
                        write_json(status_path, status)
                    del live[key]
            states = Counter()
            pending = []
            external = []
            groups = 0
            for path, job in jobs:
                file = Path(job['output']) / 'status.json'
                state = json.loads(file.read_text()) if file.exists() else {}
                current = state.get('state', 'pending')
                groups += state.get('completed_groups', 0)
                if job['id'] not in live and current == 'completed_candidates':
                    outputs = list((Path(job['output']) / 'groups').glob('*/record.json'))
                    # Verify once after service start/restart, not on every poll.
                    if job.get('_resume_verified') is not True:
                        if len(outputs) != state['completed_groups'] or not all(verified_group(p.parent) for p in outputs):
                            current = 'pending'
                        else:
                            job['_resume_verified'] = True
                states[current] += 1
                if job['id'] not in live and current in ['pending', 'running']:
                    lock_path = Path(job['output']) / '.lock'
                    lock_path.parent.mkdir(parents=True, exist_ok=True)
                    with lock_path.open('a') as check:
                        try:
                            fcntl.flock(check, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            launch = Path(job['output']) / 'launch.json'
                            external.append(json.loads(launch.read_text()) if launch.exists() else {})
                        else:
                            pending.append((path, job))
            free_gib = shutil.disk_usage(root).free / 2**30
            reason = None
            if stop or (root / 'STOP_AFTER_CURRENT').exists():
                stop = True
                reason = 'draining'
            elif free_gib < config.get('minimum_free_gib', 40):
                reason = 'waiting_for_disk'
            elif pending and len(live) + len(external) < config.get('parallel_assets', 2):
                try:
                    free = gpu_memory()
                    busy = {v['gpu'] for v in live.values()} | {str(v.get('gpu')) for v in external}
                    available = sorted([str(g) for g in config['gpus'] if str(g) not in busy and free.get(str(g), 0) >= config.get('minimum_free_gpu_mib', 22000)], key=lambda g: free[g], reverse=True)
                    for gpu in available:
                        if not pending or len(live) + len(external) >= config.get('parallel_assets', 2):
                            break
                        path, job = pending.pop(0)
                        directory = Path(job['output'])
                        directory.mkdir(parents=True, exist_ok=True)
                        log = (directory / 'worker.log').open('a')
                        command = [config['scene_python'], '-B', str(ROOT / 'tools/batch_worker.py'),
                                   '--job', str(path), '--config', str(args.config.resolve()), '--gpu', gpu]
                        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
                        live[job['id']] = dict(process=process, log=log, gpu=gpu, job=job)
                        write_json(directory / 'launch.json', dict(pid=process.pid, gpu=gpu, started=time.time(), command=command))
                    if pending and not available:
                        reason = 'waiting_for_gpu'
                except (OSError, subprocess.SubprocessError) as error:
                    reason = f'gpu_probe_unavailable: {error}'
            state = 'draining' if stop else reason or 'running'
            if not live and not external and (stop or not pending):
                state = 'stopped' if stop else 'finished'
            write_json(root / 'service_status.json', dict(pid=os.getpid(), started=started, updated=time.time(),
                state=state, jobs=len(jobs), job_states=dict(states), completed_candidate_groups=groups,
                certified_groups=0, free_disk_gib=round(free_gib, 2),
                active=[dict(asset_id=e['job']['asset']['asset_id'], pid=e['process'].pid, gpu=e['gpu']) for e in live.values()],
                inherited_active_workers=external,
                note='Candidate generation only; removal, identity and occlusion require final review. Target blur is ignored.'))
            if groups != last_gallery_groups or state in ['finished', 'stopped']:
                from review_gallery import build
                build(root)
                last_gallery_groups = groups
            if state in ['finished', 'stopped']:
                break
            time.sleep(config.get('poll_seconds', 15))


if __name__ == '__main__':
    main()
