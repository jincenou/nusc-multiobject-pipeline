"""Run prepared SplatAD scenes on available GPUs with one unified run directory.

The queue lock is inherited by trainers so a supervisor restart cannot duplicate
orphaned training jobs. Completed training still requires independent quality audit.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import zipfile


def write(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(directory, final_step=None):
    candidates = sorted(directory.glob('step-*.ckpt'), reverse=True)
    for path in candidates:
        if final_step is not None and path.name != 'step-%09d.ckpt' % final_step:
            continue
        try:
            with zipfile.ZipFile(path) as archive:
                if any(name.endswith('/data.pkl') for name in archive.namelist()):
                    return path
        except (OSError, zipfile.BadZipFile):
            continue
    return None


def free_gpus():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free',
                             '--format=csv,noheader,nounits'], check=True,
                            capture_output=True, text=True)
    return {int(i): int(m) for i, m in (line.split(',') for line in result.stdout.splitlines())}


def available_ram_gib():
    rows = dict(line.split(':', 1) for line in Path('/proc/meminfo').read_text().splitlines())
    return int(rows['MemAvailable'].split()[0]) / 2**20


def external_busy_gpus(paths, allowed):
    """Keep the first wave's GPU leases until its supervisor records completion."""
    busy = set()
    for path in paths:
        try:
            state = json.loads(Path(path).read_text())
            for record in state['jobs'].values():
                if record['status'] in ('running', 'pending', 'waiting_for_resources'):
                    if not record.get('attempts'):
                        return set(allowed)
                    busy.add(record['attempts'][-1]['gpu'])
        except (OSError, ValueError, KeyError):
            return set(allowed)
    return busy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--name', default='queue', choices=['queue', 'followup', 'optimized'])
    args = parser.parse_args()
    root = args.root.resolve()
    lock = (root / ('.' + args.name + '.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = json.loads((root / (args.name + '_manifest.json')).read_text())
    for name, digest in manifest['file_sha256'].items():
        if sha(Path(name)) != digest:
            raise ValueError('Frozen input changed: ' + name)
    state_path = root / (args.name + '_status.json')
    state = json.loads(state_path.read_text()) if state_path.exists() else {'jobs': {}}
    state.update(pid=os.getpid(), status='running', quality_approved=False)
    active = {}
    for job in manifest['jobs']:
        scene = job['scene']
        record = state['jobs'].setdefault(scene, {'status': 'pending', 'attempts': []})
        if record['status'] in ('running', 'waiting_for_resources'):
            # Exclusive inherited lock proves no previous trainer is still alive.
            record['status'] = 'pending'
        if record['status'] == 'failed':
            continue  # failures need diagnosis, not an infinite retry loop
    logs = root / 'logs'
    logs.mkdir(exist_ok=True)
    while True:
        for scene, (proc, stream, attempt, directory) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            stream.close()
            final = checkpoint(directory, manifest['iterations'] - 1)
            attempt.update(finished=time.time(), exit_code=code)
            record = state['jobs'][scene]
            record.update(status='trained_pending_audit' if code == 0 and final else 'failed',
                          checkpoint=str(final) if final else None)
            write(root / 'scenes' / scene / 'training_result.json', record)
            del active[scene]
        pending = [j for j in manifest['jobs'] if state['jobs'][j['scene']]['status'] in
                   ('pending', 'waiting_for_resources')]
        if not pending and not active:
            state['status'] = ('finished_with_failures' if any(j['status'] == 'failed' for j in state['jobs'].values())
                               else 'training_finished_pending_audit')
            state['updated'] = time.time()
            write(state_path, state)
            return
        try:
            available = free_gpus()
            state.pop('gpu_query_error', None)
        except (OSError, subprocess.SubprocessError) as exc:
            available = {}
            state['gpu_query_error'] = str(exc)
        allowed = manifest.get('gpus', list(range(8)))
        busy = {item[2]['gpu'] for item in active.values()}
        busy |= external_busy_gpus(manifest.get('external_queue_states', []), allowed)
        for job in pending:
            record = state['jobs'][job['scene']]
            candidates = [job['gpu']] if 'gpu' in job else allowed
            gpu = next((g for g in candidates if g not in busy and
                        available.get(g, 0) >= manifest['minimum_free_gpu_mib']), None)
            free_disk = shutil.disk_usage(root).free / 2**30
            if gpu is None:
                record.update(status='waiting_for_resources', reason='GPU free memory below threshold')
                continue
            if available_ram_gib() < manifest.get('minimum_available_ram_gib', 64) + (len(active) + 1) * 24:
                record.update(status='waiting_for_resources', reason='Host memory reserve')
                continue
            if free_disk < manifest['disk_reserve_gib'] + (len(active) + 1) * manifest['checkpoint_budget_gib']:
                record.update(status='waiting_for_resources', reason='Disk reserve')
                continue
            directory = root / 'models' / job['scene'] / 'splatad' / 'reconstruction' / 'nerfstudio_models'
            command = [manifest['python'], '-u', '-B', str(root / 'code' / manifest.get('training_entrypoint','train_reconstruction.py')),
                       '--prepared', job['prepared'], '--source', str(root / 'source'),
                       '--output', str(root / 'models'), '--iterations', str(manifest['iterations']),
                       '--setup-lock', str(root / '.setup.lock')]
            if manifest.get('setup_slots'):
                command.extend(['--setup-slots',str(manifest['setup_slots']), '--runtime-status',
                                str(root / 'scenes' / job['scene'] / 'runtime_status.json')])
            if manifest.get('disable_thp'):
                command.append('--disable-thp')
            if manifest.get('audit_script'):
                command.extend(['--audit-script',manifest['audit_script'],'--hasim',manifest['hasim']])
            latest = checkpoint(directory)
            if latest:
                command.extend(['--load-dir', str(directory)])
                # Trainer selects the latest named checkpoint, so don't hide an incomplete later save.
                if latest != max(directory.glob('step-*.ckpt')):
                    record.update(status='failed', reason='Incomplete latest checkpoint requires inspection')
                    continue
            elif directory.exists() and any(directory.glob('step-*.ckpt')):
                record.update(status='failed', reason='No readable checkpoint; inspect partial files')
                continue
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='4', MAX_JOBS='2',
                       TORCH_EXTENSIONS_DIR=str(root / 'torch_extensions'),
                       MPLCONFIGDIR=str(root / 'mpl_cache'), PYTHONUNBUFFERED='1')
            if manifest.get('disable_thp'):
                env['NUMPY_MADVISE_HUGEPAGE']='0'
            env['PATH'] = str(Path(manifest['python']).parent) + ':' + env.get('PATH', '')
            log = logs / (job['scene'] + '.log')
            stream = log.open('a')
            proc = subprocess.Popen(command, env=env, cwd=root, stdin=subprocess.DEVNULL,
                                    stdout=stream, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))
            attempt = dict(pid=proc.pid, gpu=gpu, started=time.time(), command=command, log=str(log),
                           resumed_from=str(latest) if latest else None)
            record['attempts'].append(attempt)
            record.update(status='running', reason=None)
            active[job['scene']] = (proc, stream, attempt, directory)
            busy.add(gpu)
            print(json.dumps(dict(event='launched', scene=job['scene'], **attempt)), flush=True)
        state['updated'] = time.time()
        state['free_gpu_mib'] = available
        state['free_disk_gib'] = shutil.disk_usage(root).free / 2**30
        write(state_path, state)
        time.sleep(10)


if __name__ == '__main__':
    main()
