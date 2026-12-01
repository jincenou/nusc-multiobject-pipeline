"""Start one frozen validation pilot only after every planned reconstruction finishes."""
import argparse
from collections import Counter
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(path)


def training_gate(spec):
    jobs = {}
    try:
        for path in spec['training_states']:
            jobs.update(json.loads(Path(path).read_text())['jobs'])
    except (OSError, ValueError, KeyError):
        return False, 'training_state_unavailable', {}
    expected = set(spec['expected_scenes'])
    counts = dict(Counter(jobs.get(scene, {}).get('status', 'missing') for scene in expected))
    if any(jobs.get(scene, {}).get('status') != 'trained_pending_audit' for scene in expected):
        return False, 'waiting_for_all_training', counts
    for scene in expected:
        job = jobs[scene]
        attempts = job.get('attempts', [])
        if not attempts or attempts[-1].get('exit_code') != 0:
            return False, 'waiting_for_successful_exit', counts
        checkpoint = job.get('checkpoint')
        if not checkpoint or Path(checkpoint).name != 'step-000030000.ckpt' or not Path(checkpoint).is_file():
            return False, 'hold_missing_final_checkpoint', counts
        # A status file alone does not prove the trainer has exited. A reused
        # PID conservatively delays validation until investigated.
        try:
            os.kill(attempts[-1]['pid'], 0)
        except ProcessLookupError:
            pass
        except PermissionError:
            return False, 'waiting_for_trainer_exit', counts
        else:
            return False, 'waiting_for_trainer_exit', counts
    return True, 'all_training_finished', counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text())
    if not spec['expected_scenes'] or len(set(spec['expected_scenes'])) != len(spec['expected_scenes']):
        raise ValueError('Require the complete distinct scene list')
    root = Path(spec['control_root']); root.mkdir(parents=True, exist_ok=True)
    with (root/'.deferred.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = root/'deferred_status.json'
        if status_path.exists():
            previous = json.loads(status_path.read_text())
            if previous['state'] in ['validation_finished_pending_review', 'validation_failed', 'validating']:
                raise ValueError('Previous pilot requires inspection; never restart automatically')
        while True:
            ready, reason, counts = training_gate(spec)
            state = dict(state=reason, pid=os.getpid(), updated=time.time(), training_counts=counts,
                         expected_scenes=len(spec['expected_scenes']), gpu_task_started=False,
                         training_quality_certified=False)
            if args.check_only:
                print(json.dumps(state)); return
            if ready:
                for name, digest in spec['file_sha256'].items():
                    if hashlib.sha256(Path(name).read_bytes()).hexdigest() != digest:
                        state.update(state='hold_changed_frozen_input', changed_file=name)
                        write(status_path, state); return
                if shutil.disk_usage(root).free/2**30 < spec['minimum_free_gib']:
                    state['state'] = 'waiting_for_disk'
                else:
                    try:
                        result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free,utilization.gpu',
                            '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True, timeout=20)
                        candidates = []
                        for row in result.stdout.splitlines():
                            gpu, free, utilization = [int(x.strip()) for x in row.split(',')]
                            if gpu in spec['gpus'] and free >= spec['minimum_free_gpu_mib'] and utilization <= 10:
                                candidates.append((free, gpu))
                    except (OSError, ValueError, subprocess.SubprocessError):
                        candidates = []
                    if not candidates:
                        state['state'] = 'waiting_for_idle_gpu'
                    else:
                        gpu = max(candidates)[1]
                        env = os.environ.copy(); env.update(spec['environment'], CUDA_VISIBLE_DEVICES=str(gpu))
                        env['PATH'] = str(Path(spec['command'][0]).parent)+':'+env.get('PATH','')
                        state.update(state='validating', gpu=gpu, gpu_task_started=True, command=spec['command'])
                        write(status_path, state)
                        with (root/'deferred_render.log').open('a') as log:
                            try:
                                result = subprocess.run(spec['command'], env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, pass_fds=(lease.fileno(),),
                                    timeout=spec.get('timeout_seconds', 900))
                                code = result.returncode
                            except subprocess.TimeoutExpired:
                                code = -1
                        report_path = Path(spec['output'])/'status.json'
                        report = json.loads(report_path.read_text()) if report_path.exists() else {}
                        success = code == 0 and report.get('state') == 'finished_candidates'
                        state.update(state='validation_finished_pending_review' if success else 'validation_failed',
                                     exit_code=code, updated=time.time(), report=str(report_path))
                        write(status_path, state)
                        return
            write(status_path, state)
            time.sleep(30)


if __name__ == '__main__':
    main()
