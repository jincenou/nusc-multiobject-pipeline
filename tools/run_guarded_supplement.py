"""Run one already-frozen asset batch and previews with a disk reserve guard."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tools.fresh_generation_results import previews_allowed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--gpus', type=int, nargs='+', required=True)
    parser.add_argument('--gt-source-only', action='store_true')
    parser.add_argument('--fresh-cohort', type=Path, help='Pass the frozen fresh generation cohort to the producer')
    parser.add_argument('--adopt-generation-pid', type=int,
                        help='Monitor an existing batch runner without restarting generation')
    parser.add_argument('--insertion-only', action='store_true',
                        help='Run existing reviewed-package insertion with an independent guard receipt')
    parser.add_argument('--packages', type=Path,
                        help='Explicit package subset for insertion-only; generation inputs stay unchanged')
    args = parser.parse_args()
    assert args.gpus and len(set(args.gpus)) == len(args.gpus) and all(0 <= g < 8 for g in args.gpus)
    assert not (args.insertion_only and args.adopt_generation_pid)
    assert args.packages is None or args.insertion_only
    batch = args.batch.resolve()
    root = Path(__file__).resolve().parents[1]
    assert (batch / 'asset_routes.json').is_file()
    lock = (batch / ('.insertion_guard.lock' if args.insertion_only else '.guard.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status_path = batch / ('insertion_guard_status.json' if args.insertion_only else 'guard_status.json')
    supervisor_path = batch / ('insertion_supervisor.json' if args.insertion_only else 'supervisor.json')
    if status_path.exists() and not args.adopt_generation_pid:
        raise ValueError('Guard receipt already exists; inspect prior state before any resume')

    def save(path, value):
        pending = path.with_suffix('.next.json')
        pending.write_text(json.dumps(value, indent=2) + '\n')
        pending.replace(path)

    def status(stage, **extra):
        save(status_path, dict(stage=stage, pid=os.getpid(), updated=time.time(),
                              minimum_free_gib=5, stop_margin_gib=0.25, gpus=args.gpus, **extra))

    stages = ([('insertion', 'insert_reviewed_supplement_batch.py')] if args.insertion_only else
              [('generation', 'run_supplement_batch.py'), ('preview', 'review_supplement_batch_when_ready.py')])
    if args.adopt_generation_pid:
        pid = args.adopt_generation_pid
        previous = json.loads(status_path.read_text())
        assert previous['stage'] == 'generation_running' and previous['child_pid'] == pid
        assert previous['gpus'] == args.gpus
        proc = Path('/proc') / str(pid)
        command = (proc / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        expected = [sys.executable, '-B', str(root / 'tools/run_supplement_batch.py'),
                    '--batch', str(batch), '--gpus', *map(str, args.gpus)]
        if args.gt_source_only:
            expected.append('--gt-source-only')
        if args.fresh_cohort is not None:
            expected += ['--fresh-cohort', str(args.fresh_cohort)]
        assert command == expected and os.getpgid(pid) == pid
        start_ticks = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[19]
        archive = batch / 'launch_attempts' / ('adopt_' + str(time.time_ns()))
        archive.mkdir(parents=True)
        for name in ['guard_status.json', 'supervisor.json']:
            shutil.copy2(batch / name, archive / name)
        save(batch / 'supervisor.json', dict(pid=os.getpid(), started=time.time(), guard=str(status_path),
                                           adopted_generation_pid=pid))
        while proc.exists():
            fields = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
            if fields[0] == 'Z' or fields[19] != start_ticks:
                break
            free = shutil.disk_usage(batch).free / 2**30
            status('generation_running', child_pid=pid, adopted=True, free_gib=free, command=command)
            if free < 5.25:
                os.killpg(pid, signal.SIGTERM)
                time.sleep(10)
                if proc.exists():
                    remaining = (proc / 'stat').read_text().rsplit(')', 1)[1].split()
                    if remaining[0] != 'Z' and remaining[19] == start_ticks:
                        os.killpg(pid, signal.SIGKILL)
                status('disk_reserve_stop', active_stage='generation', free_gib=free)
                return 75
            time.sleep(3)
        stages = stages[1:]
    else:
        save(supervisor_path, dict(pid=os.getpid(), started=time.time(), guard=str(status_path)))
    for stage, tool in stages:
        if shutil.disk_usage(batch).free < 5.25 * 2**30:
            status('disk_reserve_stop_before_' + stage)
            return 75
        if stage == 'preview':
            current = json.loads((batch / 'batch_status.json').read_text())
            if not previews_allowed(current['stage'],args.fresh_cohort is not None):
                status('generation_not_complete', generation_stage=current['stage'])
                return 1
        command = [sys.executable, '-B', str(root / 'tools' / tool), '--batch', str(batch),
                   '--gpus', *map(str, args.gpus)]
        if stage == 'generation' and args.gt_source_only:
            command.append('--gt-source-only')
        if stage == 'generation' and args.fresh_cohort is not None:
            command += ['--fresh-cohort', str(args.fresh_cohort)]
        if stage == 'insertion' and args.packages is not None:
            command += ['--packages', str(args.packages.resolve())]
        with (batch / (stage + '_guarded.log')).open('a') as log:
            child = subprocess.Popen(command, cwd=root, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            status(stage + '_running', child_pid=child.pid, command=command)
            while child.poll() is None:
                free = shutil.disk_usage(batch).free / 2**30
                if free < 5.25:
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                    status('disk_reserve_stop', active_stage=stage, free_gib=free, child_returncode=child.returncode)
                    return 75
                status(stage + '_running', child_pid=child.pid, free_gib=free, command=command)
                time.sleep(3)
            if child.returncode:
                status(stage + '_failed', returncode=child.returncode)
                return child.returncode
        if stage == 'preview':
            result = json.loads((batch / 'asset_review_status.json').read_text())
            if result['returncode']:
                status('preview_failed', result=result)
                return 1
    status('completed_pending_direct_insertion_review' if args.insertion_only else 'completed_pending_direct_geometry_review')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
