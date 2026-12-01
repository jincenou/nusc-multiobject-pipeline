"""Run immutable local-edit experiments and evidence checks in a detached queue.

No automatic visual acceptance or publication. An interrupted job is held for
process inspection before manual recovery; an old status file is not liveness.
"""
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
import time

from batch_worker import write_json
from batch_service import gpu_memory, source_digest

ROOT = Path(__file__).resolve().parents[1]


def commands(job, config_path, output, gpu, python):
    """A failure stops this sequence before later reports can imply success."""
    common = [python, '-B']
    return [
        ('render', common + [str(ROOT/'tools/review_local_envelope.py'),
            '--job', str(job), '--config', str(config_path), '--output', str(output),
            '--gpu', gpu, '--sample-count', '0']),
        ('contracts', common + [str(ROOT/'tools/audit_candidates.py'),
            '--run-root', str(output), '--output', str(output/'contracts.json')]),
        ('geometry', common + [str(ROOT/'tools/audit_human_silhouettes.py'),
            '--run-root', str(output), '--output', str(output/'geometry_all_records.json')]),
        ('review_book', common + [str(ROOT/'tools/review_books.py'),
            '--run-root', str(output), '--local-envelope-crops',
            '--output', str(output/'review')]),
    ]


def validate_stage(stage, output):
    """Do not treat exit code zero, a partial snapshot, or flagged geometry as approval."""
    status = json.loads((output/'status.json').read_text())
    if status['state'] != 'finished_pending_visual_review' or status['completed_groups'] != status['groups']:
        raise ValueError('Render did not finish the full source interval')
    if stage in {'contracts', 'geometry', 'review_book'}:
        report = json.loads((output/'contracts.json').read_text())
        if report['failures'] or report['conflicting_duplicate_exposures'] or report['contract_passed_groups'] != status['groups']:
            raise ValueError('Incomplete or failed independent contract audit')
    if stage in {'geometry', 'review_book'}:
        report = json.loads((output/'geometry_all_records.json').read_text())
        if report['checked_group_views'] != status['groups'] or report['unavailable']:
            raise ValueError('Incomplete source-camera geometry evidence')
        # Flags stay available for review: never silently convert them to pass.
    if stage == 'review_book':
        report = json.loads((output/'review/index.json').read_text())
        if not report['pages'] or not report['local_envelope_crops']:
            raise ValueError('Missing complete changed-exposure review book')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.manifest.read_text());config_path = Path(spec['config'])
    config = json.loads(config_path.read_text());root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    jobs = [Path(p).resolve() for p in spec['jobs']]
    ids = [json.loads(p.read_text())['id'] for p in jobs]
    if len(set(ids)) != len(ids):raise ValueError('Duplicate physical-instance jobs')
    if any(json.loads(p.read_text())['asset']['kind'] != 'human' for p in jobs):
        raise ValueError('This queue uses human source geometry evidence')
    gpus = [str(g) for g in spec['gpus']]
    parallel = int(spec.get('max_parallel', 2))
    if not gpus or len(set(gpus)) != len(gpus) or not 1 <= parallel <= len(gpus):
        raise ValueError('Invalid GPU scheduling configuration')
    minimum_gpu = max(int(config['minimum_free_gpu_mib']), int(spec.get('minimum_free_gpu_mib', 0)))
    minimum_disk = max(float(config['minimum_free_gib']), float(spec.get('minimum_free_gib', 0)))
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    recipe = dict(manifest_sha256=sha(args.manifest), config_sha256=sha(config_path),
                  source_sha256=source_digest(), jobs={str(p):sha(p) for p in jobs})
    with (root/'.queue.lock').open('a') as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (root/'recipe.json').exists() and json.loads((root/'recipe.json').read_text()) != recipe:
            raise ValueError('Queue recipe changed; use a new output directory')
        write_json(root/'recipe.json', recipe)
        states = {};live = {};stopping = False
        for job, identifier in zip(jobs, ids):
            path = root/'states'/(identifier+'.json')
            row = json.loads(path.read_text()) if path.exists() else dict(state='pending', job=str(job), id=identifier)
            if row['state'] == 'running':
                row.update(state='held_interrupted', reason='Inspect old worker/process group before explicitly resuming this job')
                write_json(path, row)
            states[identifier] = row

        def stop(signum, frame):
            nonlocal stopping
            stopping = True
        signal.signal(signal.SIGTERM, stop);signal.signal(signal.SIGINT, stop)

        def launch(identifier, stage_index, gpu):
            row = states[identifier];output = root/'assets'/identifier
            steps = commands(Path(row['job']), config_path, output, gpu, config['scene_python'])
            stage, command = steps[stage_index]
            log_path = root/'logs'/(identifier+'.log');log_path.parent.mkdir(exist_ok=True)
            log = log_path.open('a');log.write('\n'+json.dumps(dict(started=time.time(), stage=stage, command=command))+'\n');log.flush()
            env = os.environ.copy();env.update(OMP_NUM_THREADS='4', MPLCONFIGDIR=config['mpl_config'])
            # The worker inherits the queue lease; a parent crash cannot start a
            # duplicate queue while that worker remains alive.
            proc = subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lease.fileno(),))
            row.update(state='running', stage=stage, pid=proc.pid, gpu=gpu, updated=time.time(), output=str(output))
            write_json(root/'states'/(identifier+'.json'),row)
            live[identifier] = dict(process=proc, log=log, gpu=gpu, stage_index=stage_index)

        while True:
            for identifier, entry in list(live.items()):
                code = entry['process'].poll()
                if code is None:continue
                entry['log'].close();del live[identifier];row = states[identifier]
                try:
                    if code != 0:raise ValueError(f"{row['stage']} exited {code}")
                    validate_stage(row['stage'], Path(row['output']))
                except (OSError, KeyError, ValueError) as error:
                    row.update(state='failed', exit_code=code, error=str(error), updated=time.time())
                else:
                    if entry['stage_index'] < 3:
                        launch(identifier, entry['stage_index']+1, entry['gpu']);continue
                    row.update(state='ready_for_visual_review', updated=time.time())
                write_json(root/'states'/(identifier+'.json'),row)
            pending = [identifier for identifier,row in states.items() if row['state']=='pending']
            memory = {};resource_error = None
            if pending and not stopping and len(live)<parallel:
                try:memory = gpu_memory()
                except (OSError, ValueError, subprocess.SubprocessError) as error:resource_error = str(error)
                reserved = {entry['gpu'] for entry in live.values()}
                free = shutil.disk_usage(root).free/1024**3
                for gpu in gpus:
                    if len(live)>=parallel or not pending or free<minimum_disk:break
                    if gpu in reserved or memory.get(gpu,0)<minimum_gpu:continue
                    launch(pending.pop(0),0,gpu)
            finished = not live and (not pending or stopping)
            write_json(root/'status.json',dict(state='stopped' if stopping and finished else 'finished_pending_visual_review' if finished else 'running',
                pid=os.getpid(), updated=time.time(), counts=dict(Counter(row['state'] for row in states.values())),
                active=list(live), gpu_free_mib=memory, free_disk_gib=shutil.disk_usage(root).free/1024**3,
                resource_error=resource_error, training_quality_certified=False))
            if finished:break
            time.sleep(10)


if __name__ == '__main__':main()
