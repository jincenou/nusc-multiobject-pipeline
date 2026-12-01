"""Check active GPU processes and TensorBoard progress without loading models."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import time


def csv(command):
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return [[part.strip() for part in line.split(',')] for line in result.stdout.splitlines() if line.strip()]


def check(root):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    state = json.loads((root / 'queue_status.json').read_text())
    for name in ['followup', 'optimized']:
        followup = root / (name+'_status.json')
        if followup.exists():
            state['jobs'].update(json.loads(followup.read_text())['jobs'])
    gpu_map = {uuid: int(index) for index, uuid in csv([
        'nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader,nounits'])}
    processes = {int(pid): (gpu_map[uuid], memory) for uuid, pid, memory in csv([
        'nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory', '--format=csv,noheader,nounits'])}
    now = time.time()
    rows = []
    for scene, job in state['jobs'].items():
        if job['status'] != 'running' or not job.get('attempts'):
            continue
        attempt = job['attempts'][-1]
        log = Path(attempt['log']).read_text(errors='replace')
        row = dict(scene=scene, gpu=attempt['gpu'], pid=attempt['pid'], status=job['status'],
                   phase='training' if 'Scene setup completed' in log else
                   'initializing' if 'Scene setup lease acquired' in log else 'waiting_setup',
                   traceback='Traceback (most recent call last)' in log)
        runtime = root / 'scenes' / scene / 'runtime_status.json'
        if runtime.exists():
            current = json.loads(runtime.read_text())
            if current.get('pid') == attempt['pid']:
                row['phase'] = current['phase']
        process = processes.get(attempt['pid'])
        row['gpu_process_matches'] = process is not None and process[0] == attempt['gpu']
        if process:
            row['gpu_memory_mib'] = process[1]
        directory = root / 'models' / scene / 'splatad/reconstruction'
        if list(directory.glob('events*')):
            accumulator = EventAccumulator(str(directory), size_guidance={'scalars': 0})
            accumulator.Reload()
            if 'Train Loss' in accumulator.Tags()['scalars']:
                losses = accumulator.Scalars('Train Loss')
                last = losses[-1]
                row.update(step=last.step, loss=last.value,
                           all_recorded_losses_finite=all(math.isfinite(x.value) for x in losses),
                           metrics_age_s=max(0, round(time.time()-last.wall_time)))
        row['healthy_training'] = bool(row['gpu_process_matches'] and row.get('step', 0) >= 10
            and row.get('all_recorded_losses_finite') and row.get('metrics_age_s', 9999) < 180
            and not row['traceback'] and row['status'] == 'running' and row['phase']=='training')
        rows.append(row)
    result = dict(checked=now, jobs=rows,
                  all_eight_training=len(rows) == 8 and {row['gpu'] for row in rows} == set(range(8))
                  and all(row['healthy_training'] for row in rows))
    tmp = root / 'startup_verification.tmp'
    tmp.write_text(json.dumps(result, indent=2) + '\n')
    tmp.replace(root / 'startup_verification.json')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    result = check(args.root.resolve())
    for row in result['jobs']:
        print(json.dumps(row), flush=True)
    print('all_eight_training:', result['all_eight_training'])
