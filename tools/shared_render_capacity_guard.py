"""Reserve only idle local leases on cards below a pre-load memory floor.

Existing workers are untouched. All eight cards become eligible again when
their free memory recovers. This process never loads CUDA or launches renders.
"""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import os
import subprocess
import time


class CapacityGuard:
    def __init__(self, root, minimum_mib):
        self.root = Path(root)
        self.minimum_mib = minimum_mib
        self.held = {}

    def release(self, gpu):
        handle = self.held.pop(gpu)
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()

    def step(self, memory):
        assert set(memory) == set(range(8)) and all(v >= 0 for v in memory.values())
        busy = []
        for gpu in range(8):
            if memory[gpu] >= self.minimum_mib:
                if gpu in self.held:
                    self.release(gpu)
            elif gpu not in self.held:
                handle = (self.root/f'{gpu}.lock').open('a')
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    busy.append(gpu)
                else:
                    self.held[gpu] = handle
        return dict(protected_idle_cards=sorted(self.held), active_primary_leases_untouched=busy)

    def close(self):
        for gpu in list(self.held):
            self.release(gpu)


def read(p):
    return json.loads(Path(p).read_text())


def write(p, value):
    temp = p.with_suffix('.tmp.json')
    temp.write_text(json.dumps(value, indent=2)+'\n')
    temp.replace(p)


def live(launch):
    try:
        fields = (Path('/proc')/str(launch['pid'])/'stat').read_text().rsplit(')', 1)[1].split()
        return fields[0] != 'Z' and fields[19] == str(launch['start_ticks'])
    except FileNotFoundError:
        return False


def run(fresh, output, minimum_mib):
    assert not (output/'execution.json').exists(), 'Inspect previous execution; use a new observation directory'
    policy = read(fresh/'parallel_resource_authorization_20261130.json')
    assert policy['secondary_render_minimum_free_gpu_mib'] >= minimum_mib > policy['shared_render_minimum_free_gpu_mib']
    generation = read(fresh/'generation_completion_audit01/summary.json')
    assert generation['all_generation_terminal'], 'This guard is for the final render phase only'
    queues = [fresh/f'joint{n}' for n in [98, 100, 101]]
    dataset = Path(read(queues[0]/'queue.json')['dataset'])
    assert all(Path(read(q/'queue.json')['dataset']) == dataset for q in queues)
    output.mkdir(parents=True, exist_ok=True)
    with (output/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(output/'execution.json', dict(created=time.time(), pid=os.getpid(),
            script=str(Path(__file__).resolve()), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            minimum_free_before_new_lease_mib=minimum_mib, primary_lease_root=str(dataset/'.gpu_leases'),
            queue_paths=list(map(str, queues)), active_workers_interrupted=False, gpu_models_loaded=False))
        guard = CapacityGuard(dataset/'.gpu_leases', minimum_mib)
        try:
            while True:
                controllers = [dict(queue=q.name, **read(q/'launch.json')) for q in queues]
                for row in controllers:
                    row['live'] = live(row)
                if not any(row['live'] for row in controllers):
                    break
                raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                    '--format=csv,noheader,nounits'], text=True, timeout=15)
                memory = {int(i): int(v) for i,v in (line.split(',') for line in raw.splitlines())}
                changes = guard.step(memory)
                write(output/'status.json', dict(updated=time.time(), state='protecting_future_leases',
                    pid=os.getpid(), minimum_free_gpu_mib=minimum_mib, memory_free_mib=memory,
                    live_queues=[r['queue'] for r in controllers if r['live']], **changes))
                time.sleep(3)
        except Exception as error:
            write(output/'status.json', dict(updated=time.time(), state='failed_leases_released', reason=str(error)))
            raise
        finally:
            guard.close()
        write(output/'status.json', dict(updated=time.time(), state='finished_leases_released', pid=os.getpid()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fresh', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--minimum-free-gpu-mib', type=int, default=16384)
    a = p.parse_args()
    run(a.fresh.resolve(), a.output.resolve(), a.minimum_free_gpu_mib)
