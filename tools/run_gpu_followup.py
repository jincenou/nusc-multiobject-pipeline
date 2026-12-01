"""Run one explicit GPU follow-up after named live workers and memory checks."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from gpu_reservations import live_reservations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    folder = args.spec.resolve().parent
    lease = (folder/'.followup.lock').open('a')
    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if spec['gpu'] not in range(8) or not spec['command']:
        raise ValueError('Explicit physical GPU and argv required')
    def update(stage, **extra):
        value = dict(stage=stage, gpu=spec['gpu'], updated=time.time(), **extra)
        temp = folder/'followup_status.tmp'
        temp.write_text(json.dumps(value, indent=2)+'\n')
        temp.replace(folder/'followup_status.json')
    while True:
        active = live_reservations(spec.get('wait_for_receipts', []))
        if active:
            update('waiting_predecessor', active=active)
        else:
            free = int(subprocess.check_output(['nvidia-smi', '-i', str(spec['gpu']),
                '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
            if free >= spec.get('minimum_free_gpu_mib', 24000):
                break
            update('waiting_gpu_headroom', free_mib=free)
        time.sleep(15)
    env = dict(os.environ, **spec.get('env', {}), CUDA_VISIBLE_DEVICES=str(spec['gpu']))
    with (folder/'followup.log').open('a') as log:
        child = subprocess.Popen(spec['command'], cwd=spec['cwd'], env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        update('running', pid=child.pid, command=spec['command'])
        code = child.wait()
    update('finished' if code == 0 else 'failed', returncode=code)


if __name__ == '__main__':
    main()
