"""Drain the named service before resuming its queue under a new configuration."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from gpu_reservations import live_reservations
from batch_worker import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--predecessor', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    root = Path(config['run_root'])
    while live_reservations([args.predecessor]):
        write_json(args.receipt, dict(pid=os.getpid(), state='waiting_for_current_scenes', updated=time.time()))
        time.sleep(15)
    # This marker is consumed only after the exact predecessor has exited.
    (root/'STOP_AFTER_CURRENT').unlink(missing_ok=True)
    command = [config.get('control_python', '/mnt/ojc/miniconda3/bin/python'),
               str(Path(__file__).with_name('scene_pair_service.py')), '--config', str(args.config)]
    child = subprocess.Popen(command)
    write_json(args.receipt, dict(pid=os.getpid(), child_pid=child.pid,
        state='running_scene_ready_service', command=command, updated=time.time()))
    code = child.wait()
    write_json(args.receipt, dict(pid=os.getpid(), state='finished' if code == 0 else 'failed',
        returncode=code, updated=time.time()))
    raise SystemExit(code)


if __name__ == '__main__':
    main()
