"""Wait for inherited training leases, recover finished results, then resume queue."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import runpy
import time

from batch_worker import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    module = runpy.run_path(str(root/'code/reconstruction_queue.py'))
    receipt = root/'operations/six_gpu_partition_20261125/status.json'
    receipt.parent.mkdir(parents=True, exist_ok=True)
    with (root/'.queue.lock').open('a') as lease:
        while True:
            try:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                write_json(receipt, dict(pid=os.getpid(), state='waiting_existing_training_leases', updated=time.time()))
                time.sleep(15)
        state = json.loads((root/'queue_status.json').read_text())
        manifest = json.loads((root/'queue_manifest.json').read_text())
        recovered = []
        for scene, record in state['jobs'].items():
            if record['status'] != 'running':
                continue
            final = module['checkpoint'](root/'models'/scene/'splatad/reconstruction/nerfstudio_models', manifest['iterations']-1)
            runtime_path = root/'scenes'/scene/'runtime_status.json'
            runtime = json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
            ok = final is not None and runtime.get('phase') == 'training_finished_pending_visual_review'
            record.update(status='trained_pending_audit' if ok else 'failed',
                checkpoint=str(final) if final else None,
                recovery_reason='Final checkpoint and trainer terminal status checked after inherited lease released')
            write_json(root/'scenes'/scene/'training_result.json', record)
            recovered.append(dict(scene=scene, status=record['status']))
        state.update(status='resuming_on_gpus_2_to_7', updated=time.time())
        write_json(root/'queue_status.json', state)
        write_json(receipt, dict(pid=os.getpid(), state='resuming_queue', recovered=recovered, updated=time.time()))
    command = [manifest['python'], '-u', '-B', str(root/'code/reconstruction_queue.py'), '--root', str(root), '--name', 'queue']
    os.execv(command[0], command)


if __name__ == '__main__':
    main()
