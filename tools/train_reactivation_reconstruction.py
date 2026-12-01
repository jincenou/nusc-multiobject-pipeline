"""Run the existing reconstruction trainer, retaining one degradation candidate.

This entrypoint is frozen together with base_train_reconstruction.py per run.
The early checkpoint is evidence for later selection, not an approved pair model.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prepared', type=Path, required=True)
    parser.add_argument('--runtime-status', type=Path)
    args, _ = parser.parse_known_args()
    sys.path.insert(0, str(args.source.resolve()))
    from nerfstudio.engine.trainer import Trainer
    import base_train_reconstruction

    original = Trainer.save_checkpoint
    reserve = float(os.environ.get('REACTIVATION_DISK_RESERVE_GIB', '5'))
    retain_step = int(os.environ.get('REACTIVATION_RETAIN_STEP', '4000'))

    def save_checkpoint(self, step):
        folder = Path(self.checkpoint_dir)
        folder.mkdir(parents=True, exist_ok=True)
        largest = max((p.stat().st_size for p in folder.glob('step-*.ckpt')), default=0)
        # Reserve room for the next save while the previous checkpoint exists.
        required = reserve + max(2.0, largest / 2**30 * 1.25)
        while shutil.disk_usage(folder).free / 2**30 < required:
            if args.runtime_status:
                temporary = args.runtime_status.with_suffix('.tmp')
                temporary.write_text(json.dumps(dict(phase='waiting_for_disk_capacity',
                    pid=os.getpid(), step=step, updated=time.time(),
                    disk_reserve_gib=reserve, required_free_gib=required), indent=2)+'\n')
                temporary.replace(args.runtime_status)
            print(json.dumps(dict(event='waiting_for_checkpoint_capacity', step=step,
                                  required_free_gib=required)), flush=True)
            time.sleep(30)
        original(self, step)
        checkpoint = folder / ('step-%09d.ckpt' % step)
        if step == retain_step and checkpoint.is_file():
            retained = folder.parent / 'retained_degradation_candidates'
            retained.mkdir(exist_ok=True)
            destination = retained / checkpoint.name
            if destination.exists():
                if not os.path.samefile(checkpoint, destination):
                    raise ValueError('Retained checkpoint already exists with different inode')
            else:
                os.link(checkpoint, destination)
            digest = hashlib.sha256()
            with destination.open('rb') as stream:
                for block in iter(lambda: stream.read(8*1024*1024), b''):
                    digest.update(block)
            (retained/'receipt.json').write_text(json.dumps(dict(
                step=step, checkpoint=str(destination), sha256=digest.hexdigest(),
                bytes=destination.stat().st_size, created=time.time(),
                purpose='Candidate for degraded-background pairs; geometry and ownership verification still required',
                automatically_approved=False), indent=2)+'\n')
            print(json.dumps(dict(event='retained_degradation_candidate', step=step,
                                  checkpoint=str(destination))), flush=True)

    Trainer.save_checkpoint = save_checkpoint
    base_train_reconstruction.main()


if __name__ == '__main__':
    main()
