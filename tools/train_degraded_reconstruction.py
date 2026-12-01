"""Train real intermediate SplatAD states from each frozen source configuration.

The source config supplies the prepared data, actor registry and all schedules.
Only the output/run bookkeeping, final execution step and save policy change.
Render checkpoints contain the entire pipeline and the real step, without
optimizer state; this saves disk space and intentionally does not support resume.
"""
import argparse
import copy
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def tensor_bytes(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(tensor_bytes(v) for v in value)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-config', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--retain-steps', type=int, nargs='+', default=[15000])
    parser.add_argument('--checkpoint-content', choices=['render', 'full'], default='render')
    parser.add_argument('--setup-lock', type=Path, required=True)
    parser.add_argument('--setup-slots', type=int, default=1)
    parser.add_argument('--minimum-free-gib', type=float, default=5.0)
    parser.add_argument('--runtime-status', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    steps = sorted(set(args.retain_steps))
    if not steps or steps[0] < 1 or steps[-1] >= 30000:
        raise ValueError('Retained steps must be actual intermediate steps in [1, 29999]')
    if not 1 <= args.setup_slots <= 8:
        raise ValueError('setup-slots must be in [1, 8]')
    if args.minimum_free_gib < 5:
        raise ValueError('At least 5 GiB free space must be retained')
    source = args.source.resolve()
    source_config = args.source_config.resolve()
    output_root = args.output_root.resolve()
    project = Path(__file__).resolve().parents[1]
    work = project / 'experiments/degraded_splatad_20261201'
    if not output_root.is_relative_to(work.resolve()):
        raise ValueError('Training output must be inside this independent degraded task directory')
    sys.path.insert(0, str(source))
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/degraded_splatad_matplotlib')
    os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(41, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'PR_SET_THP_DISABLE failed')
    import torch
    import yaml
    import nerfstudio
    if not Path(nerfstudio.__file__).resolve().is_relative_to(source):
        raise ValueError('Imported an incompatible nerfstudio source tree')
    snapshot = json.loads((source / 'snapshot.json').read_text())
    geometry = snapshot.get('image_geometry', {})
    if (geometry.get('mode'), geometry.get('height'), geometry.get('width')) != ('full_frame', 900, 1600):
        raise ValueError('Expected the original full-frame source snapshot')
    parser_path = source / 'nerfstudio/data/dataparsers/nuscenes_dataparser.py'
    if sha256(parser_path) != snapshot['patched_parser_sha256']:
        raise ValueError('Source parser differs from frozen source snapshot')
    config = yaml.load(source_config.read_text(), Loader=yaml.Loader)
    source_schedule = yaml.dump({'optimizers': config.optimizers, 'model': config.pipeline.model})
    dp = config.pipeline.datamanager.dataparser
    if config.experiment_name != dp.sequence:
        raise ValueError('Source scene and parser scene differ')
    if not Path(dp.data).exists():
        raise FileNotFoundError(dp.data)
    if config.pipeline.datamanager.camera_res_scale_factor != 1.0:
        raise ValueError('Source config is not full resolution')
    if config.pipeline.model.dynamic_actors.optimize_trajectories or config.pipeline.model.use_camopt_in_eval:
        raise ValueError('Source geometry is not compatible with the replay contract')
    if any(getattr(config, key, None) is not None for key in ['load_dir', 'load_checkpoint', 'load_config', 'load_step']):
        raise ValueError('Source config contains resume instructions; explicit independent training required')
    run = output_root / config.experiment_name / config.method_name / 'reconstruction'
    config.output_dir = output_root
    config.timestamp = 'reconstruction'
    config.max_num_iterations = steps[-1] + 1
    config.steps_per_save = 1
    config.save_only_latest_checkpoint = False
    config.steps_per_eval_batch = config.steps_per_eval_image = config.steps_per_eval_all_images = 0
    config.vis = 'tensorboard'
    config.logging.local_writer.enable = False
    config.logging.profiler = 'none'
    config.pipeline.calc_fid_steps = ()
    if yaml.dump({'optimizers': config.optimizers, 'model': config.pipeline.model}) != source_schedule:
        raise AssertionError('Training schedules or model settings changed')
    provenance = dict(schema_version=1, scene=config.experiment_name,
        source_config=str(source_config), source_config_sha256=sha256(source_config),
        source=str(source), source_snapshot_sha256=sha256(source / 'snapshot.json'),
        source_parser_sha256=sha256(parser_path), training_script_sha256=sha256(__file__),
        prepared_data=str(Path(dp.data).resolve()), editable_instance_tokens=list(dp.editable_instance_tokens),
        source_max_num_iterations=int(yaml.load(source_config.read_text(), Loader=yaml.Loader).max_num_iterations),
        schedule_sha256=hashlib.sha256(source_schedule.encode()).hexdigest(),
        retain_steps=steps, final_execution_step=steps[-1], checkpoint_content=args.checkpoint_content,
        resumable=args.checkpoint_content == 'full', initialized_from_checkpoint=False,
        training_initialization='fresh source-config initialization; original seed and schedules',
        run_directory=str(run), planned_at=time.time())
    if args.dry_run:
        print(json.dumps(provenance, indent=2), flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; no training output was created')
    output_root.mkdir(parents=True, exist_ok=True)
    lock = (output_root / (config.experiment_name + '.training.lock')).open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if run.exists():
        raise FileExistsError('Refusing to overwrite existing training run: ' + str(run))
    run.mkdir(parents=True)
    atomic_json(run / 'training_provenance.json', provenance)
    status_path = args.runtime_status or run / 'runtime_status.json'
    def status(**values):
        atomic_json(status_path, dict(pid=os.getpid(), scene=config.experiment_name,
            updated=time.time(), target_step=steps[-1], **values))
    spec = importlib.util.spec_from_file_location('degraded_original_training',
        project / 'experiments/full_frame_20261124/code/train_reconstruction.py')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    from nerfstudio.data.datamanagers.full_images_lidar_datamanager import FullImageLidarDatamanager
    from nerfstudio.engine.trainer import Trainer
    from nerfstudio.scripts.train import main as train
    def disabled_eval(self):
        self.eval_lidar_dataset = self.train_lidar_dataset
        return self.train_dataset
    FullImageLidarDatamanager.create_eval_dataset = disabled_eval
    original_setup = Trainer.setup
    def guarded_setup(self, *a, **kw):
        status(phase='waiting_setup')
        with helper.setup_lease(args.setup_lock, args.setup_slots) as slot:
            started = time.time()
            status(phase='initializing', setup_slot=slot)
            original_setup(self, *a, **kw)
            cameras = self.pipeline.datamanager.train_dataset.cameras
            if not bool(((cameras.height == 900) & (cameras.width == 1600)).all()):
                raise ValueError('Training cameras are not 1600 x 900')
        if self._start_step != 0:
            raise ValueError('Independent intermediate training must start at step 0')
        status(phase='training', step=0, setup_seconds=time.time()-started)
    Trainer.setup = guarded_setup
    original_iteration = Trainer.train_iteration
    def checked_iteration(self, step):
        result = original_iteration(self, step)
        if not bool(torch.isfinite(result[0]).all()):
            raise FloatingPointError('Nonfinite training loss at step ' + str(step))
        if step % 50 == 0:
            free = shutil.disk_usage(run).free
            if free < args.minimum_free_gib * 1024**3:
                raise OSError('Disk free space fell below reserved minimum')
            status(phase='training', step=step, loss=float(result[0].detach()), free_bytes=free)
        return result
    Trainer.train_iteration = checked_iteration
    written = set()
    def selected_save(self, step):
        if step not in steps or step in written:
            return
        pipeline = self.pipeline.module if hasattr(self.pipeline, 'module') else self.pipeline
        saved = {'step': int(step), 'pipeline': pipeline.state_dict(),
                 'degraded_training_provenance': provenance}
        if args.checkpoint_content == 'full':
            saved.update(optimizers={k:v.state_dict() for k,v in self.optimizers.optimizers.items()},
                schedulers={k:v.state_dict() for k,v in self.optimizers.schedulers.items()},
                scalers=self.grad_scaler.state_dict())
        required = tensor_bytes(saved) * 1.05 + args.minimum_free_gib * 1024**3
        if shutil.disk_usage(run).free < required:
            raise OSError('Insufficient space for checkpoint plus reserved free space')
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        path = self.checkpoint_dir / f'step-{step:09d}.ckpt'
        if path.exists():
            raise FileExistsError(path)
        temporary = path.with_suffix('.ckpt.tmp')
        torch.save(saved, temporary)
        temporary.replace(path)
        checkpoint_record = dict(checkpoint=str(path), actual_step=int(step),
            sha256=sha256(path), bytes=path.stat().st_size, config_sha256=sha256(run/'config.yml'),
            checkpoint_content=args.checkpoint_content, resumable=args.checkpoint_content=='full',
            source_config_sha256=provenance['source_config_sha256'], saved_at=time.time())
        atomic_json(path.with_suffix('.json'), checkpoint_record)
        written.add(step)
        status(phase='checkpoint_saved', step=step, checkpoint=checkpoint_record)
        print(json.dumps(checkpoint_record), flush=True)
    Trainer.save_checkpoint = selected_save
    try:
        train(config)
        if written != set(steps):
            raise RuntimeError('Missing selected checkpoints: ' + str(set(steps)-written))
        status(phase='training_finished_pending_render_validation', saved_steps=sorted(written))
    except BaseException as exc:
        status(phase='failed', error_type=type(exc).__name__, error=str(exc), saved_steps=sorted(written))
        raise


if __name__ == '__main__':
    main()
