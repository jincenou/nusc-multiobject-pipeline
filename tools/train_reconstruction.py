"""Train a scene from its prepared identity registry in an isolated source fork."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from contextlib import contextmanager


@contextmanager
def setup_lease(path, slots):
    """Bound concurrent preparation without blocking every GPU on one scene."""
    handles = []
    selected = None
    try:
        for index in range(slots):
            slot = path if slots == 1 else path.with_name(path.name + '.' + str(index))
            slot.parent.mkdir(parents=True, exist_ok=True)
            handles.append(slot.open('a'))
        while selected is None:
            for index, handle in enumerate(handles):
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    selected = index
                    break
                except BlockingIOError:
                    pass
            if selected is None:
                time.sleep(1)
        yield selected
    finally:
        for handle in handles:
            handle.close()


def remaining_iterations(target, start):
    if start >= target:
        raise ValueError('Checkpoint already reached requested final step')
    return target - start


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',type=Path,required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--iterations',type=int,default=30001)
    p.add_argument('--load-dir',type=Path)
    p.add_argument('--setup-lock',type=Path,required=True)
    p.add_argument('--setup-slots',type=int,default=1)
    p.add_argument('--runtime-status',type=Path)
    p.add_argument('--disable-thp',action='store_true')
    p.add_argument('--audit-script',type=Path)
    p.add_argument('--hasim',type=Path)
    a=p.parse_args()
    if a.iterations<2:raise ValueError('Need at least two iterations')
    if not 1 <= a.setup_slots <= 8:raise ValueError('Invalid setup slot count')
    if a.disable_thp:
        # Process-local allocation policy; never alter shared kernel settings.
        import ctypes
        libc=ctypes.CDLL(None,use_errno=True)
        if libc.prctl(41,1,0,0,0)!=0:raise OSError(ctypes.get_errno(),'PR_SET_THP_DISABLE failed')
        os.environ['NUMPY_MADVISE_HUGEPAGE']='0'
    def status(**values):
        if a.runtime_status:
            values.update(pid=os.getpid(),updated=time.time(),target_iterations=a.iterations)
            tmp=a.runtime_status.with_suffix('.tmp')
            tmp.write_text(json.dumps(values,indent=2)+'\n');tmp.replace(a.runtime_status)
    source=a.source.resolve();sys.path.insert(0,str(source))
    import nerfstudio
    if not Path(nerfstudio.__file__).resolve().is_relative_to(source):
        raise ValueError('Training imported a shared or incompatible source tree')
    snapshot=json.loads((source/'snapshot.json').read_text())
    geometry=snapshot.get('image_geometry', {})
    if (geometry.get('mode'), geometry.get('height'), geometry.get('width')) != ('full_frame',900,1600):
        raise ValueError('This training entrypoint requires a new uncropped 900x1600 source snapshot')
    parser_path=source/'nerfstudio/data/dataparsers/nuscenes_dataparser.py'
    if hashlib.sha256(parser_path.read_bytes()).hexdigest()!=snapshot['patched_parser_sha256']:
        raise ValueError('Source snapshot changed')
    record=json.loads(a.prepared.read_text())
    from nerfstudio.configs.method_configs import method_configs
    from nerfstudio.data.dataparsers.nuscenes_dataparser import NuScenesDataParserConfig
    from nerfstudio.data.datamanagers.full_images_lidar_datamanager import FullImageLidarDatamanager
    from nerfstudio.engine.trainer import Trainer
    from nerfstudio.scripts.train import main as train
    config=copy.deepcopy(method_configs['splatad'])
    config.output_dir=a.output.resolve();config.experiment_name=record['scene'];config.timestamp='reconstruction'
    config.max_num_iterations=a.iterations;config.steps_per_save=2000
    config.steps_per_eval_batch=0;config.steps_per_eval_image=0;config.steps_per_eval_all_images=0
    config.save_only_latest_checkpoint=True;config.vis='tensorboard'
    config.logging.steps_per_log=10;config.logging.local_writer.enable=False;config.logging.profiler='none'
    config.pipeline.calc_fid_steps=()
    config.pipeline.model.dynamic_actors.optimize_trajectories=False
    config.pipeline.model.use_camopt_in_eval=False
    config.pipeline.datamanager.dataparser=NuScenesDataParserConfig(
        data=Path(record['data']),sequence=record['scene'],train_split_fraction=1.0,max_eval_frames=0,
        editable_instance_tokens=tuple(record['editable_instance_tokens']))
    config.pipeline.datamanager.cache_images_type='uint8'
    config.pipeline.datamanager.camera_res_scale_factor=1.0
    # Retain SplatAD's coarse-to-fine optimization over the complete sensor
    # frame. Evaluation/production always renders at camera resolution.
    if a.load_dir:config.load_dir=a.load_dir.resolve()
    # No evaluation is called in this reconstruction job. Share the dataset to
    # avoid parsing/cache allocation twice without altering training samples.
    def disabled_eval(self):
        self.eval_lidar_dataset=self.train_lidar_dataset
        return self.train_dataset
    FullImageLidarDatamanager.create_eval_dataset=disabled_eval
    original_setup=Trainer.setup
    def serialized_setup(self,*args,**kwargs):
        status(phase='waiting_setup')
        print('Waiting for scene setup lease',flush=True)
        with setup_lease(a.setup_lock,a.setup_slots) as slot:
            started=time.time()
            print('Scene setup lease acquired',slot,flush=True)
            status(phase='initializing',setup_slot=slot)
            original_setup(self,*args,**kwargs)
            cameras=self.pipeline.datamanager.train_dataset.cameras
            if not bool(((cameras.height==900) & (cameras.width==1600)).all()):
                raise ValueError('Training dataset contains a cropped or rescaled camera')
        # This upstream trainer treats max_num_iterations as ADDITIONAL steps
        # after resume. Keep the requested endpoint fixed instead.
        self.config.max_num_iterations=remaining_iterations(a.iterations,self._start_step)
        elapsed=time.time()-started
        status(phase='training',start_step=self._start_step,setup_seconds=elapsed)
        print('Scene setup completed',json.dumps(dict(seconds=elapsed,start_step=self._start_step)),flush=True)
    Trainer.setup=serialized_setup
    original_iteration=Trainer.train_iteration
    def checked_iteration(self,step):
        import torch
        result=original_iteration(self,step)
        loss=result[0]
        if not bool(torch.isfinite(loss).all()):
            status(phase='failed_nonfinite_loss',step=step)
            raise FloatingPointError('Non-finite training loss at step '+str(step))
        if step % 50 == 0:
            status(phase='training',step=step,loss=float(loss.detach()),loss_finite=True)
        return result
    Trainer.train_iteration=checked_iteration
    print(json.dumps(dict(scene=record['scene'],editable_instances=len(record['editable_instance_tokens']),
          source=str(source),iterations=a.iterations,pid=os.getpid(),quality_approved=False)),flush=True)
    train(config)
    if a.audit_script:
        import gc,subprocess,torch
        gc.collect();torch.cuda.empty_cache()
        status(phase='reconstruction_audit')
        run=a.output.resolve()/record['scene']/'splatad/reconstruction'
        subprocess.run([sys.executable,'-B',str(a.audit_script),'--run',str(run),
                        '--raw',record['data'],'--source',str(source),'--prepared',str(a.prepared),
                        '--hasim',str(a.hasim),'--output',str(a.prepared.parent/'quality'),
                        '--expected-step',str(a.iterations-1)],check=True)
    status(phase='training_finished_pending_visual_review')


if __name__=='__main__':main()
