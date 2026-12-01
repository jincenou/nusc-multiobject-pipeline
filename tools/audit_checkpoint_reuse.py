"""Recover exact existing-checkpoint actor ownership on CPU, without rendering.

Use a current CPU PyTorch to mmap-extract only metadata tensors first; the
original SplatAD environment then validates their identities and camera frame.
"""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def extract(checkpoint, output):
    import torch
    torch.set_num_threads(1)
    before=checkpoint.stat()
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
    state={k.removeprefix('_model.'):v.detach().clone() for k,v in saved['pipeline'].items()
           if k=='_model.gauss_params.id' or k.startswith('_model.dynamic_actors.')}
    if 'gauss_params.id' not in state or 'dynamic_actors.actor_sizes' not in state:
        raise ValueError('Required ownership state missing')
    value=dict(step=int(saved['step']),state=state,checkpoint=str(checkpoint.resolve()),
               checkpoint_bytes=before.st_size,checkpoint_mtime_ns=before.st_mtime_ns,
               note='Metadata tensors only; never use this file for inference or training.')
    after=checkpoint.stat()
    if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
        raise ValueError('Checkpoint changed during metadata extraction')
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.tmp');torch.save(value,temporary);temporary.replace(output)
    print(json.dumps(dict(checkpoint=str(checkpoint),extracted_bytes=output.stat().st_size)),flush=True)


def audit(a):
    sys.path.insert(0,str(a.source.resolve()))
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    if a.adapters:sys.path.insert(0,str(a.adapters.resolve()))
    import torch
    from probe_native import hasim_modules
    from probe_full_frame_recovery import load_inference_config
    from native import capture_cameras
    from image_geometry import require_camera_geometry
    torch.set_num_threads(2)
    started=time.time();value=torch.load(a.metadata,map_location='cpu',weights_only=False)
    checkpoint=Path(value['checkpoint']);stat=checkpoint.stat()
    if (stat.st_size,stat.st_mtime_ns)!=(value['checkpoint_bytes'],value['checkpoint_mtime_ns']):
        raise ValueError('Checkpoint changed after extraction')
    config_path=checkpoint.parent.parent/'config.yml';config=load_inference_config(config_path)
    scene=config.pipeline.datamanager.dataparser.sequence
    result=dict(scene=scene,checkpoint=str(checkpoint),step=value['step'],
                checkpoint_bytes=stat.st_size,checkpoint_mtime_ns=stat.st_mtime_ns,
                config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                full_frame_quality_approved=False,metadata_recovery_passed=False)
    try:
        raw=Path(config.pipeline.datamanager.dataparser.data)
        meta=hasim_modules(a.hasim).recover_metadata(config,raw,value['state'])
        cameras,images=capture_cameras(meta);require_camera_geometry(cameras)
        registry={x['uuid']:i for i,x in enumerate(meta['actors'])}
        ids=value['state']['gauss_params.id'].reshape(-1)
        actor_ids,counts=torch.unique(ids,return_counts=True)
        counts={int(i):int(c) for i,c in zip(actor_ids,counts)}
        assets=[x for x in json.loads(a.inventory.read_text())['assets'] if x['scene']==scene and x['planning_eligible']]
        coverage=[dict(asset_id=x['asset_id'],kind=x['kind'],instance_token=x['instance_token'],
                       actor_id=registry.get(x['instance_token']),
                       gaussians=counts.get(registry.get(x['instance_token']),0)) for x in assets]
        result.update(metadata_recovery_passed=True,raw=str(raw),actor_count=len(registry),
                      actor_position_max_error_m=meta['actor_position_max_error_m'],
                      actor_rotation_max_error=meta['actor_rotation_max_error'],
                      gaussian_count=len(ids),asset_coverage=coverage,
                      assets_with_owned_gaussians=sum(x['gaussians']>0 for x in coverage),
                      assets_without_owned_gaussians=sum(x['gaussians']==0 for x in coverage),
                      full_frame_cameras=len(images),
                      source_images_present=sum(p.is_file() for p in images),
                      camera_times_range=[float(cameras.times.min()),float(cameras.times.max())],
                      source_parser=type(meta['parser']).__module__+'.'+type(meta['parser']).__name__,
                      native_actor_registry=[dict(actor_id=i,instance_token=t,gaussians=counts.get(i,0)) for t,i in registry.items()],
                      current_camera_adapter_supported=not config.pipeline.model.use_camopt_in_eval)
        source_files=[Path(__file__),Path(inspect.getfile(type(meta['parser']))),
                      Path(inspect.getfile(hasim_modules(a.hasim).recover_metadata)),
                      Path(inspect.getfile(capture_cameras)),Path(inspect.getfile(require_camera_geometry))]
        result['implementation_sha256']={str(p.resolve()):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
        result['all_source_images_present']=result['source_images_present']==len(images)
    except Exception as error:
        result.update(error=type(error).__name__+': '+str(error))
    result['elapsed_seconds']=time.time()-started
    write(a.output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['asset_coverage','native_actor_registry']}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['extract','audit'])
    p.add_argument('--checkpoint',type=Path);p.add_argument('--metadata',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--source',type=Path)
    p.add_argument('--hasim',type=Path);p.add_argument('--adapters',type=Path);p.add_argument('--inventory',type=Path)
    a=p.parse_args()
    if a.action=='extract':extract(a.checkpoint,a.output)
    else:audit(a)
