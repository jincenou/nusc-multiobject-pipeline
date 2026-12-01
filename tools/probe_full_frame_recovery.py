"""Bounded inference comparison of a trusted legacy checkpoint at full height.

No training, asset insertion, weight modification, image padding or resizing.
Measurements diagnose unseen border quality; they are not dataset admission.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time


def load_inference_config(path):
    import yaml
    class InferenceLoader(yaml.Loader):
        pass
    # Some trusted local runs saved a script-local training monitor. It is
    # irrelevant to inference; explicitly discard this one trainer factory.
    InferenceLoader.add_constructor('tag:yaml.org,2002:python/name:__main__.MonitoredTrainer',
                                   lambda loader, node: None)
    return yaml.load(Path(path).read_text(), Loader=InferenceLoader)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--hasim', type=Path, required=True)
    p.add_argument('--inventory', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--adapter-path', type=Path)
    p.add_argument('--cuda-extension', type=Path,
                   help='Reuse the native extension just built by the first probe, avoiding concurrent JIT builds')
    a = p.parse_args()
    sys.path.insert(0, str(a.source.resolve()))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if a.adapter_path:
        sys.path.insert(0, str(a.adapter_path.resolve()))
    import numpy as np
    import torch
    extension_sha256 = None
    if a.cuda_extension:
        import gsplat
        spec = importlib.util.spec_from_file_location('gsplat_cuda', a.cuda_extension)
        extension = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(extension)
        gsplat.csrc = extension
        extension_sha256 = hashlib.sha256(a.cuda_extension.read_bytes()).hexdigest()
    from PIL import Image
    from image_geometry import require_camera_geometry, require_image_geometry, full_frame_gt
    from native import load_model, capture_cameras
    from probe_native import hasim_modules
    torch.set_num_threads(4)
    started = time.time()
    a.output.mkdir(parents=True, exist_ok=True)
    config_path = a.checkpoint.parent.parent/'config.yml'
    config = load_inference_config(config_path)
    scene = config.pipeline.datamanager.dataparser.sequence
    print('Loading checkpoint', scene, flush=True)
    saved = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    state = {k.removeprefix('_model.'): v for k, v in saved['pipeline'].items() if k.startswith('_model.')}
    step = int(saved['step'])
    del saved
    helper = hasim_modules(a.hasim)
    raw = Path(config.pipeline.datamanager.dataparser.data)
    print('Recovering original capture frame and actors', raw, flush=True)
    meta = helper.recover_metadata(config, raw, state)
    cameras, images = capture_cameras(meta)
    require_camera_geometry(cameras)
    # This is the *legacy* size, used only for the comparison render.
    old_height = 754 if scene == 'scene-0164' else 820
    wanted = [x for x in json.loads(a.inventory.read_text())['assets']
              if x['scene'] == scene and x['planning_eligible']]
    actors = {x['uuid']: i for i, x in enumerate(meta['actors'])}
    ids = state['gauss_params.id'].reshape(-1)
    ownership = [dict(asset_id=x['asset_id'], kind=x['kind'], instance_token=x['instance_token'],
                      actor_id=actors.get(x['instance_token']),
                      gaussians=int((ids == actors[x['instance_token']]).sum())
                      if x['instance_token'] in actors else 0) for x in wanted]
    print('Loading CUDA model', flush=True)
    model = load_model(state, config.pipeline.model, step, 'cuda:0')
    del state
    selected = []
    for name in ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']:
        indices = [i for i, path in enumerate(images) if path.parent.name == name]
        if not indices:
            raise ValueError('Missing camera '+name)
        for fraction in ([.25, .5, .75] if name == 'CAM_BACK' else [.5]):
            selected.append((name, fraction, indices[min(len(indices)-1, int(len(indices)*fraction))]))
    measurements = []
    def errors(pred, gt):
        mse = float(np.mean((pred-gt)**2))
        return dict(mae=float(np.mean(np.abs(pred-gt))), psnr_db=float(-10*np.log10(max(mse, 1e-12))))
    def save(array, path):
        Image.fromarray(np.uint8(np.clip(array*255+.5, 0, 255))).save(path)
    for name, fraction, index in selected:
        print('Rendering', name, fraction, flush=True)
        camera = cameras[index:index+1].to('cuda:0')
        prefix = f'{name}_{int(fraction*100):02d}'
        with Image.open(images[index]) as original:
            original = full_frame_gt(original)
            gt = np.asarray(original, dtype=np.float32)/255
            original.save(a.output/(prefix+'_gt.png'))
        with torch.inference_mode():
            full = model.get_camera_outputs(copy.deepcopy(camera))['rgb'].cpu().numpy()
            require_image_geometry({'target': full, 'gt': gt})
            save(full, a.output/(prefix+'_full.png'))
            row = dict(camera=name, fraction=fraction, source=str(images[index]),
                       height=900, width=1600, full_frame=errors(full, gt))
            if name == 'CAM_BACK':
                cropped_camera = copy.deepcopy(camera)
                cropped_camera.height.fill_(old_height)
                cropped = model.get_camera_outputs(cropped_camera)['rgb'].cpu().numpy()
                assert cropped.shape == (old_height, 1600, 3)
                save(cropped, a.output/(prefix+'_legacy.png'))
                # CNN padding can change the seam: exclude the final 20 old rows.
                row.update(legacy_height=old_height,
                           top_overlap=errors(full[:old_height-20], gt[:old_height-20]),
                           restored_border=errors(full[old_height:], gt[old_height:]),
                           legacy_overlap=errors(cropped[:-20], gt[:old_height-20]),
                           overlap_render_max_abs=float(np.max(np.abs(full[:old_height-20]-cropped[:-20]))),
                           overlap_render_mean_abs=float(np.mean(np.abs(full[:old_height-20]-cropped[:-20]))))
            measurements.append(row)
    report = dict(scene=scene, status='inference_completed_not_quality_approved',
                  checkpoint=str(a.checkpoint.resolve()), step=step, source=str(a.source.resolve()),
                  raw=str(raw), views=measurements, ownership=ownership,
                  actor_position_max_error_m=meta['actor_position_max_error_m'],
                  actor_rotation_max_error=meta['actor_rotation_max_error'],
                  elapsed_seconds=time.time()-started, training_started=False,
                  native_cuda_extension_sha256=extension_sha256,
                  limitation='Sparse temporal probes; unseen border includes ego vehicle. Full-size output does not establish reconstruction quality.')
    (a.output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print('Completed', scene, report['elapsed_seconds'], flush=True)


if __name__ == '__main__':
    main()
