"""Recover and verify native actor identities without training/image caching."""
import argparse
import importlib
import json
from pathlib import Path
import sys
import types
import hashlib
import inspect


def hasim_modules(root):
    # Import source as its declared package without changing another project's environment.
    package = types.ModuleType('hasim')
    package.__path__ = [str(root / 'src')]
    sys.modules['hasim'] = package
    return importlib.import_module('hasim.reconstruction.splatad.export_local')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--raw', type=Path, required=True)
    p.add_argument('--hasim', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--render-human', type=Path)
    p.add_argument('--device', default='cuda:0')
    args = p.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from native import load_model, capture_cameras, remove_actors
    from capture_groups import build_capture_groups
    import torch
    import yaml
    torch.set_num_threads(4)
    helper = hasim_modules(args.hasim)
    config = yaml.load((args.run / 'config.yml').read_text(), Loader=yaml.Loader)
    ckpt = max((args.run / 'nerfstudio_models').glob('step-*.ckpt'))
    print('Loading', ckpt, flush=True)
    saved = torch.load(ckpt, map_location='cpu', weights_only=False)
    state = {k.removeprefix('_model.'): v for k, v in saved['pipeline'].items() if k.startswith('_model.')}
    cache_path = args.output.with_suffix('.captures.pt')
    sources = [ckpt, args.run / 'config.yml', Path(__file__), Path(__file__).resolve().parents[1] / 'native.py', Path(__file__).resolve().parents[1] / 'capture_groups.py', Path(helper.__file__)]
    # Cropped and full-frame parsers must never share a camera metadata cache.
    parser_config = config.pipeline.datamanager.dataparser
    sources.extend([Path(inspect.getfile(type(parser_config))), Path(inspect.getfile(parser_config._target))])
    source_key = [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sources]
    for name in ['sample_data', 'sample', 'scene', 'sample_annotation', 'ego_pose', 'calibrated_sensor', 'instance']:
        p = args.raw / 'v1.0-trainval' / (name + '.json')
        source_key.append((str(p), p.stat().st_size, p.stat().st_mtime_ns))
    fingerprint = hashlib.sha256(json.dumps(source_key).encode()).hexdigest()
    cache = torch.load(cache_path, map_location='cpu', weights_only=False) if cache_path.exists() else None
    if cache is not None and cache['fingerprint'] == fingerprint:
        print('Reusing verified capture metadata cache', flush=True)
        result = cache['result']
    else:
        print('Recovering actor identities against checkpoint', flush=True)
        meta = helper.recover_metadata(config, args.raw, state)
        ids = state['gauss_params.id'].reshape(-1)
        result = dict(checkpoint=str(ckpt), step=int(saved['step']), scene=meta['parser'].scene['name'],
                  actor_position_max_error_m=meta['actor_position_max_error_m'],
                  actor_rotation_max_error=meta['actor_rotation_max_error'],
                  train_from_world=meta['train_from_world'].tolist(), time_offset=meta['time_offset'],
                  sensor_ids=meta['sensor_ids'], gaussians=len(ids),
                  actors=[dict(actor_id=i, instance_token=a['uuid'], category=a['label'],
                               gaussians=int((ids == i).sum()), timestamps=a['timestamps'].tolist())
                          for i, a in enumerate(meta['actors'])])
        cameras, images = capture_cameras(meta)
        nusc = meta['parser'].nusc
        first = nusc.get('sample', nusc.scene[nusc.getind('scene', meta['parser'].scene['token'])]['first_sample_token'])
        rows = [row for name, token in first['data'].items() if name.startswith('CAM_')
                for row in meta['parser']._find_all_sample_data(token)]
        groups = {row['sample_token']: nusc.get('sample', row['sample_token'])['data'] for row in rows}
        cache = dict(fingerprint=fingerprint, result=result, cameras=cameras, images=images,
                     rows={r['token']:r for r in rows}, groups=groups)
        cache['capture_groups'],cache['capture_group_descriptions']=build_capture_groups(cache['rows'],images,groups)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = cache_path.with_suffix('.tmp')
        torch.save(cache, temporary)
        temporary.replace(cache_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'actors'}, indent=2), flush=True)
    if args.render_human:
        import numpy as np
        from PIL import Image
        selection = json.loads((args.render_human / 'manifest.json').read_text())['provenance']['selection']
        actor = next(a for a in result['actors'] if a['instance_token'] == selection['instance_token'])
        frame = selection['keyframes'][len(selection['keyframes']) // 2]
        sd = cache['rows'][frame['sample_data_token']]
        group = cache['groups'][sd['sample_token']]
        cameras, images = cache['cameras'], cache['images']
        by_name = {str(path.relative_to(args.raw)):i for i,path in enumerate(images)}
        print('Loading GPU model', flush=True)
        model = load_model(state, config.pipeline.model, result['step'], args.device)
        output = args.output.parent / (args.output.stem + '_renders')
        output.mkdir(exist_ok=True)
        render_audit = []
        for name in ['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT','CAM_BACK_LEFT','CAM_BACK','CAM_BACK_RIGHT']:
            row = cache['rows'][group[name]]
            index = by_name[row['filename']]
            camera = cameras[index:index+1].to(args.device)
            print('Rendering', name, row['timestamp'], flush=True)
            with torch.no_grad():
                target = model.get_camera_outputs(camera)['rgb'].cpu().numpy()
                with remove_actors(model, [actor['actor_id']]) as removal:
                    removed = model.get_camera_outputs(camera)['rgb'].cpu().numpy()
                restored = model.get_camera_outputs(camera)['rgb'].cpu().numpy()
            error = float(np.max(np.abs(target-restored)))
            if error != 0:
                raise ValueError(f'Original scene restoration changed target: {error}')
            for suffix, image in [('target',target),('removed',removed)]:
                Image.fromarray(np.uint8(np.clip(image * 255 + .5,0,255))).save(output / f'{name}_{suffix}.png')
            h,w = target.shape[:2]
            Image.open(args.raw / row['filename']).convert('RGB').crop((0,0,w,h)).save(output / f'{name}_gt.png')
            render_audit.append(dict(camera=name, sample_data_token=row['token'], timestamp_us=row['timestamp'],
                width=w,height=h, source=str(args.raw / row['filename']), crop_xyxy=[0,0,w,h],
                K=camera.get_intrinsics_matrices().cpu().tolist(), model_camera_to_world=camera.camera_to_worlds.cpu().tolist(),
                model_time=camera.times.cpu().tolist(), metadata={k:v.cpu().tolist() for k,v in camera.metadata.items()},
                restoration_max_error=error, removed_gaussians=removal['removed'],
                changed_pixels=int(np.any(np.abs(target-removed)>1/255,axis=2).sum())))
        (output / 'audit.json').write_text(json.dumps(dict(asset=str(args.render_human), actor=actor,
            checkpoint=str(ckpt), views=render_audit,
            status='native_target_and_ownership_removal_probe_not_pair_dataset'), indent=2)+'\n')
        print('Probe renders saved', output, flush=True)


if __name__ == '__main__':
    main()
