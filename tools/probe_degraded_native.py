"""Recover a fresh capture cache bound to one explicitly chosen early checkpoint."""
import argparse
import inspect
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.degraded_render_contract import sha, canonical, require_owned_output
from tools.probe_native import hasim_modules


def assert_same_physical_captures(cache, reference):
    import numpy as np
    import torch
    new, old = cache['result'], reference['result']
    for key in ['scene', 'time_offset', 'sensor_ids']:
        if new[key] != old[key]:
            raise ValueError('Original physical registration changed: ' + key)
    np.testing.assert_allclose(new['train_from_world'], old['train_from_world'], atol=1e-6, rtol=0)
    if len(new['actors']) != len(old['actors']):
        raise ValueError('Original actor registration count changed')
    for current, original in zip(new['actors'], old['actors']):
        for key in ['actor_id', 'instance_token', 'category']:
            if current[key] != original[key]:
                raise ValueError('Original actor identity changed: ' + key)
        np.testing.assert_allclose(current['timestamps'], original['timestamps'], atol=1e-6, rtol=0)
    if [Path(p).name for p in cache['images']] != [Path(p).name for p in reference['images']]:
        raise ValueError('Prepared camera image order changed')
    for key in ['camera_to_worlds', 'fx', 'fy', 'cx', 'cy', 'height', 'width', 'times']:
        torch.testing.assert_close(getattr(cache['cameras'], key), getattr(reference['cameras'], key),
                                   atol=1e-6, rtol=0, msg='Original physical cameras changed: ' + key)
    if cache['cameras'].metadata.keys() != reference['cameras'].metadata.keys():
        raise ValueError('Camera metadata fields changed')
    for key, value in cache['cameras'].metadata.items():
        torch.testing.assert_close(value, reference['cameras'].metadata[key], atol=1e-6, rtol=0,
                                   msg='Original camera metadata changed: ' + key)
    if cache['capture_groups'] != reference['capture_groups']:
        raise ValueError('Original six-camera grouping changed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['checkpoint', 'source', 'raw', 'hasim', 'reference-captures', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--expected-step', type=int, required=True)
    args = parser.parse_args()
    if not 0 < args.expected_step < 30000:
        parser.error('Expected step must identify a genuine intermediate model, in (0, 30000)')
    args.output = require_owned_output(args.output)
    args.checkpoint = args.checkpoint.resolve()
    args.reference_captures = args.reference_captures.resolve()
    sys.path.insert(0, str(args.source.resolve()))
    import torch
    import yaml
    from native import capture_cameras
    from capture_groups import build_capture_groups
    from image_geometry import require_camera_geometry
    torch.set_num_threads(4)
    helper = hasim_modules(args.hasim)
    config_path = args.checkpoint.parent.parent / 'config.yml'
    checkpoint_sha = sha(args.checkpoint)
    config_sha = sha(config_path)
    reference_sha = sha(args.reference_captures)
    config = yaml.load(config_path.read_text(), Loader=yaml.Loader)
    if config.pipeline.model.use_camopt_in_eval:
        raise ValueError('Camera-optimized inference needs a separate exact pose adapter')
    parser_config = config.pipeline.datamanager.dataparser
    code = [Path(__file__), ROOT/'native.py', ROOT/'capture_groups.py', ROOT/'tools/degraded_render_contract.py',
            Path(helper.__file__), Path(inspect.getfile(type(parser_config))), Path(inspect.getfile(parser_config._target))]
    raw_stats = []
    for name in ['sample_data', 'sample', 'scene', 'sample_annotation', 'ego_pose', 'calibrated_sensor', 'instance']:
        path = args.raw / 'v1.0-trainval' / (name + '.json')
        raw_stats.append((str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns))
    fingerprint = canonical(dict(checkpoint_sha256=checkpoint_sha, config_sha256=config_sha,
        reference_captures_sha256=reference_sha, code={str(p): sha(p) for p in code}, raw_metadata=raw_stats))
    cache_path = args.output.with_suffix('.captures.pt')
    if cache_path.exists():
        cache = torch.load(cache_path, map_location='cpu', weights_only=False)
        if cache['fingerprint'] != fingerprint:
            raise ValueError('Existing degraded cache has another identity; use a new output path')
        if cache['result']['step'] != args.expected_step:
            raise ValueError('Cached model is not the explicitly requested step')
        print('Reusing content-bound degraded capture cache', cache_path, flush=True)
        return
    saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    if int(saved['step']) != args.expected_step:
        raise ValueError('Checkpoint payload step differs from the explicitly requested step')
    state = {key.removeprefix('_model.'): value for key, value in saved['pipeline'].items() if key.startswith('_model.')}
    if any(value.is_floating_point() and not torch.isfinite(value).all() for value in state.values()):
        raise ValueError('Non-finite checkpoint state')
    recovered = helper.recover_metadata(config, args.raw, state)
    if recovered['actor_position_max_error_m'] >= 1e-5 or recovered['actor_rotation_max_error'] >= 1e-5:
        raise ValueError('Recovered actor registration differs from official physical poses')
    ids = state['gauss_params.id'].reshape(-1)
    result = dict(degraded_cache_schema=1, checkpoint=str(args.checkpoint), checkpoint_sha256=checkpoint_sha,
        config=str(config_path), config_sha256=config_sha, step=args.expected_step,
        source_run_directory=str(args.checkpoint.parent.parent),
        source_reference_captures=str(args.reference_captures), source_reference_captures_sha256=reference_sha,
        scene=recovered['parser'].scene['name'], actor_position_max_error_m=recovered['actor_position_max_error_m'],
        actor_rotation_max_error=recovered['actor_rotation_max_error'], train_from_world=recovered['train_from_world'].tolist(),
        time_offset=recovered['time_offset'], sensor_ids=recovered['sensor_ids'], gaussians=len(ids),
        actors=[dict(actor_id=index, instance_token=actor['uuid'], category=actor['label'],
            gaussians=int((ids == index).sum()), timestamps=actor['timestamps'].tolist(),
            dimensions=actor['dims'].tolist()) for index, actor in enumerate(recovered['actors'])])
    cameras, images = capture_cameras(recovered)
    require_camera_geometry(cameras)
    nusc = recovered['parser'].nusc
    first = nusc.get('sample', recovered['parser'].scene['first_sample_token'])
    rows = [row for name, token in first['data'].items() if name.startswith('CAM_')
            for row in recovered['parser']._find_all_sample_data(token)]
    groups = {row['sample_token']: nusc.get('sample', row['sample_token'])['data'] for row in rows}
    cache = dict(fingerprint=fingerprint, result=result, cameras=cameras, images=images,
                 rows={row['token']: row for row in rows}, groups=groups)
    cache['capture_groups'], cache['capture_group_descriptions'] = build_capture_groups(cache['rows'], images, groups)
    reference = torch.load(args.reference_captures, map_location='cpu', weights_only=False)
    assert_same_physical_captures(cache, reference)
    result['source_physical_registration_verified'] = True
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix('.tmp')
    torch.save(cache, temporary)
    temporary.replace(cache_path)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'actors'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
