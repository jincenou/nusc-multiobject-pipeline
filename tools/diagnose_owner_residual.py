"""Reproduce one rejected exposure and inspect ownership ablations.

Static box cuts are counterfactual diagnostics only. They can destroy valid
background and must never be used as accepted training inputs without review.
No checkpoint, asset, production manifest or existing output is modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['audit', 'captures', 'source', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--camera', required=True)
    parser.add_argument('--rank-other-actors', action='store_true',
                        help='Rank occlusion-weighted actor alpha in the asset silhouette and render top-three ablations')
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError('Use a new output directory')
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(args.source.resolve()))
    import numpy as np
    from PIL import Image
    import torch
    import yaml
    from gsplat.cuda._wrapper import rasterize_to_pixels
    from native import load_model

    torch.set_num_threads(4)
    audit = json.loads(args.audit.read_text())
    if len(audit['instance_tokens']) != 1:
        raise ValueError('This diagnostic requires a single selected instance')
    view = next(v for v in audit['views'] if v['camera'] == args.camera)
    cache = torch.load(args.captures, map_location='cpu', weights_only=False)
    meta = cache['result']; checkpoint = Path(meta['checkpoint'])
    config_path = checkpoint.parent.parent / 'config.yml'
    identity = dict(checkpoint_sha256=digest(checkpoint), captures_sha256=digest(args.captures),
                    config_sha256=digest(config_path))
    if any(audit['recipe']['scene_identity'][k] != v for k, v in identity.items()):
        raise ValueError('Checkpoint or capture evidence changed')
    for entry in view['files'].values():
        if digest(args.audit.parent / entry['path']) != entry['sha256']:
            raise ValueError('Original image evidence changed')
    physical = cache['rows'][view['sample_data_token']]
    if physical['timestamp'] != view['timestamp_us'] or physical['channel'] != view['camera']:
        raise ValueError('Wrong physical exposure')
    indices = [i for i, p in enumerate(cache['images']) if str(p).endswith(physical['filename'])]
    if len(indices) != 1:
        raise ValueError('Ambiguous camera')
    camera = cache['cameras'][indices[0]:indices[0]+1].to('cuda:0')
    token = audit['instance_tokens'][0]
    actor = next(a for a in meta['actors'] if a['instance_token'] == token)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    state = {k.removeprefix('_model.'): v for k, v in saved['pipeline'].items() if k.startswith('_model.')}
    config = yaml.load(config_path.read_text(), Loader=yaml.Loader)
    model = load_model(state, config.pipeline.model, saved['step'], 'cuda:0')
    del saved, state
    original = model.gauss_params
    ids = original['id'].reshape(-1)
    owned = ids == actor['actor_id']
    static = ids >= model.dynamic_actors.n_actors
    args.output.mkdir(parents=True)
    report = dict(scene=meta['scene'], instance_token=token, camera=args.camera,
                  timestamp_us=view['timestamp_us'], audit=str(args.audit.resolve()),
                  audit_sha256=digest(args.audit), identity=identity,
                  source=str(args.source.resolve()), tool_sha256=digest(__file__),
                  status='diagnostic_only_no_repair_approved', variants={})

    def rgb8(value):
        return np.uint8(np.clip(value.detach().cpu().numpy() * 255 + .5, 0, 255))

    def save(name, value):
        path = args.output / (name + '.png')
        Image.fromarray(rgb8(value)).save(path)
        return dict(path=path.name, sha256=digest(path))

    def compare_original(value, role):
        with Image.open(args.audit.parent / view['files'][role]['path']) as im:
            old = np.asarray(im.convert('RGB')).astype(np.int16)
        error = int(np.abs(rgb8(value).astype(np.int16) - old).max())
        if error > 1:
            raise ValueError(f'{role} reproduction differs by {error}/255')
        return error

    with torch.inference_mode():
        target = model.get_camera_outputs(camera)['rgb']
        report['target_reproduction_max_uint8_error'] = compare_original(target, 'target')
        report['target'] = save('target', target)
        poses, _, pose_ids = model.dynamic_actors.get_boxes2world(camera.times, flatten=True)
        pose = poses[pose_ids == actor['actor_id']][0]
        local = (original['means'] - pose[:3, 3]) @ pose[:3, :3]
        size = model.dynamic_actors.actor_sizes[actor['actor_id']]
        inside = (local.abs() <= size / 2).all(-1)
        variants = dict(owned=owned, owned_plus_static_box=owned | (static & inside),
                        owned_plus_static_above_10cm=owned | (static & inside & (local[:, 2] > -size[2]/2 + .1)))
        report['owned_gaussians'] = int(owned.sum())
        report['static_centers_inside_actor_box'] = int((static & inside).sum())
        # Additional variants are discovered from the reproduced owned-only
        # removal, then rendered with the original full parameter tensors.
        pending = list(variants.items())
        for name, remove in pending:
            try:
                model.gauss_params = torch.nn.ParameterDict({k: torch.nn.Parameter(v[~remove], requires_grad=False)
                                                            for k, v in original.items()})
                rendered = model.get_camera_outputs(camera)['rgb']
                row = dict(removed_gaussians=int(remove.sum()), image=save(name, rendered))
                if name == 'owned':
                    row['reproduction_max_uint8_error'] = compare_original(rendered, 'removed')
                    info = model.info
                    remaining_ids = model.gauss_params['id'].reshape(-1)
                    for label, selection in [('static', remaining_ids >= model.dynamic_actors.n_actors),
                                             ('other_actors', remaining_ids < model.dynamic_actors.n_actors)]:
                        pixels, _, _ = rasterize_to_pixels(info['means2d'], info['conics'], selection.float()[None, :, None],
                            info['opacities'], info['pix_vels'], info['width'], info['height'], info['tile_size'],
                            info['isect_offsets'], info['flatten_ids'], packed=False)
                        row[label + '_alpha'] = save('remaining_' + label + '_alpha', pixels[0, ..., 0])
                    if args.rank_other_actors:
                        with Image.open(args.audit.parent / view['files']['alpha']['path']) as im:
                            roi = torch.from_numpy(np.array(im.convert('L')) > 12).to(ids.device)
                        if roi.shape != (info['height'], info['width']) or not roi.any():
                            raise ValueError('Asset silhouette is empty or has a different raster size')
                        ranking = []
                        for candidate in meta['actors']:
                            candidate_id = candidate['actor_id']
                            selection = remaining_ids == candidate_id
                            if candidate_id == actor['actor_id'] or not selection.any():
                                continue
                            pixels, _, _ = rasterize_to_pixels(info['means2d'], info['conics'], selection.float()[None, :, None],
                                info['opacities'], info['pix_vels'], info['width'], info['height'], info['tile_size'],
                                info['isect_offsets'], info['flatten_ids'], packed=False)
                            alpha = pixels[0, ..., 0]
                            ranking.append(dict(actor_id=candidate_id, instance_token=candidate['instance_token'],
                                alpha_mass_in_asset_silhouette=float(alpha[roi].sum()),
                                mean_alpha_in_asset_silhouette=float(alpha[roi].mean()),
                                silhouette_pixels_over_005=int((alpha[roi] > .05).sum())))
                        ranking.sort(key=lambda r: r['alpha_mass_in_asset_silhouette'], reverse=True)
                        report['other_actor_ranking'] = ranking
                        report['ranking_roi'] = dict(source='original inserted asset alpha > 12/255',
                                                    pixels=int(roi.sum()), semantic_ownership_proven=False)
                        combined = owned | (static & inside)
                        for candidate in [r for r in ranking[:3] if r['alpha_mass_in_asset_silhouette'] > .01]:
                            candidate_id = candidate['actor_id']
                            combined = combined | (ids == candidate_id)
                            pending.append((f'owned_plus_actor_{candidate_id}', owned | (ids == candidate_id)))
                        pending.append(('owned_static_box_and_top_actors', combined))
                report['variants'][name] = row
            finally:
                model.gauss_params = original
        restored = model.get_camera_outputs(camera)['rgb']
        report['restoration_max_error'] = float((target - restored).abs().max())
        if report['restoration_max_error'] != 0:
            raise ValueError('Scene was not restored exactly')
    report['limitations'] = ['Box cuts do not establish semantic ownership or a valid hidden background.',
                            'Alpha ownership includes legitimate background; inspect RGB ablations to diagnose remnants.',
                            'Other-actor ablations remove whole actors, including legitimate neighboring objects; they are not a repair.',
                            'Single exposure only; no general claim about all frames or retraining success.']
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
