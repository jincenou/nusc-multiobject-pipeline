"""Version 9: preserve frozen membership; legacy visibility retries stay local.

Manifest bundles contain members with existing hash-bound plan and motion paths.
All external Gaussians are projected together, then depth-sorted with the native
scene. This deliberately does not composite independent single-object RGB edits.
"""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from object_subsets import capture_signature
from temporal_subsets import plan_temporal_subsets, temporal_variant_id
from delta_subsets import select_subsets
from tools.batch_worker import lock, write_json
from tools.render_memory_capacity import frozen_memory_thresholds,wait_for_memory
from image_geometry import POLICY, full_frame_gt, require_camera_geometry, require_image_geometry


def capture_subsets(bundle, planned):
    # Temporal rows in one segment share their initial list. Visibility retries
    # must be local to this capture, never carried into a later physical time.
    return list(select_subsets(bundle, planned))


def visibility_resolution(spec,signal):
    """A frozen complete combination cannot become a smaller training group."""
    frozen=(spec.get('temporal_contract',{}).get('temporal_contract_version')==2
            or spec.get('independent_capture_contracts') is True)
    if frozen and signal['disposition']!='keep':
        return dict(signal,original_visibility_disposition=signal['disposition'],
            disposition='hold_complete_capture',requires_rerender=False,
            automatic_subset_retry=False,frozen_membership_preserved=True,
            hold_reason='At least one frozen member lacks the required rendered signal; preserve this capture without retry')
    return signal


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def verified(directory, recipe):
    try:
        report = json.loads((directory/'audit.json').read_text())
        signature = capture_signature(dict(rows=report['views']))
        return (report['recipe'] == recipe and json.loads(json.dumps(signature)) == recipe['exposures']
                and all(v['restoration_max_error'] == 0 and
                        sorted(v['instance_tokens']) == sorted(recipe['members']) and
                        {'input','target','gt','removed','alpha','native_actor_alpha'} <= set(v['files']) and
                        all(sha(directory/f['path']) == f['sha256'] for f in v['files'].values())
                        for v in report['views']))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def load_bundle(bundle, cache, actors):
    members = {}
    signature = None
    for source in bundle['members']:
        plan_path, motion_path = Path(source['plan']), Path(source['motion'])/'manifest.json'
        plan, motion = json.loads(plan_path.read_text()), json.loads(motion_path.read_text())
        token = plan['instance_token']
        if token in members or token not in actors or actors[token]['gaussians'] <= 0:
            raise ValueError('Duplicate, unknown or empty native instance: '+token)
        current = capture_signature(plan)
        if signature is not None and current != signature:
            raise ValueError('Object plans belong to different six-camera exposures')
        signature = current
        if motion['plan_sha256'] != sha(plan_path):
            raise ValueError('Motion belongs to another plan')
        if len(motion['rows']) != 6 or {x['camera'] for x in motion['rows']} != {x[0] for x in signature}:
            raise ValueError('Motion must cover six distinct cameras')
        for row in plan['rows']:
            physical = cache['rows'][row['sample_data_token']]
            if physical['channel'] != row['camera'] or physical['timestamp'] != row['timestamp_us']:
                raise ValueError('Wrong physical exposure')
            if Path(physical['filename']).name != Path(row['source']).name:
                raise ValueError('GT filename does not match physical exposure')
            group = cache['capture_groups'][plan['capture_group_key']]
            if group[row['camera']] != row['sample_data_token']:
                raise ValueError('Wrong capture bundle')
            frame = next(x for x in motion['rows'] if x['camera'] == row['camera'])
            if frame['timestamp_us'] != row['timestamp_us'] or abs(frame['asset_frame']-row['asset_frame']) > 1e-7:
                raise ValueError('Motion is not evaluated at actual exposure')
            if sha(frame['path']) != frame['sha256']:
                raise ValueError('Motion payload changed or missing')
        members[token] = dict(plan=plan, motion=motion, plan_sha256=sha(plan_path),
                              motion_sha256=sha(motion_path))
    if not members:
        raise ValueError("Empty object bundle")
    return members, signature


def materialize_motion(bundle, settings):
    """Export only the current bundle's existing human motion, never extend it."""
    for source in bundle['members']:
        if source.get('kind') != 'human':
            continue
        motion = Path(source['motion'])
        receipt = motion/'manifest.json'
        if receipt.exists():
            previous = json.loads(receipt.read_text())
            if previous['plan_sha256'] == sha(source['plan']) and all(
                    Path(row['path']).is_file() and sha(row['path']) == row['sha256']
                    for row in previous['rows']):
                continue
        env = os.environ.copy()
        env.update(CUDA_HOME=settings['human_cuda_home'], CC=settings['cc'], CXX=settings['cxx'],
                   TORCH_CUDA_ARCH_LIST=settings['cuda_arch'], GRID4D_HASH_BUILD=settings['grid4d_hash_build'])
        env['PATH'] = settings['human_cuda_home']+'/bin:'+env['PATH']
        subprocess.run([settings['human_python'], '-B', str(ROOT/'tools/export_human_motion.py'),
                        '--plan', source['plan'], '--runtime-source', settings['human_runtime'],
                        '--output', str(motion)], env=env, check=True, timeout=900)


def release_motion(bundle):
    """Only remove temporary payloads explicitly owned by this production run."""
    for source in bundle['members']:
        if source.get('kind') != 'human' or not source.get('temporary_motion'):
            continue
        motion = Path(source['motion']).resolve()
        receipt = motion/'manifest.json'
        if receipt.exists():
            for row in json.loads(receipt.read_text())['rows']:
                path = Path(row['path']).resolve()
                if path.parent != motion or path.suffix != '.npz':
                    raise ValueError('Refuse to delete a payload outside the owned motion directory')
                path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--hasim', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--additional-subsets', type=int, default=8)
    parser.add_argument('--minimum-free-gib', type=float, default=160)
    parser.add_argument('--validate-only', action='store_true', help='CPU-only checkpoint, identity and payload preflight; no CUDA model or rendering')
    parser.add_argument('--local-edit-envelope',action='store_true',help='Protect CNN background outside the union of physical native object boxes')
    parser.add_argument('--temporal-max-gap-us', type=int, default=600000)
    args = parser.parse_args()
    if args.additional_subsets < 0 or args.minimum_free_gib < 0:
        parser.error('Budgets must be nonnegative')
    sys.path.insert(0, str(args.source.resolve()))
    import shutil
    import numpy as np
    from PIL import Image
    from scipy.spatial.transform import Rotation
    import torch
    import yaml
    if not args.validate_only:
        from asset_cuda_runtime import initialize_asset_cuda
        initialize_asset_cuda()
    from gsplat.rendering import rasterization
    from gsplat.cuda._wrapper import spherical_harmonics, rasterize_to_pixels
    from native import load_model, remove_actors
    from probe_native import hasim_modules
    helper = hasim_modules(args.hasim)
    from hasim.reconstruction.splatad import projected
    torch.set_num_threads(4)
    spec = json.loads(args.manifest.read_text())
    if spec.get('combination_policy') != 'all_eligible_once':
        raise ValueError('v8 requires an explicitly migrated all_eligible_once manifest')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with lock(output/'.lock'):
        cache = torch.load(spec['captures'], map_location='cpu', weights_only=False)
        require_camera_geometry(cache['cameras'])
        meta = cache['result']
        temporal_inputs = []
        bundles_by_id = {}
        for bundle in spec['bundles']:
            plans = [json.loads(Path(member['plan']).read_text()) for member in bundle['members']]
            if not plans:
                raise ValueError('Empty temporal bundle')
            signatures = [capture_signature(plan) for plan in plans]
            if any(signature != signatures[0] for signature in signatures):
                raise ValueError('Temporal members have different physical exposures')
            capture_id = canonical(dict(scene=meta['scene'], exposures=signatures[0]))
            if capture_id in bundles_by_id:
                raise ValueError('Duplicate temporal capture')
            bundles_by_id[capture_id] = bundle
            temporal_inputs.append(dict(capture_id=capture_id,
                timestamp_us=min(row[2] for row in signatures[0]),
                supported_instances=[plan['instance_token'] for plan in plans]))
        temporal_rows = plan_temporal_subsets(temporal_inputs, scene=meta['scene'], seed=args.seed,
            additional_budget=args.additional_subsets, max_gap_us=args.temporal_max_gap_us, combination_policy='all_eligible_once')
        temporal_by_id = {row['capture_id']: row for row in temporal_rows}
        spec['bundles'] = [bundles_by_id[row['capture_id']] for row in temporal_rows]
        write_json(output/'temporal_plan.json', dict(scene=meta['scene'], captures=temporal_rows,
            max_gap_us=args.temporal_max_gap_us, policy='One all-eligible combination per capture; natural member changes preserve the contiguous clip'))
        from nuscenes.utils.splits import create_splits_scenes
        splits = create_splits_scenes()
        split = next((name for name in ['train', 'val'] if meta['scene'] in splits[name]), None)
        if split is None:
            raise ValueError('Scene is outside official train/validation splits')
        checkpoint = Path(meta['checkpoint'])
        config_path = checkpoint.parent.parent/'config.yml'
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['step'] != 30000:
            raise ValueError('Require completed 30000-step reconstruction')
        state = {k.removeprefix('_model.'): v for k, v in saved['pipeline'].items() if k.startswith('_model.')}
        if any(v.is_floating_point() and not torch.isfinite(v).all() for v in state.values()):
            raise ValueError('Non-finite native state')
        config = yaml.load(config_path.read_text(), Loader=yaml.Loader)
        recovered = helper.recover_metadata(config, Path(spec['raw']), state)
        if recovered['actor_position_max_error_m'] >= 1e-5 or recovered['actor_rotation_max_error'] >= 1e-5:
            raise ValueError('Native actor poses differ from official recovery')
        if [a['uuid'] for a in recovered['actors']] != [a['instance_token'] for a in meta['actors']]:
            raise ValueError('Capture cache actor IDs differ from checkpoint recovery')
        if recovered['time_offset'] != meta['time_offset'] or not np.allclose(recovered['train_from_world'], meta['train_from_world'], atol=1e-6):
            raise ValueError('Capture cache coordinate frame changed')
        actors = {a['instance_token']: dict(a) for a in meta['actors']}
        for index, actor in enumerate(actors.values()):
            if actor['actor_id'] != index:
                raise ValueError('Noncanonical cached actor ID')
            actor['gaussians'] = int((state['gauss_params.id'].reshape(-1) == index).sum())
        # Record actual code content, including the selected parser and gsplat.
        import nerfstudio, gsplat
        if Path(nerfstudio.__file__).resolve().parent.parent != args.source.resolve():
            raise ValueError('Wrong reconstruction source imported')
        code = [Path(__file__), ROOT/'native.py', ROOT/'object_subsets.py', ROOT/'temporal_subsets.py', ROOT/'delta_subsets.py', ROOT/'image_geometry.py', Path(helper.__file__), Path(projected.__file__)]
        code.extend([ROOT/'tools/insertion_signal_policy.py', ROOT/'tools/insertion_signal_policy_v2.py'])
        code.append(ROOT/'tools/render_memory_capacity.py')
        if args.local_edit_envelope:code.append(ROOT/'editing_envelope.py')
        if spec.get('motion_export'):
            code.extend([ROOT/'tools/export_human_motion.py', ROOT/'tools/baked_human_runtime.py'])
        for package in [Path(nerfstudio.__file__).parent, Path(gsplat.__file__).parent]:
            code.extend(sorted(package.rglob('*.py')))
        identity = dict(manifest_sha256=sha(args.manifest), captures_sha256=sha(spec['captures']),
                        checkpoint_sha256=sha(checkpoint), config_sha256=sha(config_path),
                        code_sha256=canonical({str(p): sha(p) for p in code}),
                        seed=args.seed, additional_subsets=args.additional_subsets, image_geometry=POLICY)
        identity['local_edit_envelope']=args.local_edit_envelope
        identity['temporal_max_gap_us']=args.temporal_max_gap_us
        # Sampling seed and input manifest ordering select variants; they must
        # not make the same render recipe a new semantic variant.
        render_identity = {key: identity[key] for key in
                           ['captures_sha256', 'checkpoint_sha256', 'config_sha256', 'code_sha256','local_edit_envelope']}
        if args.validate_only:
            preflight = []
            for bundle in spec['bundles']:
                members, signature = load_bundle(bundle, cache, actors)
                context = canonical(dict(scene=meta['scene'], exposures=signature))
                subsets = capture_subsets(bundle, temporal_by_id[context]['subsets'])
                preflight.append(dict(exposures=signature, subsets=subsets,
                                      native_gaussians={t:actors[t]['gaussians'] for t in members}))
            write_json(output/'preflight.json', dict(status='cpu_preflight_passed_gpu_render_unverified',
                scene=meta['scene'], split=split, identity=identity, bundles=preflight,
                model_loads=0, training_quality_certified=False))
            print('CPU preflight passed', len(preflight), 'bundles; no GPU render performed', flush=True)
            return
        receipt = output/'recipe.json'
        if receipt.exists() and json.loads(receipt.read_text()) != identity:
            raise ValueError('Changed inputs or renderer: require a new output directory')
        write_json(receipt, identity)
        model_memory_mib,capture_memory_mib=frozen_memory_thresholds(spec)
        def await_memory(phase,minimum_mib):
            wait_for_memory(output,phase,minimum_mib,args.minimum_free_gib,
                lambda:torch.cuda.mem_get_info(0)[0],torch.cuda.empty_cache)
        await_memory('before_model_load',model_memory_mib)
        model = load_model(state, config.pipeline.model, saved['step'], 'cuda:0')
        del saved, state, recovered
        by_name = {str(path): i for i, path in enumerate(cache['images'])}
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device='cuda:0').contiguous()
        counters = dict(completed=0, resumed=0, failed=0, no_visible_insert=0, duplicate_rgb_pairs=0,held_capture_visibility=0)
        scene_start = time.monotonic()
        for bundle in spec['bundles']:
            # Full temporal planning above is unchanged; retained groups need no payload export.
            if bundle.get('requested_subsets') == []:
                continue
            try:
                if spec.get('motion_export'):
                    materialize_motion(bundle, spec['motion_export'])
                members, signature = load_bundle(bundle, cache, actors)
            except Exception as error:
                counters['failed'] += 1
                write_json(output/'bundle_failures'/(canonical(bundle)+'.json'),
                           dict(bundle=bundle, error=type(error).__name__, message=str(error)))
                release_motion(bundle)
                continue
            context = canonical(dict(scene=meta['scene'], exposures=signature))
            subsets = capture_subsets(bundle, temporal_by_id[context]['subsets'])
            # At most six CPU target images resident for this bundle. The GPU
            # scene stays loaded across all bundles and subsets.
            targets = {}
            for subset in subsets:
                if shutil.disk_usage(output).free/2**30 < args.minimum_free_gib:
                    raise RuntimeError('Disk reserve reached; safe to resume after capacity is available')
                temporal = temporal_by_id[context]
                combination = dict(instance_tokens=list(subset), temporal_variant_id=temporal_variant_id(
                    temporal['segment_id'], subset, 'all_eligible_once'))
                recipe = dict(scene_identity=render_identity, scene=meta['scene'], exposures=signature,
                              temporal=dict(segment_id=temporal['segment_id'], frame_index=temporal['frame_index'],
                                            timestamp_us=temporal['timestamp_us'], **combination),
                              members={t: {k: members[t][k] for k in ['plan_sha256', 'motion_sha256']} for t in subset})
                # JSON roundtrip normalizes tuples before equality on resume.
                recipe = json.loads(json.dumps(recipe))
                directory = output/'groups'/canonical(recipe)
                if verified(directory, recipe):
                    counters['resumed'] += 1
                    continue
                await_memory('before_capture:'+context,capture_memory_mib)
                directory.mkdir(parents=True, exist_ok=True)
                previous_audit = directory/'audit.json'
                if previous_audit.exists():
                    previous_audit.replace(directory/('audit.stale.'+sha(previous_audit)+'.json'))
                try:
                    views = []
                    actor_ids = [actors[t]['actor_id'] for t in subset]
                    for name, exposure, timestamp in signature:
                        first = next(r for r in members[subset[0]]['plan']['rows'] if r['camera'] == name)
                        image_index = by_name.get(first['source'])
                        if image_index is None:
                            candidates = [i for path, i in by_name.items() if Path(path).name == Path(first['source']).name]
                            if len(candidates) != 1 or sha(first['source']) != sha(cache['images'][candidates[0]]):
                                raise ValueError('Missing, ambiguous or different source image alias')
                            image_index = candidates[0]
                        camera = cache['cameras'][image_index:image_index+1].to('cuda:0')
                        if camera.metadata['rolling_shutter_time'].abs().max() > 0:
                            raise ValueError('Nonzero rolling shutter needs an external motion adapter')
                        with torch.inference_mode():
                            target = model.get_camera_outputs(camera)['rgb']
                            if name in targets:
                                if not np.array_equal(target.cpu().numpy(), targets[name]):
                                    raise ValueError('Unedited target changed across subsets')
                            else:
                                targets[name] = target.cpu().numpy()
                            info = model.info
                            ids = model.gauss_params['id'].reshape(-1)
                            membership = torch.zeros_like(ids)
                            for actor_id in actor_ids:
                                membership += (ids == actor_id).float()
                            native_mask, _, _ = rasterize_to_pixels(info['means2d'], info['conics'], membership[None,:,None],
                                info['opacities'], info['pix_vels'], info['width'], info['height'], info['tile_size'],
                                info['isect_offsets'], info['flatten_ids'], packed=False)
                            native_mask = native_mask[0,...,0]
                            envelope=None
                            if args.local_edit_envelope:
                                from editing_envelope import box_envelope
                                poses,_,present_ids=model.dynamic_actors.get_boxes2world(camera.times,flatten=True)
                                cv=torch.eye(4,device='cuda:0');cv[:3]=camera.camera_to_worlds[0];cv[:3,1:3]*=-1
                                envelope=torch.zeros_like(native_mask)
                                for actor_id in actor_ids:
                                    pose=poses[present_ids==actor_id]
                                    if len(pose)!=1:raise ValueError('Original actor absent at physical exposure')
                                    envelope=torch.maximum(envelope,box_envelope(camera.get_intrinsics_matrices()[0],cv,pose[0],
                                        model.dynamic_actors.actor_sizes[actor_id],int(camera.width.item()),int(camera.height.item())))
                            with remove_actors(model, actor_ids) as removal:
                                background = model.get_camera_outputs(camera)['rgb']
                                if envelope is not None:
                                    background=background*envelope[...,None]+target*(1-envelope[...,None])
                                projection = projected.capture_projection(model.info, scene_scale=1.)
                                projection.pop('selection')
                                parts = {k: [] for k in ['means', 'quats', 'scales', 'opacities', 'colors']}
                                for token in subset:
                                    row = next(r for r in members[token]['plan']['rows'] if r['camera'] == name)
                                    entry = next(r for r in members[token]['motion']['rows'] if r['camera'] == name)
                                    actor = actors[token]
                                    if not actor['timestamps'][0] <= float(camera.times.item()) <= actor['timestamps'][-1]:
                                        raise ValueError('Outside supported native interval')
                                    _, _, present = model.dynamic_actors.get_boxes2world(camera.times, flatten=True)
                                    if int((present == actor['actor_id']).sum()) != 1:
                                        raise ValueError('Native actor absent at this exposure')
                                    np.testing.assert_allclose(camera.get_intrinsics_matrices().cpu().numpy(), row['K'], atol=1e-4, rtol=0)
                                    np.testing.assert_allclose(camera.camera_to_worlds.cpu().numpy(), row['model_camera_to_world'], atol=1e-5, rtol=0)
                                    transform = np.array(meta['train_from_world']) @ np.array(row['world_from_native'])
                                    scale = np.cbrt(np.linalg.det(transform[:3,:3]))
                                    rotation = transform[:3,:3]/scale
                                    if not np.isfinite(scale) or scale <= 0 or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-4):
                                        raise ValueError('Expected a positive uniform similarity transform')
                                    with np.load(entry['path']) as data:
                                        means = tensor(data['means']@transform[:3,:3].T+transform[:3,3])
                                        quats = tensor((Rotation.from_matrix(rotation)*Rotation.from_quat(data['quats'][:,[1,2,3,0]])).as_quat()[:,[3,0,1,2]])
                                        directions = torch.nn.functional.normalize((means-camera.camera_to_worlds[0,:3,3])@tensor(rotation), dim=-1)
                                        colors = (spherical_harmonics(entry['sh_degree'], directions, tensor(data['sh']))+.5).clamp_min(0)
                                        for key, value in dict(means=means, quats=quats, scales=tensor(data['scales']*scale),
                                                               opacities=tensor(data['opacities'].reshape(-1)), colors=colors).items():
                                            if not torch.isfinite(value).all():
                                                raise ValueError('Non-finite inserted Gaussian payload')
                                            parts[key].append(value)
                                joint = {k: torch.cat(v) for k, v in parts.items()}
                                cv = torch.eye(4, device='cuda:0'); cv[:3] = camera.camera_to_worlds[0]; cv[:3,1:3] *= -1
                                _, unoccluded_alpha, external_info = rasterization(**joint, velocities=torch.zeros_like(joint['means']),
                                    viewmats=torch.linalg.inv(cv)[None], Ks=camera.get_intrinsics_matrices(),
                                    width=int(camera.width.item()), height=int(camera.height.item()), packed=False,
                                    sh_degree=None, near_plane=.5, render_mode='RGB+ED', tile_size=projection['tile_size'], rasterize_mode='classic')
                                # One-hot channels receive the same transmittance and depth ordering as RGB.
                                # This measures each object's contribution under BOTH native and other-object occlusion.
                                membership = torch.zeros((len(joint['means']), len(subset)), device='cuda:0')
                                ranges = []
                                start = 0
                                for slot, means in enumerate(parts['means']):
                                    end = start + len(means)
                                    membership[start:end, slot] = 1
                                    ranges.append((start, end))
                                    start = end
                                combined, alpha = projected.rasterize_projected_assets(
                                    projection, external_info, torch.cat((joint['colors'], membership), dim=-1))
                                object_alpha = combined[0,...,3:3+len(subset)]
                                alpha = alpha[0,...,0]
                                torch.testing.assert_close(object_alpha.sum(-1), alpha, atol=2e-5, rtol=2e-5)
                                object_visibility = []
                                empty_native = dict(projection)
                                for field in projected._FIELDS:
                                    empty_native[field] = projection[field][:,:0].contiguous()
                                for slot, token in enumerate(subset):
                                    start, end = ranges[slot]
                                    isolated = dict(external_info)
                                    for field in projected._FIELDS:
                                        isolated[field] = external_info[field][:,start:end].contiguous()
                                    _, alone = projected.rasterize_projected_assets(
                                        empty_native, isolated, torch.ones((end-start, 1), device='cuda:0'))
                                    numerator = int((object_alpha[...,slot] > .01).sum())
                                    denominator = int((alone[0,...,0] > .01).sum())
                                    mass = float(object_alpha[...,slot].sum())
                                    isolated_mass = float(alone[0,...,0].sum())
                                    if numerator > denominator + 4 or mass > isolated_mass + max(.01, isolated_mass*1e-4):
                                        raise ValueError('Joint visibility exceeds isolated object support')
                                    object_visibility.append(dict(instance_token=token,
                                        asset_id=members[token]['plan'].get('asset_id'),
                                        camera=name, sample_data_token=exposure, timestamp_us=timestamp,
                                        alpha_threshold=.01, visible_pixels=numerator,
                                        unoccluded_in_frame_pixels=denominator,
                                        visible_fraction=numerator/denominator if denominator else None,
                                        alpha_mass=mass, unoccluded_alpha_mass=isolated_mass,
                                        denominator='Same object and camera alone, clipped to image; native and all other inserted objects excluded',
                                        visible_mask=f'{name}_instance_{slot}_alpha.png'))
                                edited = combined[0,...,:3]+background*(1-alpha[...,None])
                                removed_count = removal['removed']
                            restored = model.get_camera_outputs(camera)['rgb']
                            if not torch.equal(target, restored):
                                raise ValueError('Joint edit changed original scene after restoration')
                            files = {}
                            arrays = dict(input=edited, target=target, removed=background, alpha=alpha, native_actor_alpha=native_mask)
                            arrays['unoccluded_asset_alpha']=unoccluded_alpha[0,...,0]
                            for slot in range(len(subset)):
                                arrays[f'instance_{slot}_alpha'] = object_alpha[...,slot]
                            if envelope is not None:arrays['edit_envelope']=envelope
                            require_image_geometry(arrays)
                            for suffix, value in arrays.items():
                                if not torch.isfinite(value).all():
                                    raise ValueError('Non-finite rendered image')
                                Image.fromarray(np.uint8(np.clip(value.cpu().numpy()*255+.5, 0, 255))).save(directory/f'{name}_{suffix}.png')
                            h, w = target.shape[:2]
                            with Image.open(first['source']) as original:
                                full_frame_gt(original).save(directory/f'{name}_gt.png')
                            for suffix in [*arrays,'gt']:
                                path = directory/f'{name}_{suffix}.png'
                                digest = sha(path)
                                # Content addressing shares targets/GT and exact
                                # duplicate views, including invisible variants.
                                shared = output/'blobs'/digest[:2]/(digest+'.png')
                                shared.parent.mkdir(parents=True, exist_ok=True)
                                try:
                                    os.link(path, shared)
                                except FileExistsError:
                                    if sha(shared) != digest:
                                        raise ValueError('Corrupt shared image blob')
                                    tmp = path.with_suffix('.linktmp')
                                    if tmp.exists(): tmp.unlink()
                                    os.link(shared, tmp); tmp.replace(path)
                                files[suffix] = dict(path=path.name, sha256=digest)
                            # Validate the actual exported training image, not float bit identity.
                            if float(alpha.max()) == 0 and float(native_mask.max()) == 0 and files['input']['sha256'] != files['target']['sha256']:
                                raise ValueError('Invisible edit changed background')
                            views.append(dict(camera=name, sample_data_token=exposure, timestamp_us=timestamp,
                                width=w, height=h, crop_xyxy=[0,0,w,h],
                                instance_tokens=list(subset), object_visibility=object_visibility, restoration_max_error=0,
                                projected_visible_pixels=int((alpha>.01).sum()), removed_gaussians=removed_count,
                                unoccluded_in_frame_pixels=int((unoccluded_alpha[0,...,0]>.01).sum()),
                                visibility_denominator='Joint inserted subset in frame without native occluders; per-instance fractions not inferred',
                                unchanged=files['input']['sha256']==files['target']['sha256'], files=files))
                    from tools.insertion_signal_policy_v2 import assess
                    kinds = {json.loads(Path(m['plan']).read_text())['instance_token']:m['kind'] for m in bundle['members']}
                    signal = visibility_resolution(spec,assess(views, {t:kinds[t] for t in subset}))
                    if signal['disposition'] != 'keep':
                        # Intermediate visibility probes never become training groups.
                        # Frozen source contracts hold the entire capture. Only
                        # unfrozen legacy manifests may retry a smaller subset.
                        discarded = output/'visibility_probes'/directory.name
                        discarded.parent.mkdir(exist_ok=True)
                        write_json(directory/'signal.json', signal)
                        write_json(directory/'recipe.json', recipe)
                        if discarded.exists():
                            shutil.rmtree(discarded)
                        directory.replace(discarded)
                        if signal['disposition']=='hold_complete_capture':
                            counters['held_capture_visibility']+=1
                            write_json(output/'capture_holds'/(context+'.json'),dict(
                                state='held_complete_capture_no_retry',scene=meta['scene'],renderer_capture_id=context,
                                exposures=[dict(camera=c,sample_data_token=e,timestamp_us=t) for c,e,t in signature],
                                instance_tokens=list(subset),signal=signal,preserved_output=str(discarded),
                                source_manifest=dict(path=str(args.manifest.resolve()),sha256=sha(args.manifest))))
                        elif signal['eligible_instances']:
                            subsets.append(tuple(signal['eligible_instances']))
                        continue
                    visible = any(v['projected_visible_pixels'] for v in views)
                    counters['no_visible_insert'] += not visible
                    write_json(directory/'audit.json', dict(recipe=recipe, scene=meta['scene'], split=split, instance_tokens=list(subset),
                        status='candidate_pending_visual_quality' if visible else 'hold_no_visible_insert',
                        training_quality_certified=False, views=views, combination_policy='all_eligible_once', signal=signal,
                        supervision=dict(primary='gt',meaning='Original physical exposure RGB',target='unedited reconstruction reference'),
                        composition='Joint external/native Gaussian-center depth and opacity sorting; RGB-over-native-CNN remains an approximation'))
                    counters['completed'] += 1
                except Exception as error:
                    counters['failed'] += 1
                    resource_failure=isinstance(error,torch.cuda.OutOfMemoryError)
                    write_json(directory/'failure.json', dict(error=type(error).__name__, message=str(error), recipe=recipe,
                        resource_failure=resource_failure,automatic_retry=False))
                    if resource_failure:torch.cuda.empty_cache()
                    print('FAILED', directory.name, type(error).__name__, str(error), flush=True)
                write_json(output/'status.json', dict(state='running', counters=counters, updated=time.time(),
                    model_loads=1, seconds=time.monotonic()-scene_start, training_quality_certified=False))
            del targets
            release_motion(bundle)
        pairs = set(); total = 0; final_captures = set()
        for path in (output/'groups').glob('*/audit.json'):
            audit = json.loads(path.read_text())
            if not verified(path.parent, audit['recipe']):
                raise ValueError('Final output verification failed: '+str(path))
            capture = canonical(sorted(audit['recipe']['exposures']))
            if capture in final_captures:
                raise ValueError('More than one final group for the same physical capture')
            final_captures.add(capture)
            for view in audit['views']:
                total += 1
                pairs.add((view['sample_data_token'], *(view['files'][key]['sha256'] for key in ['input','target','gt'])))
        counters['duplicate_rgb_pairs'] = total-len(pairs)
        write_json(output/'status.json', dict(state='finished_candidates' if not counters['failed'] else 'finished_with_failures',
            counters=counters, model_loads=1, unique_rgb_pairs=len(pairs), updated=time.time(),
            seconds=time.monotonic()-scene_start, training_quality_certified=False))


if __name__ == '__main__':
    main()
