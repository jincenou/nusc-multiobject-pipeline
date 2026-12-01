"""CPU triage of native removal outside the selected objects' shared 3D boxes.

This never edits images or certifies removal inside the boxes. A passing result
still needs identity, residual, geometry, action and occlusion review. Target
blur is not a rejection criterion. Evidence is bound to the saved render audit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from functools import lru_cache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    path = Path(path)
    s = path.stat()
    return _digest(str(path), s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


@lru_cache(maxsize=65536)
def _digest(path, device, inode, size, mtime):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def locality_metrics(target, removed, envelope, threshold=2):
    import numpy as np
    if target.shape != removed.shape or target.shape[:2] != envelope.shape or target.ndim != 3:
        raise ValueError('Mismatched image/envelope dimensions')
    difference = np.abs(target.astype(np.int16) - removed.astype(np.int16)).max(axis=-1)
    changed = difference > threshold
    exterior = envelope <= 0
    outside = changed & exterior
    return dict(changed_pixels=int(changed.sum()), exterior_pixels=int(exterior.sum()),
                exterior_changed_pixels=int(outside.sum()),
                exterior_changed_fraction=float(outside.sum() / max(1, exterior.sum())),
                exterior_max_difference=int(difference[exterior].max()) if exterior.any() else 0,
                envelope_pixels=int((~exterior).sum()))


def evidence_roles(view, tokens):
    required = {'input', 'target', 'gt', 'removed', 'alpha', 'native_actor_alpha'}
    if 'object_visibility' in view:
        required |= {'unoccluded_asset_alpha'} | {f'instance_{i}_alpha' for i in range(len(tokens))}
        observations = view['object_visibility']
        if len(observations) != len(tokens) or {o['instance_token'] for o in observations} != set(tokens):
            raise ValueError('Incomplete per-instance visibility evidence')
        for i, token in enumerate(tokens):
            observation = next(o for o in observations if o['instance_token'] == token)
            if observation['visible_mask'] != view['files'][f'instance_{i}_alpha']['path']:
                raise ValueError('Per-instance mask differs from image evidence')
    actual = set(view['files'])
    if not required <= actual or actual - required - {'edit_envelope'}:
        raise ValueError('Incomplete or unknown image evidence')
    return actual


def audit(manifest_path, audit_paths, source, output, final_input_only=False):
    import numpy as np
    from PIL import Image
    import torch
    sys.path.insert(0, str(source))
    from nerfstudio.model_components.dynamic_actors import DynamicActors
    from editing_envelope import box_envelope
    from object_subsets import capture_signature
    torch.set_num_threads(2)
    from scipy.spatial.transform import Rotation
    from nuscenes.utils.splits import create_splits_scenes
    manifest = json.loads(manifest_path.read_text())
    cache_path = Path(manifest['captures'])
    cache = torch.load(cache_path, map_location='cpu', weights_only=False)
    meta = cache['result']
    first = Path(cache['images'][0])
    physical_first = next(r for r in cache['rows'].values() if Path(r['filename']).name == first.name)
    if not str(first).endswith(physical_first['filename']): raise ValueError('Cannot locate raw metadata')
    raw = Path(str(first)[:-len(physical_first['filename'])])
    tables = {name: {r['token']:r for r in json.loads((raw/'v1.0-trainval'/(name+'.json')).read_text())}
              for name in ['sample_data','sample','scene','calibrated_sensor','sensor','ego_pose','instance']}
    splits = create_splits_scenes()
    def pose(record):
        value = np.eye(4)
        value[:3,:3] = Rotation.from_quat(np.asarray(record['rotation'])[[1,2,3,0]]).as_matrix()
        value[:3,3] = record['translation']
        return value
    @lru_cache(maxsize=12)
    def read_rgb(path):
        with Image.open(path) as im: return np.asarray(im.convert('RGB'))
    checkpoint = Path(meta['checkpoint'])
    identity = dict(captures_sha256=digest(cache_path), checkpoint_sha256=digest(checkpoint),
                    config_sha256=digest(checkpoint.parent.parent/'config.yml'))
    if not final_input_only:
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        dynamic = DynamicActors.__new__(DynamicActors)
        torch.nn.Module.__init__(dynamic)
        for key, value in saved['pipeline'].items():
            if key.startswith('_model.dynamic_actors.'):
                dynamic.register_buffer(key.removeprefix('_model.dynamic_actors.'), value)
        dynamic.n_times, dynamic.n_actors = dynamic.actor_positions.shape[:2]
        dynamic.actor_editing = dict(lateral=0., longitudinal=0., rotation=0., index=-1., height=0.)
        dynamic.eval()
        del saved
    actors = {x['instance_token']: x for x in meta['actors']}
    lookup = {str(p): i for i, p in enumerate(cache['images'])}
    plans = {}
    for bundle in manifest['bundles']:
        for member in bundle['members']:
            p = Path(member['plan']); sha = digest(p)
            plans[sha] = json.loads(p.read_text())
    checked_images = set()
    checked_gt = set()
    results = []
    for path in audit_paths:
        row = dict(audit=str(path.resolve()), audit_sha256=digest(path), views=[])
        try:
            report = json.loads(path.read_text())
            from capture_groups import CAMERAS
            if len(report['views']) != 6 or {v['camera'] for v in report['views']} != set(CAMERAS):
                raise ValueError('Incomplete six-camera group')
            if len({v['sample_data_token'] for v in report['views']}) != 6:
                raise ValueError('Repeated physical exposure')
            if report['scene'] != meta['scene']:
                raise ValueError('Audit belongs to another scene')
            if report['scene'] not in splits.get(report['split'], []): raise ValueError('Wrong official scene split')
            recipe = report['recipe']
            if any(recipe['scene_identity'].get(k) != v for k, v in identity.items()):
                raise ValueError('Render used different capture/checkpoint/config evidence')
            tokens = sorted(recipe['members'])
            if tokens != sorted(report['instance_tokens']) or not tokens:
                raise ValueError('Inconsistent selected instances')
            signature = json.loads(json.dumps(capture_signature(dict(rows=report['views']))))
            if signature != recipe['exposures']:
                raise ValueError('Wrong physical exposure bundle')
            members = {t: plans[recipe['members'][t]['plan_sha256']] for t in tokens}
            for token, plan in members.items():
                if token not in tables['instance']: raise ValueError('Unknown official instance')
                if plan['instance_token'] != token or json.loads(json.dumps(capture_signature(plan))) != signature:
                    raise ValueError('Selected plan does not match audited exposures')
            for view in report['views']:
                if view['restoration_max_error'] != 0 or sorted(view['instance_tokens']) != tokens:
                    raise ValueError('Invalid restoration or per-view selection')
                plan_row = next(r for r in members[tokens[0]]['rows'] if r['camera'] == view['camera'])
                camera = cache['cameras'][lookup[plan_row['source']]:lookup[plan_row['source']]+1]
                physical = cache['rows'][view['sample_data_token']]
                if physical['timestamp'] != view['timestamp_us'] or physical['channel'] != view['camera']:
                    raise ValueError('Capture metadata mismatch')
                native = tables['sample_data'][view['sample_data_token']]
                calibration = tables['calibrated_sensor'][native['calibrated_sensor_token']]
                channel = tables['sensor'][calibration['sensor_token']]['channel']
                scene_token = tables['sample'][native['sample_token']]['scene_token']
                if (channel != view['camera'] or native['timestamp'] != view['timestamp_us'] or
                    tables['scene'][scene_token]['name'] != report['scene']): raise ValueError('Raw exposure mismatch')
                expected = np.asarray(meta['train_from_world']) @ pose(tables['ego_pose'][native['ego_pose_token']]) @ pose(calibration)
                expected[:3,1:3] *= -1
                if not np.allclose(camera.camera_to_worlds[0].numpy(), expected[:3], rtol=0, atol=2e-3):
                    raise ValueError('Camera extrinsics differ from raw metadata')
                if not np.allclose(camera.get_intrinsics_matrices()[0].numpy(), calibration['camera_intrinsic'], rtol=0, atol=1e-3):
                    raise ValueError('Camera intrinsics differ from raw metadata')
                if final_input_only:
                    # The user's final-input policy does not reject hidden removal
                    # remnants. Retain full provenance/PNG/GT checks, without
                    # computing the diagnostic removed-image box projection.
                    w, h = int(camera.width.item()), int(camera.height.item())
                    required = evidence_roles(view, tokens)
                    if (w, h) != (1600, 900): raise ValueError('Expected six-camera 900x1600 output')
                    for token in tokens:
                        actor = actors[token]
                        if not actor['timestamps'][0] <= float(camera.times.item()) <= actor['timestamps'][-1]:
                            raise ValueError('Exposure outside native trajectory')
                    for name in sorted(required):
                        entry = view['files'][name]; image = path.parent / entry['path']
                        if image.is_symlink() or image.resolve().parent != path.parent.resolve() or digest(image) != entry['sha256']:
                            raise ValueError('Changed or misplaced image')
                        st = image.stat()
                        key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, w, h)
                        if key not in checked_images:
                            with Image.open(image) as im:
                                if im.size != (w, h): raise ValueError('Unexpected image dimensions')
                                im.verify()
                            checked_images.add(key)
                    gt = view['files']['gt']
                    original_path = raw/native['filename']
                    st = original_path.stat()
                    gt_key = (gt['sha256'], str(original_path), st.st_size, st.st_mtime_ns, w, h)
                    if gt_key not in checked_gt:
                        with Image.open(original_path) as im:
                            original = np.asarray(im.convert('RGB').crop((0,0,w,h)))
                        if not np.array_equal(read_rgb(str(path.parent/gt['path'])), original):
                            raise ValueError('GT differs from original pixels')
                        checked_gt.add(gt_key)
                    row['views'].append(dict(camera=view['camera'], sample_data_token=view['sample_data_token'],
                                             timestamp_us=view['timestamp_us'], final_input_evidence_verified=True))
                    continue
                with torch.inference_mode():
                    poses, _, ids = dynamic.get_boxes2world(camera.times, flatten=True)
                cv = torch.eye(4); cv[:3] = camera.camera_to_worlds[0]; cv[:3, 1:3] *= -1
                w, h = int(camera.width.item()), int(camera.height.item())
                envelope = torch.zeros((h, w))
                for token in tokens:
                    actor = actors[token]
                    if not actor['timestamps'][0] <= float(camera.times.item()) <= actor['timestamps'][-1]:
                        raise ValueError('Exposure outside native trajectory')
                    actor_pose = poses[ids == actor['actor_id']]
                    if len(actor_pose) != 1:
                        raise ValueError('Missing native pose')
                    mask = box_envelope(camera.get_intrinsics_matrices()[0], cv, actor_pose[0],
                                        dynamic.actor_sizes[actor['actor_id']], w, h,
                                        padding_m=.25, halo_pixels=8, feather_pixels=0)
                    envelope = torch.maximum(envelope, mask)
                arrays = {}
                required = evidence_roles(view, tokens)
                for name in sorted(required):
                    entry = view['files'][name]; image = path.parent / entry['path']
                    if image.resolve().parent != path.parent.resolve() or digest(image) != entry['sha256']:
                        raise ValueError('Changed or misplaced image')
                    with Image.open(image) as im:
                        if im.size != (w, h): raise ValueError('Unexpected image dimensions')
                        im.verify()
                    if name in ['input','target','removed','gt']: arrays[name] = read_rgb(str(image))
                with Image.open(raw/native['filename']) as im:
                    original = np.asarray(im.convert('RGB').crop((0,0,w,h)))
                if not np.array_equal(arrays['gt'], original): raise ValueError('GT differs from original pixels')
                measured = locality_metrics(arrays['target'], arrays['removed'], envelope.numpy())
                insertion = locality_metrics(arrays['removed'], arrays['input'], envelope.numpy())
                mse = float(np.square((arrays['target'].astype(np.float32)-arrays['gt'])/255).mean())
                measured.update(target_psnr_db=float(-10*np.log10(max(mse,1e-12))),
                                insertion_exterior_changed_pixels=insertion['exterior_changed_pixels'],
                                insertion_exterior_changed_fraction=insertion['exterior_changed_fraction'])
                row['views'].append(dict(camera=view['camera'], sample_data_token=view['sample_data_token'],
                                         timestamp_us=view['timestamp_us'], **measured))
            row['status'] = ('final_input_evidence_pass_pending_visual_review' if final_input_only
                             else 'hold_off_object_removal' if any(v['exterior_changed_pixels'] > 0 for v in row['views'])
                             else 'hold_off_object_insertion' if any(v['insertion_exterior_changed_pixels'] > 0 for v in row['views'])
                             else 'locality_pass_only_pending_other_reviews')
        except (OSError, ValueError, KeyError, TypeError) as error:
            row.update(status='invalid_evidence', error=str(error))
        results.append(row)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix('.progress.tmp')
        temporary.write_text(json.dumps(dict(scene=meta['scene'], updated=time.time(), checked=len(results), total=len(audit_paths))))
        temporary.replace(output.with_suffix('.progress.json'))
    result = dict(scene=meta['scene'], manifest=str(manifest_path.resolve()), manifest_sha256=digest(manifest_path),
                  **identity, checkpoint=str(checkpoint),
                  auditor_sha256=digest(__file__), target_blur_rejected=False, training_quality_certified=False,
                  audit_mode='final_input_integrity' if final_input_only else 'locality_diagnostics',
                  policy=dict(box_padding_m=.25, halo_pixels=8, changed_threshold_uint8=2,
                              status='conservative_triage_not_automatic_acceptance'), results=results,
                  limitation='Projected boxes are conservative support, not semantic segmentation. Exterior changes may include CNN receptive-field effects; inspect held groups. Interior remnants and erroneous asset placement are not certified.')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2)+'\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--audits', type=Path, nargs='+', required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = audit(a.manifest, a.audits, a.source, a.output)
    print(json.dumps(dict(scene=result['scene'], results=result['results']), indent=2))


if __name__ == '__main__': main()
