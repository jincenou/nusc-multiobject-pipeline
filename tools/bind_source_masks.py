"""Bind saved foreground masks to exact nuScenes images by content hash.

Only alpha is used as fitting evidence; RGB is never copied into an input.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rigid_evidence import source_policy


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_instance(source, scene, fallback_identity=None):
    """Read an explicit historical binding, never infer identity from a filename."""
    if source.get('scene_id', scene) != scene:
        raise ValueError('Source belongs to another scene')
    claims = {source['instance_token']} if source.get('instance_token') else set()
    for binding in [source.get('production_identity'), fallback_identity]:
        if not binding:
            continue
        parts = binding.get('native_id', '').split(':')
        if binding.get('status') != 'matched' or len(parts) != 3 or parts[:2] != ['nuscenes', scene]:
            raise ValueError('Invalid source production identity or scene')
        claims.add(parts[2])
    if len(claims) != 1 or not re.fullmatch('[0-9a-f]{32}', next(iter(claims), '')):
        raise ValueError('Missing or conflicting source instance identity')
    return next(iter(claims))


def verify_source_reference(reference, row, source_sha, instance_token):
    """Missing legacy camera fields can use an already unique JPEG-hash match.

    Never inherit the primary camera for a secondary reference: the same
    physical instance may have references from different cameras.
    """
    channel = row['channel']
    if channel not in {'CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
                       'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'}:
        raise ValueError('Matched source is not a physical camera exposure')
    claimed = reference.get('camera_name') or reference.get('camera')
    if claimed:
        claimed = claimed.upper()
        if not claimed.startswith('CAM_'):
            claimed = 'CAM_' + claimed
        if claimed != channel:
            raise ValueError('Source camera mismatch')
    if reference.get('instance_token', instance_token) != instance_token:
        raise ValueError('Source reference instance mismatch')
    if reference.get('sample_data_token', row['token']) != row['token']:
        raise ValueError('Source exposure token mismatch')
    if reference.get('timestamp_us', row['timestamp']) != row['timestamp']:
        raise ValueError('Source exposure timestamp mismatch')
    for expected in [reference.get('source_sha256'),
                     reference.get('quality_review', {}).get('source_sha256')]:
        if expected and expected != source_sha:
            raise ValueError('Reviewed source JPEG hash mismatch')
    return 'explicit_camera_and_unique_jpeg_sha256' if claimed else 'unique_jpeg_sha256_to_official_capture'


def bind(asset, captures, allow_reviewed_mild=False, allow_single_clear=False, allow_single_reviewed=False):
    import torch
    source = json.loads((asset / 'source_camera.json').read_text())
    cache = torch.load(captures, map_location='cpu', weights_only=False)
    metadata = json.loads((asset / 'asset.json').read_text())
    identity = source_instance(source, cache['result']['scene'],
                               metadata.get('provenance', {}).get('production_identity'))
    if identity not in {r['instance_token'] for r in cache['result']['actors']}:
        raise ValueError('Bound source instance absent from current checkpoint recovery')
    rows = {Path(r['filename']).name: r for r in cache['rows'].values()}
    policy = source_policy(source['real_images'], allow_reviewed_mild, allow_single_clear, allow_single_reviewed)
    if policy['mode'] == 'insufficient':
        raise ValueError('Insufficient independent reviewed source observations')
    references = policy['references']
    wanted = {digest(asset / r['source_image']) for r in references}
    matches = {}
    for image in cache['images']:
        value = digest(image)
        if value in wanted:
            matches.setdefault(value, []).append((image, rows[Path(image).name]))
    result = []
    for reference in references:
        if not reference.get('real_view_eligible', False):
            continue
        sha = digest(asset / reference['source_image'])
        candidates = matches.get(sha, [])
        if len(candidates) != 1:
            raise ValueError(f'Expected one exact source match: {reference["source_image"]}')
        image, row = candidates[0]
        binding_basis = verify_source_reference(reference, row, sha, identity)
        rgba = asset / reference['rgba_path']
        rgba_sha = digest(rgba)
        if rgba_sha != reference['sha256']:
            raise ValueError('Source mask hash mismatch')
        result.append(dict(sample_data_token=row['token'], timestamp_us=row['timestamp'],
                           camera=row['channel'], source=str(image), source_sha256=sha,
                           rgba=str(rgba), rgba_sha256=rgba_sha,
                           crop_box=reference['crop_box'],
                           occlusion=reference.get('quality_review', {}).get('review', {}).get('occlusion'),
                           quality_review=reference.get('quality_review', {}),
                           camera_binding_basis=binding_basis))
    if len({r['sample_data_token'] for r in result}) != len(result):
        raise ValueError('Repeated physical source exposure')
    return dict(asset=str(asset), captures=str(captures), instance_token=identity, views=result,
                source_policy=policy['mode'], minimum_source_iou=policy['minimum_iou'],
                evidence='Exact source JPEG SHA-256 and saved RGBA SHA-256; alpha only')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--asset', type=Path, required=True)
    parser.add_argument('--captures', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-reviewed-mild', action='store_true')
    parser.add_argument('--allow-single-clear', action='store_true')
    parser.add_argument('--allow-single-reviewed', action='store_true')
    args = parser.parse_args()
    result = bind(args.asset, args.captures, args.allow_reviewed_mild, args.allow_single_clear, args.allow_single_reviewed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'matched_views': len(result['views']), 'output': str(args.output)}))
