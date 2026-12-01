"""Bake a bounded, axis-preserving dimension correction into an existing rigid PLY.

This does not generate an object or edit the library. Gaussian covariance is
transformed together with centres, while colours, opacity and identity persist.
The result is a candidate requiring source and held-out insertion review.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transform_gaussians(means, quats_wxyz, scales, factors):
    factors = np.asarray(factors, dtype=np.float64)
    if factors.shape != (3,) or not np.isfinite(factors).all() or np.any(factors <= 0):
        raise ValueError('Require three finite positive axis factors')
    rotation = Rotation.from_quat(np.asarray(quats_wxyz)[:, [1, 2, 3, 0]]).as_matrix()
    factor = factors[None, :, None] * rotation * np.asarray(scales)[:, None, :]
    u, singular, _ = np.linalg.svd(factor)
    u[np.linalg.det(u) < 0, :, -1] *= -1
    quats = Rotation.from_matrix(u).as_quat()[:, [3, 0, 1, 2]]
    reconstructed = (u * singular[:, None, :]) @ (u * singular[:, None, :]).transpose(0, 2, 1)
    covariance = factor @ factor.transpose(0, 2, 1)
    relative = np.max(np.max(np.abs(covariance-reconstructed), axis=(1, 2)) /
                      np.maximum(np.max(np.abs(covariance), axis=(1, 2)), 1e-30))
    if not np.isfinite(singular).all() or np.any(singular <= 0) or relative > 1e-10:
        raise ValueError('Invalid covariance conversion')
    return np.asarray(means)*factors, quats, singular, float(relative)


def build(plan_path, output, plyfile_module=None):
    if plyfile_module:
        import importlib.util
        spec=importlib.util.spec_from_file_location('pair_plyfile',plyfile_module)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        PlyData,PlyElement=module.PlyData,module.PlyElement
    else:
        from plyfile import PlyData, PlyElement
    if output.exists():
        raise ValueError('Use a fresh variant directory')
    plan = json.loads(plan_path.read_text())
    source = Path(plan['asset'])
    metadata = json.loads((source.parent/'asset.json').read_text())
    canonical = metadata['canonical']
    if sha(source) != canonical['sha256']:
        raise ValueError('Source PLY changed')
    if canonical['up'] != '+Z' or not canonical.get('heading_verified') or metadata['category'] not in {'car','bus','truck'}:
        raise ValueError('This variant tool requires verified canonical vehicle axes')
    original_size = np.asarray(canonical['size_xyz'], dtype=np.float64)
    target_size = np.asarray(plan['native_dimensions_wlh'])[[1, 0, 2]]/plan['uniform_scale']
    factors = target_size/original_size
    if np.max(np.abs(factors-1)) > .15:
        raise ValueError('Correction exceeds this bounded experiment (15 percent)')
    vertex = PlyData.read(source)['vertex'].data.copy()
    stack = lambda keys: np.stack([vertex[k] for k in keys], axis=-1).astype(np.float64)
    means, quats, scales, error = transform_gaussians(
        stack(['x','y','z']), stack(['rot_0','rot_1','rot_2','rot_3']),
        np.exp(stack(['scale_0','scale_1','scale_2'])), factors)
    for keys, values in [(['x','y','z'],means), (['rot_0','rot_1','rot_2','rot_3'],quats),
                         (['scale_0','scale_1','scale_2'],np.log(scales))]:
        for i, key in enumerate(keys):
            vertex[key] = values[:,i]
    output.mkdir(parents=True)
    payload = output/'asset.ply'
    PlyData([PlyElement.describe(vertex, 'vertex')], text=False, byte_order='<').write(payload)
    candidate = deepcopy(metadata)
    candidate['canonical'].update(canonical_path='asset.ply', sha256=sha(payload), size_xyz=target_size.tolist())
    # Prior bounds/validation describe the old payload and must not certify this one.
    candidate['canonical'].pop('validation', None)
    candidate['canonical'].pop('collision_footprint_xy', None)
    receipt = dict(source_ply=str(source.resolve()), source_sha256=sha(source),
        source_metadata_sha256=sha(source.parent/'asset.json'), source_plan=str(plan_path.resolve()),
        source_plan_sha256=sha(plan_path), axis_factors_xyz=factors.tolist(),
        original_size_xyz=original_size.tolist(), corrected_size_xyz=target_size.tolist(),
        covariance_relative_max=error, gaussians=len(vertex), new_object_generated=False,
        colours_opacity_preserved=True, asset_id=plan['asset_id'], instance_token=plan['instance_token'],
        canonical_axes_unchanged=True, nominal_bottom_unchanged=True, visual_review_pending=True,
        policy='Geometry variant of the same asset; existing library untouched; no per-camera or per-frame correction.')
    candidate['geometry_variant'] = receipt
    candidate['status'] = 'geometry_candidate_pending_insertion'
    (output/'asset.json').write_text(json.dumps(candidate,indent=2)+'\n')
    (output/'dimension_correction.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if (source.parent/'source_camera.json').exists():
        (output/'source_camera.json').symlink_to((source.parent/'source_camera.json').resolve())
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--plyfile-module',type=Path)
    args=parser.parse_args();build(args.plan,args.output,args.plyfile_module)
