"""Reuse published geometry as a comparison baseline, never its scene RGB."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--asset', type=Path, required=True)
    p.add_argument('--probe', type=Path, required=True)
    p.add_argument('--prior-records', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    prepare(a)


def prepare(a):
    """Prepare one exposure bundle without starting a new Python interpreter."""
    manifest = json.loads((a.asset / 'manifest.json').read_text())
    identity = manifest['provenance']['selection']['instance_token']
    camera = manifest['provenance']['selection']['camera']
    rows = [json.loads(line) for line in a.prior_records.open() if a.asset.name in line]
    rows = sorted([r for r in rows if r['instance_token'] == identity and r['camera'] == camera], key=lambda x:x['timestamp_us'])
    if len({r['timestamp_us'] for r in rows}) != len(rows):
        raise ValueError('Duplicate source exposure in alignment baseline')
    times = np.array([r['timestamp_us'] for r in rows], dtype=np.int64)
    matrices = np.array([r['world_from_native'] for r in rows])
    scales = np.cbrt(np.linalg.det(matrices[:, :3, :3]))
    if np.any(scales <= 0):
        raise ValueError('Invalid similarity transform')
    rotations = matrices[:, :3, :3] / scales[:, None, None]
    np.testing.assert_allclose(rotations.transpose(0,2,1) @ rotations, np.broadcast_to(np.eye(3), rotations.shape), atol=1e-5)
    native = json.loads((a.asset / 'refs/native.json').read_text())
    mapping = json.loads((a.asset / 'refs/frame_mapping.json').read_text())['frames']
    origin = int(native['frames'][0]['frame_timestamp_micros'])
    source_times = np.array([r['source_relative_exposure_seconds'] for r in mapping])
    slots = np.array([r['slot'] for r in mapping], dtype=float)
    if np.any(np.diff(source_times) <= 0):
        raise ValueError('Non-monotonic source action clock')
    probe = json.loads(a.probe.read_text())
    views = probe['views']
    for row in views:
        t = row['timestamp_us']
        if t < times[0] or t > times[-1]:
            raise ValueError('Exposure outside alignment interval')
        relative = (t-origin)/1e6
        if relative < source_times[0] or relative > source_times[-1]:
            raise ValueError('Exposure outside learned action interval')
        right = min(max(int(np.searchsorted(times, t)),1),len(times)-1)
        left = right-1
        fraction = (t-int(times[left]))/(int(times[right])-int(times[left]))
        rotation = Slerp([0,1], Rotation.from_matrix(rotations[[left,right]]))([fraction]).as_matrix()[0]
        world = np.eye(4)
        world[:3,:3] = rotation*((1-fraction)*scales[left]+fraction*scales[right])
        world[:3,3] = (1-fraction)*matrices[left,:3,3]+fraction*matrices[right,:3,3]
        row['world_from_native'] = world.tolist()
        row['asset_frame'] = float(np.interp(relative, source_times, slots))
    result = dict(asset=str(a.asset.resolve()), instance_token=identity, rows=views,
                  geometry_basis='One shared prior primary-camera world trajectory, interpolated at each true exposure; comparison baseline only',
                  prior_records=str(a.prior_records.resolve()), prior_records_sha256=hashlib.sha256(a.prior_records.read_bytes()).hexdigest(),
                  probe=str(a.probe.resolve()), quality_approved=False)
    if probe.get('capture_group_key'):result['capture_group_key']=probe['capture_group_key']
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2)+'\n')
    print([(r['camera'], r['asset_frame']) for r in views])


if __name__ == '__main__':
    main()
