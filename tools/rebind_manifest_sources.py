"""Rebind verified image aliases to one capture cache without changing geometry.

Plans and motion receipts are copied; original evidence and payloads stay intact.
Image bytes, official exposure identity and calibrated cameras must all agree.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + '\n')


def rebind_row(row, cache, index):
    physical = cache['rows'][row['sample_data_token']]
    if physical['channel'] != row['camera'] or physical['timestamp'] != row['timestamp_us']:
        raise ValueError('Wrong physical exposure identity')
    name = Path(physical['filename']).name
    if Path(row['source']).name != name or len(index.get(name, [])) != 1:
        raise ValueError('Missing or ambiguous image identity')
    i = index[name][0]
    source = str(cache['images'][i])
    old_sha, new_sha = sha(row['source']), sha(source)
    if old_sha != new_sha:
        raise ValueError('Source aliases contain different image bytes')
    camera = cache['cameras'][i:i+1]
    np.testing.assert_allclose(camera.get_intrinsics_matrices().cpu().numpy(), row['K'], atol=1e-4, rtol=0)
    np.testing.assert_allclose(camera.camera_to_worlds.cpu().numpy(), row['model_camera_to_world'], atol=1e-5, rtol=0)
    if int(camera.width.item()) != row['width'] or int(camera.height.item()) != row['height']:
        raise ValueError('Different image dimensions')
    return source, dict(sample_data_token=row['sample_data_token'], old_source=row['source'],
                        new_source=source, image_sha256=new_sha)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError('Require a new evidence directory')
    spec = json.loads(a.manifest.read_text())
    cache = torch.load(spec['captures'], map_location='cpu', weights_only=False)
    index = {}
    for i, path in enumerate(cache['images']):
        index.setdefault(Path(path).name, []).append(i)
    result = deepcopy(spec)
    verified = []
    # Validate every row and payload before writing a new manifest.
    prepared = {}
    for bundle in result['bundles']:
        for member in bundle['members']:
            key = (member['plan'], member['motion'])
            if key not in prepared:
                plan = json.loads(Path(key[0]).read_text())
                motion = json.loads((Path(key[1])/'manifest.json').read_text())
                if motion['plan_sha256'] != sha(key[0]):
                    raise ValueError('Motion is bound to another plan')
                for frame in motion['rows']:
                    if sha(frame['path']) != frame['sha256']:
                        raise ValueError('Changed motion payload')
                receipts = []
                for row in plan['rows']:
                    source, receipt = rebind_row(row, cache, index)
                    receipts.append(receipt)
                    row['source'] = source
                dest = a.output/'members'/str(len(prepared))
                prepared[key] = (plan, motion, dest)
                verified.append(dict(original_plan=key[0], original_plan_sha256=sha(key[0]),
                    original_motion_manifest_sha256=sha(Path(key[1])/'manifest.json'), rows=receipts))
            dest = prepared[key][2]
            member.update(plan=str((dest/'plan.json').resolve()), motion=str((dest/'motion').resolve()),
                          temporary_motion=False)
    for plan, motion, dest in prepared.values():
        write(dest/'plan.json', plan)
        motion['plan_sha256'] = sha(dest/'plan.json')
        write(dest/'motion/manifest.json', motion)
    write(a.output/'manifest.json', result)
    write(a.output/'verification.json', dict(source_manifest=str(a.manifest), source_sha256=sha(a.manifest),
        captures_sha256=sha(spec['captures']), members=verified,
        changed_fields=['plan.rows.source', 'motion.plan_sha256', 'manifest member paths'],
        geometry_and_action_unchanged=True, shared_payloads_never_deleted=True))
    print(json.dumps(dict(members=len(prepared), bundles=len(result['bundles']), output=str(a.output))))


if __name__ == '__main__':
    main()
