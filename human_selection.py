"""Validate an explicit, provenance-bound human point-selection experiment."""
import hashlib
import json
from pathlib import Path


def load_selection(path, plan_path, manifest, count):
    import numpy as np
    path=Path(path);plan_path=Path(plan_path)
    value=json.loads(path.read_text());plan=json.loads(plan_path.read_text())
    if value['instance_token']!=plan['instance_token'] or value['instance_token']!=manifest['provenance']['selection']['instance_token']:
        raise ValueError('Point selection belongs to another physical instance')
    if value['runtime_source_hashes']!=manifest['source_hashes'] or value['original_gaussians']!=count:
        raise ValueError('Point selection belongs to another runtime')
    if hashlib.sha256(plan_path.read_bytes()).hexdigest() not in value['plan_sha256s']:
        raise ValueError('Plan was not evaluated by the point selection proposal')
    if any(not any(abs(row['asset_frame']-frame)<1e-9 for frame in value['evaluated_frames']) for row in plan['rows']):
        raise ValueError('Action time was not evaluated by the point selection proposal')
    file=path.parent/value['indices_file']
    if file.resolve().parent!=path.resolve().parent or hashlib.sha256(file.read_bytes()).hexdigest()!=value['indices_sha256']:
        raise ValueError('Changed point selection payload')
    ids=np.load(file,allow_pickle=False)
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or ids[0]<0 or ids[-1]>=count or np.any(np.diff(ids.astype(np.int64))<=0):
        raise ValueError('Invalid or repeated point IDs')
    if len(ids)!=value['retained_gaussians']:raise ValueError('Point count mismatch')
    return ids,dict(selection_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),indices_sha256=value['indices_sha256'],
        original_gaussians=count,retained_gaussians=len(ids),status='experimental_selection_requires_geometry_review')
