"""Propose a consistent 3D point subset; geometry review is still required.

Retain every Gaussian connected to the largest component at ANY tested action
time. This protects temporarily separated limbs better than per-frame deletion.
The proposal is bound to exact plans, original runtime hashes, and point IDs.
It does not prove that detached geometry is unwanted (e.g. a carried object).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plans',type=Path,nargs='+',required=True)
    p.add_argument('--runtime-source',type=Path,required=True)
    p.add_argument('--radius',type=float,default=.02,help='Connectivity radius in asset-native coordinates')
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    import numpy as np
    import torch
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if not np.isfinite(a.radius) or a.radius<=0:raise ValueError('Invalid connectivity radius')
    if (a.output/'selection.json').exists():raise ValueError('Use a new proposal output directory')
    plans=[json.loads(path.read_text()) for path in a.plans]
    package=Path(plans[0]['asset'])
    manifest=json.loads((package/'manifest.json').read_text())
    identity=manifest['provenance']['selection']['instance_token']
    if any(Path(plan['asset']).resolve()!=package.resolve() or plan['instance_token']!=identity for plan in plans):
        raise ValueError('Mixed asset or physical instance')
    for name,expected in manifest['source_hashes'].items():
        if hashlib.sha256((package/'runtime'/name).read_bytes()).hexdigest()!=expected:raise ValueError('Changed runtime source')
    frames=sorted({float(row['asset_frame']) for plan in plans for row in plan['rows']})
    if not frames or not 0<=frames[0]<=frames[-1]<=manifest['frame_count']-1:raise ValueError('Unsupported action time')
    # Include intervening native slots, in addition to every planned real exposure.
    frames=sorted(set(frames)|set(map(float,range(int(np.ceil(frames[0])),int(np.floor(frames[-1]))+1))))
    torch.set_num_threads(4)
    sys.path.insert(0,str(a.runtime_source))
    from human_runtime import load_asset
    from utils.general_utils import quaternion_to_matrix
    model,deform,_,_=load_asset(package/'runtime')
    count=len(model.get_xyz);keep=np.zeros(count,dtype=bool);evidence=[];started=time.time()
    a.output.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        for frame in frames:
            clock=model.get_xyz.new_full((count,1),frame/(manifest['frame_count']-1))
            warp=deform.step(model.get_xyz.detach(),clock)
            xyz=((quaternion_to_matrix(warp['d_xyz'][...,:4])@model.get_xyz[...,None]).squeeze(-1)+warp['d_xyz'][...,4:]).cpu().numpy()
            if not np.isfinite(xyz).all():raise ValueError('Nonfinite deformed geometry')
            edges=cKDTree(xyz).query_pairs(a.radius,output_type='ndarray')
            graph=coo_matrix((np.ones(len(edges),dtype=np.uint8),(edges[:,0],edges[:,1])),shape=(count,count)).tocsr()
            _,labels=connected_components(graph,directed=False)
            sizes=np.bincount(labels);keep|=labels==sizes.argmax()
            evidence.append(dict(asset_frame=frame,largest_component=int(sizes.max()),union_retained=int(keep.sum()),components=len(sizes)))
            print(json.dumps(dict(checked=len(evidence),total=len(frames),retained=int(keep.sum()))),flush=True)
            del graph,edges
    ids=np.flatnonzero(keep);file=a.output/'kept_ids.npy';np.save(file,ids)
    result=dict(status='proposal_requires_geometry_review',instance_token=identity,asset=str(package.resolve()),
        runtime_source_hashes=manifest['source_hashes'],plan_sha256s=[hashlib.sha256(path.read_bytes()).hexdigest() for path in a.plans],
        evaluated_frames=frames,original_gaussians=count,retained_gaussians=len(ids),removed_gaussians=count-len(ids),
        indices_file=file.name,indices_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),radius_native=a.radius,
        rule='Union of largest 3D components at all planned exposure times and intervening native slots',
        limitation='Connectivity does not prove semantic body membership; verify accessories and all visible views before adoption.',
        seconds=time.time()-started,evidence=evidence)
    (a.output/'selection.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['evidence','evaluated_frames','plan_sha256s']},indent=2),flush=True)


if __name__=='__main__':main()
