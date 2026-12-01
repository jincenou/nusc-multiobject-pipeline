"""Isolated Grid4D worker; export continuous native geometry and complete SH."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--runtime-source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--native-metadata', type=Path)
    p.add_argument('--point-selection',type=Path,help='Explicit geometry-review experiment; exact plans and runtime must match')
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    if 'baked_human_binding' in plan:
        if a.native_metadata or a.point_selection:
            raise ValueError('Legacy Grid4D diagnostics cannot be applied to baked human runtime')
        from baked_human_runtime import export
        export(a.plan,a.output,Path(plan['runtime_hasim']))
        return
    import numpy as np
    import torch
    from scipy.spatial.transform import Rotation
    torch.set_num_threads(4)
    sys.path.insert(0,str(a.runtime_source))
    from human_runtime import load_asset,camera
    from utils.general_utils import quaternion_to_matrix
    plan = json.loads(a.plan.read_text())
    package = Path(plan['asset'])
    manifest = json.loads((package/'manifest.json').read_text())
    if manifest['provenance']['selection']['instance_token'] != plan['instance_token']:
        raise ValueError('Asset identity mismatch')
    for name, expected in manifest['source_hashes'].items():
        if hashlib.sha256((package/'runtime'/name).read_bytes()).hexdigest() != expected:
            raise ValueError('Changed runtime source: '+name)
    model,deform,pipe,_ = load_asset(package/'runtime')
    ids=None;selection=None
    if a.point_selection:
        if a.native_metadata:raise ValueError('Native parity reference requires the unfiltered producer geometry')
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from human_selection import load_selection
        ids,selection=load_selection(a.point_selection,a.plan,manifest,len(model.get_xyz))
    native_meta=json.loads(a.native_metadata.read_text()) if a.native_metadata else None
    if pipe.compute_cov3D_python or pipe.convert_SHs_python:
        raise ValueError('This export implements the recorded native GPU covariance/SH route only')
    a.output.mkdir(parents=True,exist_ok=True)
    rows=[]
    with torch.inference_mode():
        for row in plan['rows']:
            frame = row['asset_frame']
            if not 0 <= frame <= manifest['frame_count']-1:
                raise ValueError('Cannot extrapolate motion')
            time = model.get_xyz.new_full((len(model.get_xyz),1),frame/(manifest['frame_count']-1))
            warp = deform.step(model.get_xyz.detach(), time)
            xyz = (quaternion_to_matrix(warp['d_xyz'][...,:4]) @ model.get_xyz[...,None]).squeeze(-1) + warp['d_xyz'][...,4:]
            raw_quats = model.get_rotation + warp['d_rotation']
            signed_scales = model.get_scaling + warp['d_scaling']
            # Producer CUDA does NOT normalize deformed quaternions. Preserve
            # its actual covariance via eigendecomposition, not q normalization.
            w,x,y,z = raw_quats.double().unbind(-1)
            rotation = torch.stack((1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),dim=-1).reshape(-1,3,3)
            factor = rotation*signed_scales.double()[:,None,:]
            covariance = factor@factor.transpose(1,2)
            # Producer scales can cross zero at fractional times. SVD of the
            # factor preserves PSD covariance without negative roundoff eigenvalues.
            if not torch.isfinite(xyz).all() or not torch.isfinite(factor).all():
                raise ValueError('Invalid native Gaussian geometry')
            vectors,singular,_ = torch.linalg.svd(factor,full_matrices=False)
            if not torch.isfinite(singular).all():raise ValueError('Nonfinite covariance decomposition')
            vectors[:,:,0]*=torch.linalg.det(vectors)[:,None].sign()
            floored_axes=int((singular<1e-15).sum())
            scales=singular.clamp_min(1e-15).float()
            quats_np=Rotation.from_matrix(vectors.cpu().numpy()).as_quat()[:,[3,0,1,2]].astype(np.float32)
            reconstructed = (vectors*scales.double().square()[:,None,:])@vectors.transpose(1,2)
            relative=float(((covariance-reconstructed).abs().amax((1,2))/covariance.abs().amax((1,2)).clamp_min(1e-20)).max())
            if relative>1e-5:
                raise ValueError('Covariance conversion changed producer geometry')
            file = a.output / (row['camera']+'.npz')
            payload=dict(means=xyz.cpu().numpy(),quats=quats_np,scales=scales.cpu().numpy(),
                         opacities=model.get_opacity.cpu().numpy(),sh=model.get_features.cpu().numpy())
            if ids is not None:payload={key:value[ids] for key,value in payload.items()}
            np.savez(file,**payload,world_from_native=np.array(row['world_from_native']))
            rows.append(dict(camera=row['camera'],timestamp_us=row['timestamp_us'],asset_frame=frame,
                             path=str(file.resolve()),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),gaussians=len(payload['means']),
                             signed_scale_components=int((signed_scales<0).sum()),covariance_relative_max=relative,
                             numerically_degenerate_axes=floored_axes,
                             raw_quaternion_norm_range=[float(raw_quats.norm(dim=-1).min()),float(raw_quats.norm(dim=-1).max())],
                             covariance_conversion='Producer unnormalized quaternion polynomial, signed scale factor SVD; scale floor 1e-15',
                             sh_degree=model.active_sh_degree))
            if native_meta and row['camera']==manifest['provenance']['selection']['camera']:
                from gaussian_renderer import render
                from PIL import Image
                cv=np.eye(4);cv[:3]=np.array(row['model_camera_to_world'])[0];cv[:3,1:3]*=-1
                world_camera=np.linalg.inv(native_meta['train_from_world'])@cv
                source_from_native=np.linalg.inv(world_camera)@np.array(row['world_from_native'])
                unit_scale=np.cbrt(np.linalg.det(source_from_native[:3,:3]))
                native_camera=np.linalg.inv(source_from_native);native_camera[:3,:3]*=unit_scale
                reference_K=np.array(row['K'][0],dtype=float)
                # Inria evaluates integer pixel coordinates; gsplat evaluates
                # x+.5,y+.5. Convert only this reference camera convention.
                reference_K[:2,2]-=.5
                spec=dict(width=row['width'],height=row['height'],frame_count=manifest['frame_count'],
                    time_denominator=manifest['frame_count']-1,cameras=[dict(view=0,K=reference_K.tolist(),camtoworld=native_camera.tolist())])
                cam=camera(spec,0,frame)
                kwargs=dict(viewpoint_camera=cam,pc=model,pipe=pipe,bg_color=torch.zeros(3,device='cuda'),
                    d_xyz=warp['d_xyz'],d_rotation=warp['d_rotation'],d_scaling=warp['d_scaling'])
                reference=render(**kwargs)['render'].permute(1,2,0).cpu().numpy()
                alpha=render(**kwargs,override_color=torch.ones_like(model.get_xyz))['render'][0].cpu().numpy()
                np.savez(a.output/'producer_reference.npz',rgb=reference,alpha=alpha)
                Image.fromarray(np.uint8(np.clip(reference*255+.5,0,255))).save(a.output/'producer_reference.png')
            print(rows[-1]['camera'],frame,len(xyz),flush=True)
    (a.output/'manifest.json').write_text(json.dumps(dict(plan_sha256=hashlib.sha256(a.plan.read_bytes()).hexdigest(),
        runtime_source_hashes=manifest['source_hashes'],point_selection=selection,rows=rows),indent=2)+'\n')


if __name__ == '__main__':
    main()
