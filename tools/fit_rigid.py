"""Bounded, shared rigid registration against hash-bound source silhouettes.

This is a geometry proposal, not an automatic removal/identity approval.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def source_view_eligible(row, policy, classify):
    if row.get('quality_review', {}).get('accepted') is False:
        return False
    if policy == 'single_reviewed_native_geometry':
        return row.get('quality_review', {}).get('accepted') is True
    if row.get('occlusion') in ['none', None]:
        return True
    return (policy == 'reviewed_mild_holdout' and
            classify(dict(real_view_eligible=True,
                          quality_review=row.get('quality_review', {}))) == 'reviewed_mild')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['plan', 'captures', 'motion', 'masks', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--iterations', type=int, default=80)
    p.add_argument('--downscale', type=int, default=4)
    p.add_argument('--scale-range',type=float,nargs=2,default=[1/1.10,1.10],metavar=('MIN','MAX'))
    p.add_argument('--translation-bounds',type=float,nargs=3,default=[.30,.40,.15])
    p.add_argument('--yaw-bound-deg',type=float,default=10.)
    p.add_argument('--ground-report',type=Path,help='Hash-bound local LiDAR diagnostic for this original plan')
    p.add_argument('--native-pose-only', action='store_true', help='Validate the original native placement without optimizing any geometric parameter')
    p.add_argument('--allow-stable-near-native-ground', action='store_true')
    p.add_argument('--ground-tolerance',type=float,default=.03)
    a = p.parse_args()
    import numpy as np
    import torch
    from asset_cuda_runtime import initialize_asset_cuda
    initialize_asset_cuda()
    from PIL import Image
    from scipy.spatial.transform import Rotation
    from gsplat.rendering import rasterization
    from nerfstudio.model_components.dynamic_actors import DynamicActors
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from source_masks import restore_reference_alpha
    from rigid_evidence import reference_class
    torch.set_num_threads(4)
    device = 'cuda:0'
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    plan = json.loads(a.plan.read_text())
    from rigid_ground_constraint import load_ground_constraint, project_ground_z, bottom_and_z_interval
    ground = load_ground_constraint(a.ground_report,a.plan,a.ground_tolerance, allow_stable_near_native=a.allow_stable_near_native_ground) if a.ground_report else None
    if ground and plan.get('registration'):
        raise ValueError('Ground-constrained fitting must start from the original unfitted plan')
    evidence = json.loads(a.masks.read_text())
    if evidence.get('instance_token',plan['instance_token'])!=plan['instance_token']:
        raise ValueError('Source mask instance differs from insertion identity')
    cache = torch.load(a.captures, map_location='cpu', weights_only=False)
    meta = cache['result']
    actor = next(x for x in meta['actors'] if x['instance_token'] == plan['instance_token'])
    saved = torch.load(meta['checkpoint'], map_location='cpu', weights_only=False)
    dynamic = DynamicActors.__new__(DynamicActors)
    torch.nn.Module.__init__(dynamic)
    for key, value in saved['pipeline'].items():
        if key.startswith('_model.dynamic_actors.'):
            dynamic.register_buffer(key.removeprefix('_model.dynamic_actors.'), value)
    dynamic.n_times, dynamic.n_actors = dynamic.actor_positions.shape[:2]
    dynamic.actor_editing = dict(lateral=0., longitudinal=0., rotation=0., index=-1., height=0.)
    dynamic.eval()
    del saved
    base_scale = plan['uniform_scale']
    height = plan['native_dimensions_wlh'][2]
    base = np.array([[0., -base_scale, 0., 0.], [base_scale, 0., 0., 0.],
                     [0., 0., base_scale, -height / 2], [0., 0., 0., 1.]])
    if 'initial_box_from_asset' in plan:
        base = np.asarray(plan['initial_box_from_asset'], dtype=float)
        if base.shape != (4, 4) or not np.isfinite(base).all():
            raise ValueError('Invalid recorded initial box transform')
        np.testing.assert_allclose(base[:3, :3].T @ base[:3, :3], np.eye(3)*base_scale**2, atol=1e-6)
    motion = json.loads((a.motion / 'manifest.json').read_text())
    if motion['plan_sha256'] != hashlib.sha256(a.plan.read_bytes()).hexdigest():
        raise ValueError('Motion plan mismatch')
    file = Path(motion['rows'][0]['path'])
    if hashlib.sha256(file.read_bytes()).hexdigest() != motion['rows'][0]['sha256']:
        raise ValueError('Asset payload changed')
    with np.load(file) as data:
        means = tensor(data['means'] @ base[:3, :3].T + base[:3, 3])
        scales = tensor(data['scales'] * base_scale)
        opacity = tensor(data['opacities'].reshape(-1))
        quats = tensor(data['quats'])
    colors = torch.ones((len(means), 1), device=device)
    lookup = {str(path): i for i, path in enumerate(cache['images'])}
    views = []
    for row in evidence['views']:
        exposure=cache['rows'][row['sample_data_token']]
        if exposure['channel']!=row['camera'] or Path(exposure['filename']).name!=Path(row['source']).name:
            raise ValueError('Source mask physical camera/exposure mismatch')
        if row.get('source_sha256') and hashlib.sha256(Path(row['source']).read_bytes()).hexdigest()!=row['source_sha256']:
            raise ValueError('Source image changed')
        if not source_view_eligible(row, evidence.get('source_policy'), reference_class):
            continue
        if hashlib.sha256(Path(row['rgba']).read_bytes()).hexdigest() != row['rgba_sha256']:
            raise ValueError('Evidence mask changed')
        index = lookup[row['source']]
        camera = cache['cameras'][index:index + 1]
        t = float(camera.times.item())
        if not actor['timestamps'][0] <= t <= actor['timestamps'][-1]:
            continue
        with torch.no_grad():
            poses, _, ids = dynamic.get_boxes2world(camera.times, flatten=True)
        pose = poses[ids == actor['actor_id']]
        if len(pose) != 1:
            continue
        pose = pose[0].numpy()
        h, w = int(camera.height.item()), int(camera.width.item())
        rgba = Image.open(row['rgba'])
        with Image.open(row['source']) as source_image:
            mask,mask_geometry=restore_reference_alpha(rgba,row['crop_box'],source_image.size,(w,h))
        mask = mask.resize((w // a.downscale, h // a.downscale), Image.Resampling.BOX)
        camera = camera.to(device)
        cv = torch.eye(4, device=device)
        cv[:3] = camera.camera_to_worlds[0]
        cv[:3, 1:3] *= -1
        K = camera.get_intrinsics_matrices().clone() / a.downscale
        K[:, 2, 2] = 1.
        quat = Rotation.from_matrix(pose[:3, :3] @ (base[:3, :3] / base_scale)).as_quat()[[3, 0, 1, 2]]
        views.append(dict(row=row, mask_geometry=mask_geometry, rotation=tensor(pose[:3, :3]), translation=tensor(pose[:3, 3]),
                          quaternion=tensor(quat), viewmat=torch.linalg.inv(cv)[None], K=K,
                          width=w // a.downscale, height=h // a.downscale,
                          mask=tensor(np.asarray(mask, dtype=np.float32) / 255.)))
    single_native = evidence.get('source_policy') in (
        'single_clear_native_geometry', 'single_reviewed_native_geometry')
    if a.native_pose_only and ground is not None:
        raise ValueError('Native-pose-only validation must not include a ground correction')
    if single_native and (len(views) != 1 or (ground is None and not a.native_pose_only)):
        raise ValueError('Single source requires exactly one observation and verified ground constraint')
    if len(views) < 2 and not single_native:
        raise ValueError('Require at least two independently observed, unoccluded source masks')
    if evidence.get('source_policy') == 'reviewed_mild_holdout' and len(views) < 3:
        raise ValueError('Reviewed mild sources require a third independent held-out exposure')
    if len({v['row']['sample_data_token'] for v in views}) != len(views):
        raise ValueError('Repeated physical source exposure')
    # Reserve one observation when possible; all views share the same five parameters.
    training = views[:-1] if len(views) >= 3 else views
    x = torch.nn.Parameter(torch.zeros(5, device=device))
    if not 0<a.scale_range[0]<=1<=a.scale_range[1] or any(v<=0 for v in a.translation_bounds) or a.yaw_bound_deg<=0:
        raise ValueError('Invalid registration bounds')
    bounds = tensor([*a.translation_bounds,np.deg2rad(a.yaw_bound_deg),max(abs(np.log(a.scale_range)))])
    lower=-bounds.clone();upper=bounds.clone()
    lower[4]=float(np.log(a.scale_range[0]));upper[4]=float(np.log(a.scale_range[1]))
    if single_native:
        # A single silhouette must not determine depth, yaw, or metric scale.
        lower[[0,1,3,4]]=0.;upper[[0,1,3,4]]=0.

    if a.native_pose_only:
        lower[:]=0.;upper[:]=0.

    def multiply(q, r):
        w, xyz = q[..., :1], q[..., 1:]
        v, abc = r[..., :1], r[..., 1:]
        xyz, abc = torch.broadcast_tensors(xyz, abc)
        return torch.cat([w * v - (xyz * abc).sum(-1, keepdim=True),
                          w * abc + v * xyz + torch.cross(xyz, abc, dim=-1)], -1)

    def render(view):
        c, s = x[3].cos(), x[3].sin()
        z = x[3] * 0
        R = torch.stack([c, -s, z, s, c, z, z, z, z + 1]).reshape(3, 3)
        local = means * x[4].exp() @ R.T + x[:3]
        world = local @ view['rotation'].T + view['translation']
        yaw = torch.stack([(x[3] / 2).cos(), z, z, (x[3] / 2).sin()])
        q = multiply(multiply(view['quaternion'], yaw), quats)
        _, alpha, _ = rasterization(means=world, quats=q, scales=scales * x[4].exp(),
            opacities=opacity, colors=colors, velocities=torch.zeros_like(world),
            viewmats=view['viewmat'], Ks=view['K'], width=view['width'], height=view['height'],
            packed=False, sh_degree=None, near_plane=.5, render_mode='RGB', rasterize_mode='classic')
        return alpha[0, ..., 0]

    def metrics():
        result = []
        with torch.no_grad():
            for i, view in enumerate(views):
                pred = render(view)
                gt = view['mask']
                iou = float(((pred > .5) & (gt > .5)).sum() / ((pred > .5) | (gt > .5)).sum().clamp_min(1))
                result.append(dict(sample_data_token=view['row']['sample_data_token'], camera=view['row']['camera'],
                                   held_out=i >= len(training), silhouette_iou=iou,mask_geometry=view['mask_geometry'],
                                   occlusion=view['row'].get('occlusion')))
        return result

    before = metrics()
    def constrain_ground():
        if ground:
            x[2] = project_ground_z(x.detach().cpu().tolist(), base[:3,3], ground, lower[2], upper[2])
    with torch.no_grad():
        constrain_ground()
    optimizer = torch.optim.Adam([x], lr=.01)
    for step in range(0 if a.native_pose_only else a.iterations):
        optimizer.zero_grad()
        total = 0.
        for view in training:
            pred = render(view)
            gt = view['mask']
            loss = 1 - (2 * (pred * gt).sum() + 1) / (pred.square().sum() + gt.square().sum() + 1)
            (loss / len(training)).backward()
            total += float(loss.detach()) / len(training)
        (.002 * (x / bounds).square().mean()).backward()
        optimizer.step()
        with torch.no_grad():
            x.clamp_(lower, upper)
            constrain_ground()
        if step % 20 == 0:
            print(json.dumps(dict(step=step, loss=total, parameters=x.detach().cpu().tolist())), flush=True)
    after = metrics()
    values = x.detach().cpu().numpy()
    correction = np.eye(4)
    correction[:3, :3] = Rotation.from_euler('z', values[3]).as_matrix() * np.exp(values[4])
    correction[:3, 3] = values[:3]
    for row in plan['rows']:
        row['world_from_native'] = (np.asarray(row['world_from_native']) @ np.linalg.inv(base) @ correction @ base).tolist()
    plan['registration'] = dict(parameters=values.tolist(), box_correction=correction.tolist(),
        parameter_bounds=dict(lower=lower.cpu().tolist(),upper=upper.cpu().tolist()),
        source_mask_manifest_sha256=hashlib.sha256(a.masks.read_bytes()).hexdigest(), before=before, after=after,
        held_out_observations=len(views) - len(training), quality_approved=False,
        fixed_native_xy_yaw_scale=single_native or a.native_pose_only,
        native_pose_only=a.native_pose_only, ground_status='unverified_preserved_native_pose' if a.native_pose_only else 'constrained' if ground else 'unconstrained',
        source_policy=evidence.get('source_policy','clear'), minimum_source_iou=evidence.get('minimum_source_iou',.75),
        policy='Shared bounded 3D correction; alpha-only source evidence; no target-blur objective')
    if ground:
        ground['nominal_bottom_gap_before_m']=bottom_and_z_interval([0.]*5,base[:3,3],ground)[0]
        ground['nominal_bottom_gap_after_m']=bottom_and_z_interval(values,base[:3,3],ground)[0]
        ground['policy']='Projected z constraint on canonical nominal bottom; shared across exposures, no per-camera shift'
        plan['registration']['ground_constraint']=ground
    a.output.mkdir(parents=True, exist_ok=True)
    output_plan = a.output / 'plan.json'
    output_plan.write_text(json.dumps(plan, indent=2) + '\n')
    out_motion = a.output / 'motion'
    out_motion.mkdir(exist_ok=True)
    motion['plan_sha256'] = hashlib.sha256(output_plan.read_bytes()).hexdigest()
    (out_motion / 'manifest.json').write_text(json.dumps(motion, indent=2) + '\n')
    print(json.dumps(plan['registration'], indent=2), flush=True)


if __name__ == '__main__':
    main()
