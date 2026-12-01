"""GPU regression for per-object transmittance, native occlusion and input order."""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hasim', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    from asset_cuda_runtime import initialize_asset_cuda
    initialize_asset_cuda()
    from probe_native import hasim_modules
    hasim_modules(a.hasim)
    import torch
    from gsplat.rendering import rasterization
    from hasim.reconstruction.splatad import projected
    tensor = lambda value: torch.tensor(value, device='cuda:0', dtype=torch.float32)
    K = tensor([[[30., 0., 16.], [0., 30., 16.], [0., 0., 1.]]])

    def render(depths, opacity):
        means = tensor([[0., 0., z] for z in depths])
        return rasterization(means=means, velocities=torch.zeros_like(means),
            quats=tensor([[1., 0., 0., 0.]]*len(depths)),
            scales=tensor([[.2, .2, .2]]*len(depths)), opacities=tensor(opacity),
            colors=tensor([[1.]]*len(depths)), viewmats=torch.eye(4, device='cuda:0')[None],
            Ks=K, width=32, height=32, packed=False, sh_degree=None,
            near_plane=.5, tile_size=16, render_mode='RGB', rasterize_mode='classic')

    _, native_alpha, native_info = render([2.], [.5])
    native = projected.capture_projection(native_info, scene_scale=1.)
    native.pop('selection')
    _, alpha_near, _ = render([1.5], [.8])
    _, alpha_far, _ = render([3.], [.6])
    _, _, joint_info = render([1.5, 3.], [.8, .6])
    features = tensor([[1., 0.], [0., 1.]])
    result, joint_alpha = projected.rasterize_projected_assets(native, joint_info, features)
    expected_near = alpha_near
    expected_far = alpha_far * (1-alpha_near) * (1-native_alpha)
    # Central pixels avoid the rasterizer's low-alpha support cutoff at distant tails.
    center = (slice(None), slice(12, 20), slice(12, 20), slice(None))
    torch.testing.assert_close(result[..., :1][center], expected_near[center], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(result[..., 1:2][center], expected_far[center], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(result[..., :2].sum(-1, keepdim=True), joint_alpha, atol=2e-5, rtol=2e-5)
    _, _, reversed_info = render([3., 1.5], [.6, .8])
    reversed_result, reversed_alpha = projected.rasterize_projected_assets(native, reversed_info, features.flip(0))
    torch.testing.assert_close(result, reversed_result, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(joint_alpha, reversed_alpha, atol=1e-5, rtol=1e-5)
    report = dict(status='passed', cases=['near object in front of native',
        'far object behind both near object and native', 'per-instance alpha sums to joint alpha',
        'reversed insertion order preserves object contributions'],
        center_near=float(result[0,16,16,0]), center_far=float(result[0,16,16,1]),
        scope='Controlled overlapping Gaussian opacity regression; not a real multi-object quality approval')
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
