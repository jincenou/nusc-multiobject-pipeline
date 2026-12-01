"""Native SplatAD inference, loaded once per scene from trusted local training state.

Initialization follows HaSim's inference-only adapter; all forward operations are
the installed SplatAD implementation. No learned feature to RGB substitution.
"""
from contextlib import contextmanager
from types import SimpleNamespace


def load_model(state, config, step, device):
    import torch
    from nerfstudio.field_components.mlp import MLP
    from nerfstudio.model_components.dynamic_actors import DynamicActors
    from nerfstudio.models.splatad import RGBDecoderCNN, SplatADModel
    if config.use_camopt_in_eval:
        raise ValueError('Camera-optimized checkpoints need a separate exact capture adapter')
    model = SplatADModel.__new__(SplatADModel)
    torch.nn.Module.__init__(model)
    model.config = config
    model.device_indicator_param = torch.nn.Parameter(torch.empty(0), requires_grad=False)
    model.gauss_params = torch.nn.ParameterDict({
        k.removeprefix('gauss_params.'): torch.nn.Parameter(v, requires_grad=False)
        for k, v in state.items() if k.startswith('gauss_params.')})
    actors = DynamicActors.__new__(DynamicActors)
    torch.nn.Module.__init__(actors)
    for k, v in state.items():
        if k.startswith('dynamic_actors.'):
            actors.register_buffer(k.removeprefix('dynamic_actors.'), v)
    actors.n_times, actors.n_actors = actors.actor_positions.shape[:2]
    actors.actor_editing = dict(lateral=0., longitudinal=0., rotation=0., index=-1., height=0.)
    model.dynamic_actors = actors
    model.rgb_decoder = RGBDecoderCNN(config.feature_dim + config.appearance_dim + 3,
        hidden_dim=config.rgb_decoder_hidden_dim, kernel_size=config.rgb_decoder_kernel_size,
        num_hidden_blocks=config.rgb_decoder_num_hidden_blocks)
    # Some historical runs silently fell back from tcnn to torch at training
    # time. Restore the architecture actually saved, retaining strict loading.
    lidar_implementation = 'torch' if any(k.startswith('lidar_decoder.layers.') for k in state) else config.implementation
    model.lidar_decoder = MLP(in_dim=config.feature_dim + config.appearance_dim + 3,
        layer_width=32, out_dim=2, num_layers=3, implementation=lidar_implementation, out_activation=None)
    model.appearance_embedding = torch.nn.Embedding(*state['appearance_embedding.weight'].shape)
    count = state.get('camera_velocity_optimizer.linear_velocity_adjustment', torch.empty(1, 3)).shape[0]
    model.camera_velocity_optimizer = config.camera_velocity_optimizer.setup(
        num_cameras=count, num_unique_cameras=model.appearance_embedding.num_embeddings, device='cpu')
    for name in ['rgb_decoder', 'lidar_decoder', 'appearance_embedding', 'camera_velocity_optimizer']:
        prefix = name + '.'
        getattr(model, name).load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}, strict=True)
    model.background_color = torch.tensor([.1490, .1647, .2157])
    model.rs_editing = dict(rs_time=0., lin_vel_x=0., lin_vel_y=0., lin_vel_z=0., ang_vel_x=0., ang_vel_y=0., ang_vel_z=0.)
    model.fallback_sensor_idx = SimpleNamespace(value=0)
    model.last_size = (1, 1)
    model.step = int(step)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


@contextmanager
def remove_actors(model, actor_ids, *, diagnostic_static_mask=None):
    """Restore original tensors even after a failed render; target stays immutable."""
    import torch
    actor_ids = sorted(set(actor_ids))
    if not actor_ids or any(i < 0 or i >= model.dynamic_actors.n_actors for i in actor_ids):
        raise ValueError('Require nonempty valid native actor IDs')
    original = model.gauss_params
    ids = original['id'].reshape(-1)
    remove = torch.zeros_like(ids, dtype=torch.bool)
    for i in actor_ids:
        if not (ids == i).any():
            raise ValueError(f'Actor {i} owns no Gaussians')
        remove |= ids == i
    if diagnostic_static_mask is not None:
        if diagnostic_static_mask.dtype != torch.bool or diagnostic_static_mask.shape != ids.shape:
            raise ValueError('Invalid diagnostic static mask')
        if (diagnostic_static_mask & (ids < model.dynamic_actors.n_actors)).any():
            raise ValueError('Diagnostic mask must not delete other actors')
        remove |= diagnostic_static_mask
    if remove.all():
        raise ValueError('Cannot remove entire scene')
    if any(v.shape[0] != len(ids) for v in original.values()):
        raise ValueError('Unexpected Gaussian parameter layout')
    try:
        model.gauss_params = torch.nn.ParameterDict({k:torch.nn.Parameter(v.detach()[~remove], requires_grad=False) for k,v in original.items()})
        yield dict(removed=int(remove.sum()), remaining=int((~remove).sum()), actor_ids=actor_ids)
    finally:
        model.gauss_params = original


def capture_cameras(recovered):
    """Recover original parser cameras, including crop, timing and velocities."""
    import numpy as np
    parser = recovered['parser']
    cameras, images = parser._get_cameras()
    lidars, files = parser._get_lidars()
    cameras, images, lidars, files, _ = parser._filter_based_on_time(cameras, images, lidars, files, [])
    lidars.lidar_to_worlds = lidars.lidar_to_worlds.float()
    offset = parser._adjust_times(cameras, lidars, [], [])
    transform = parser._adjust_poses(cameras, lidars, [])
    if offset != recovered['time_offset'] or not np.allclose(transform.numpy(), recovered['train_from_world'][:3], atol=1e-6):
        raise ValueError('Capture coordinate system differs from checkpoint recovery')
    parser._add_sensor_velocities(cameras, lidars)
    return cameras, images
