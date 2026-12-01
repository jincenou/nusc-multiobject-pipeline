"""Project a shared physical 3D box into each actual camera exposure.

This bounds image-space native edits; it does not establish Gaussian ownership
or repair original-object leakage inside the projected volume.
"""


def box_envelope(K,camera_to_world_cv,box_to_world,dimensions,width,height,
                 padding_m=.25,halo_pixels=8,feather_pixels=4,near=.5):
    import torch
    import torch.nn.functional as F
    if padding_m<0 or halo_pixels<0 or feather_pixels<0 or near<=0:raise ValueError('Invalid envelope extent')
    if (dimensions<=0).any() or not all(torch.isfinite(v).all() for v in [K,camera_to_world_cv,box_to_world,dimensions]):
        raise ValueError('Invalid physical box/camera geometry')
    device=K.device;dtype=K.dtype
    y,x=torch.meshgrid(torch.arange(height,device=device,dtype=dtype)+.5,torch.arange(width,device=device,dtype=dtype)+.5,indexing='ij')
    rays=torch.stack([x,y,torch.ones_like(x)],-1)@torch.linalg.inv(K).T
    directions=rays@camera_to_world_cv[:3,:3].T@box_to_world[:3,:3]
    origin=(camera_to_world_cv[:3,3]-box_to_world[:3,3])@box_to_world[:3,:3]
    parallel=directions.abs()<1e-8
    denominator=torch.where(parallel,torch.ones_like(directions),directions)
    def intersects(bounds):
        a=(-bounds-origin)/denominator;b=(bounds-origin)/denominator
        lower=torch.minimum(a,b);upper=torch.maximum(a,b)
        lower=torch.where(parallel,torch.full_like(lower,-torch.inf),lower)
        upper=torch.where(parallel,torch.full_like(upper,torch.inf),upper)
        valid_parallel=(~parallel|((origin>=-bounds)&(origin<=bounds))).all(-1)
        return valid_parallel&(upper.amin(-1)>=lower.amax(-1).clamp_min(near))
    core=intersects(dimensions/2)
    # Padding must not create an edit in a camera that cannot see the original
    # physical box. Inserted geometry is still independently rasterized.
    if not core.any():return core.to(dtype)
    mask=intersects(dimensions/2+padding_m).to(dtype)
    if halo_pixels:mask=F.max_pool2d(mask[None,None],2*halo_pixels+1,stride=1,padding=halo_pixels)[0,0]
    if feather_pixels:mask=F.avg_pool2d(mask[None,None],2*feather_pixels+1,stride=1,padding=feather_pixels,count_include_pad=False)[0,0]
    return mask
