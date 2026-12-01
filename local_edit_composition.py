"""Blend local CNN edits without perturbing an unchanged reference background."""


def blend_edit_background(reference, removed, envelope):
    import torch
    weight = envelope[..., None]
    # r*w + r*(1-w) can round away from r even when no actor contributes.
    # Blend the actual difference and preserve both exact endpoint images.
    blended = reference + weight * (removed - reference)
    return torch.where(weight == 0, reference,
                       torch.where(weight == 1, removed, blended))
