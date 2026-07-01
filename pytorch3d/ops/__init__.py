from __future__ import annotations

from collections import namedtuple

import torch


SimilarityTransform = namedtuple("SimilarityTransform", ("R", "T", "s"))


def corresponding_points_alignment(
    X: torch.Tensor,
    Y: torch.Tensor,
    weights: torch.Tensor | None = None,
    estimate_scale: bool = False,
    allow_reflection: bool = False,
    eps: float = 1e-9,
) -> SimilarityTransform:
    """Align point set ``X`` to ``Y`` with a Kabsch rigid transform.

    The returned fields mirror the PyTorch3D API subset used by Hand4Whole++:
    ``X @ R * s + T`` aligns with ``Y``.
    """
    if X.ndim != 3 or Y.ndim != 3 or X.shape != Y.shape or X.shape[-1] != 3:
        raise ValueError("corresponding_points_alignment expects X and Y shaped (N, P, 3).")

    if weights is not None:
        if weights.ndim == 2:
            weights = weights[..., None]
        weight_sum = weights.sum(dim=1, keepdim=True).clamp_min(eps)
        x_mean = (X * weights).sum(dim=1, keepdim=True) / weight_sum
        y_mean = (Y * weights).sum(dim=1, keepdim=True) / weight_sum
        x_centered = (X - x_mean) * weights
        y_centered = Y - y_mean
    else:
        x_mean = X.mean(dim=1, keepdim=True)
        y_mean = Y.mean(dim=1, keepdim=True)
        x_centered = X - x_mean
        y_centered = Y - y_mean

    covariance = torch.bmm(x_centered.transpose(1, 2), y_centered)
    U, singular_values, Vh = torch.linalg.svd(covariance)
    R = torch.bmm(U, Vh)

    if not allow_reflection:
        reflected = torch.det(R) < 0
        if torch.any(reflected):
            U = U.clone()
            U[reflected, :, -1] *= -1
            R = torch.bmm(U, Vh)

    if estimate_scale:
        denom = (x_centered * x_centered).sum(dim=(1, 2)).clamp_min(eps)
        scale = singular_values.sum(dim=1) / denom
    else:
        scale = torch.ones(X.shape[0], dtype=X.dtype, device=X.device)

    T = y_mean[:, 0, :] - scale[:, None] * torch.bmm(x_mean, R)[:, 0, :]
    return SimilarityTransform(R=R, T=T, s=scale)

