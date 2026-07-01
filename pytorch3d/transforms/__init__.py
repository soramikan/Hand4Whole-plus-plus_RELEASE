from __future__ import annotations

import torch


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle rotations to rotation matrices.

    Supports tensors shaped ``(..., 3)`` and returns ``(..., 3, 3)``.
    """
    original_shape = axis_angle.shape
    if original_shape[-1] != 3:
        raise ValueError("axis_angle_to_matrix expects the last dimension to be 3.")

    vector = axis_angle.reshape(-1, 3)
    dtype = vector.dtype
    device = vector.device
    angle = torch.linalg.norm(vector, dim=1, keepdim=True)
    axis = vector / angle.clamp_min(torch.finfo(dtype).eps)
    x, y, z = axis.unbind(dim=1)

    zeros = torch.zeros_like(x)
    k = torch.stack(
        (
            zeros,
            -z,
            y,
            z,
            zeros,
            -x,
            -y,
            x,
            zeros,
        ),
        dim=1,
    ).reshape(-1, 3, 3)
    eye = torch.eye(3, dtype=dtype, device=device).expand(vector.shape[0], 3, 3)
    sin = torch.sin(angle).reshape(-1, 1, 1)
    cos = torch.cos(angle).reshape(-1, 1, 1)
    matrix = eye + sin * k + (1.0 - cos) * torch.bmm(k, k)
    return matrix.reshape(*original_shape[:-1], 3, 3)


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to axis-angle rotations.

    Supports tensors shaped ``(..., 3, 3)`` and returns ``(..., 3)``.
    """
    original_shape = matrix.shape
    if original_shape[-2:] != (3, 3):
        raise ValueError("matrix_to_axis_angle expects the last dimensions to be 3x3.")

    rot = matrix.reshape(-1, 3, 3)
    dtype = rot.dtype
    trace = rot[:, 0, 0] + rot[:, 1, 1] + rot[:, 2, 2]
    cos_angle = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0)
    angle = torch.acos(cos_angle)

    skew_vector = torch.stack(
        (
            rot[:, 2, 1] - rot[:, 1, 2],
            rot[:, 0, 2] - rot[:, 2, 0],
            rot[:, 1, 0] - rot[:, 0, 1],
        ),
        dim=1,
    )
    sin_angle = torch.sin(angle)
    safe_denominator = (2.0 * sin_angle).clamp_min(torch.finfo(dtype).eps)
    axis = skew_vector / safe_denominator[:, None]
    axis_angle = axis * angle[:, None]

    small = angle < 1e-6
    if torch.any(small):
        axis_angle = axis_angle.clone()
        axis_angle[small] = 0.5 * skew_vector[small]

    near_pi = (~small) & (sin_angle.abs() < 1e-4)
    if torch.any(near_pi):
        axis_angle = axis_angle.clone()
        near_pi_rot = rot[near_pi]
        near_pi_angle = angle[near_pi]
        axis_pi = torch.sqrt(torch.clamp(torch.diagonal(near_pi_rot, dim1=1, dim2=2) + 1.0, min=0.0) * 0.5)
        axis_pi[:, 0] = torch.copysign(axis_pi[:, 0], near_pi_rot[:, 2, 1] - near_pi_rot[:, 1, 2])
        axis_pi[:, 1] = torch.copysign(axis_pi[:, 1], near_pi_rot[:, 0, 2] - near_pi_rot[:, 2, 0])
        axis_pi[:, 2] = torch.copysign(axis_pi[:, 2], near_pi_rot[:, 1, 0] - near_pi_rot[:, 0, 1])
        axis_pi = axis_pi / torch.linalg.norm(axis_pi, dim=1, keepdim=True).clamp_min(torch.finfo(dtype).eps)
        axis_angle[near_pi] = axis_pi * near_pi_angle[:, None]

    return axis_angle.reshape(*original_shape[:-2], 3)

