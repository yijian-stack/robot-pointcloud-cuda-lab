"""Pure PyTorch reference implementation for BEV statistics."""

from __future__ import annotations

import torch


def bev_stats_reference(
    points: torch.Tensor,
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("points must have shape [N, 3] or [N, >=3]")

    device = points.device
    dtype = torch.float32
    flat_size = height * width
    count = torch.zeros(flat_size, device=device, dtype=torch.int32)
    sum_height = torch.zeros(flat_size, device=device, dtype=dtype)
    sum_sq_height = torch.zeros(flat_size, device=device, dtype=dtype)
    max_height = torch.full((flat_size,), float("-inf"), device=device, dtype=dtype)

    xyz = points[:, :3].to(dtype=dtype)
    x = xyz[:, 0]
    y = xyz[:, 1]
    z = xyz[:, 2]

    cell_size_x = (x_max - x_min) / width
    cell_size_y = (y_max - y_min) / height
    cols = torch.floor((x - x_min) / cell_size_x).to(torch.long)
    rows = torch.floor((y - y_min) / cell_size_y).to(torch.long)
    mask = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)

    if not torch.any(mask):
        zero_map = torch.zeros((height, width), device=device, dtype=dtype)
        zero_count = torch.zeros((height, width), device=device, dtype=torch.int32)
        return zero_map, zero_count, zero_map.clone(), zero_map.clone()

    rows = rows[mask]
    cols = cols[mask]
    z = z[mask]
    flat_idx = rows * width + cols
    count = torch.bincount(flat_idx, minlength=flat_size).to(torch.int32)
    sum_height.scatter_add_(0, flat_idx, z)
    sum_sq_height.scatter_add_(0, flat_idx, z * z)
    max_height.scatter_reduce_(0, flat_idx, z, reduce="amax", include_self=True)
    max_height = torch.where(count > 0, max_height, torch.zeros_like(max_height))

    return (
        max_height.reshape(height, width),
        count.reshape(height, width),
        sum_height.reshape(height, width),
        sum_sq_height.reshape(height, width),
    )
