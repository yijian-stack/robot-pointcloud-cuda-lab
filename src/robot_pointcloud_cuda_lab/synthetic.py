"""Synthetic pointcloud generators for demos and benchmarks."""

from __future__ import annotations

import torch


def generate_pile_cloud(
    num_points: int,
    *,
    seed: int = 7,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)

    xy = 4.6 * (torch.rand((num_points, 2), generator=generator) - 0.5)
    bump_a = torch.tensor([0.75, -0.55], dtype=torch.float32)
    bump_b = torch.tensor([-0.65, 0.6], dtype=torch.float32)
    radius_a = torch.sum((xy - bump_a) ** 2, dim=1)
    radius_b = torch.sum((xy - bump_b) ** 2, dim=1)
    z = (
        1.55 * torch.exp(-radius_a / 0.95)
        + 0.85 * torch.exp(-radius_b / 1.35)
        + 0.12 * torch.rand(num_points, generator=generator)
    )
    points = torch.column_stack((xy, z)).to(torch.float32)
    return points.to(device)
