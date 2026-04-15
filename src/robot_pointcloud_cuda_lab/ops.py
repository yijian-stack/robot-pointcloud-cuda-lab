"""High-level API for pointcloud BEV statistics."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .extension import extension_available, load_extension
from .reference import bev_stats_reference


@dataclass(frozen=True)
class GridSpec:
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    height: int
    width: int

    @property
    def cell_size_x(self) -> float:
        return (self.x_max - self.x_min) / self.width

    @property
    def cell_size_y(self) -> float:
        return (self.y_max - self.y_min) / self.height

    @property
    def cell_area(self) -> float:
        return self.cell_size_x * self.cell_size_y


@dataclass(frozen=True)
class BevStats:
    grid: GridSpec
    max_height: torch.Tensor
    count: torch.Tensor
    sum_height: torch.Tensor
    sum_sq_height: torch.Tensor

    @property
    def mean_height(self) -> torch.Tensor:
        count_float = self.count.to(torch.float32)
        return torch.where(
            self.count > 0,
            self.sum_height / torch.clamp(count_float, min=1.0),
            torch.zeros_like(self.sum_height),
        )

    @property
    def height_variance(self) -> torch.Tensor:
        mean_height = self.mean_height
        count_float = self.count.to(torch.float32)
        raw_variance = self.sum_sq_height / torch.clamp(count_float, min=1.0) - mean_height * mean_height
        return torch.where(self.count > 0, torch.clamp(raw_variance, min=0.0), torch.zeros_like(raw_variance))

    @property
    def height_std(self) -> torch.Tensor:
        return torch.sqrt(self.height_variance)

    @property
    def density(self) -> torch.Tensor:
        return self.count.to(torch.float32) / self.grid.cell_area


def _normalize(values: torch.Tensor) -> torch.Tensor:
    valid_values = values[torch.isfinite(values)]
    if valid_values.numel() == 0:
        return torch.zeros_like(values)
    max_value = valid_values.max()
    min_value = valid_values.min()
    if torch.isclose(max_value, min_value):
        return torch.ones_like(values)
    return (values - min_value) / (max_value - min_value)


def bev_stats(points: torch.Tensor, grid: GridSpec, *, use_extension: bool = True) -> BevStats:
    points = points[:, :3].contiguous().to(dtype=torch.float32)
    if points.is_cuda and use_extension and extension_available():
        extension = load_extension()
        max_height, count, sum_height, sum_sq_height = extension.bev_stats(
            points,
            grid.x_min,
            grid.x_max,
            grid.y_min,
            grid.y_max,
            grid.height,
            grid.width,
        )
    else:
        max_height, count, sum_height, sum_sq_height = bev_stats_reference(
            points,
            x_min=grid.x_min,
            x_max=grid.x_max,
            y_min=grid.y_min,
            y_max=grid.y_max,
            height=grid.height,
            width=grid.width,
        )

    return BevStats(
        grid=grid,
        max_height=max_height,
        count=count,
        sum_height=sum_height,
        sum_sq_height=sum_sq_height,
    )


def score_cells(
    stats: BevStats,
    *,
    height_weight: float = 0.45,
    density_weight: float = 0.35,
    flatness_weight: float = 0.20,
) -> torch.Tensor:
    height_term = _normalize(stats.mean_height)
    density_term = _normalize(stats.density)
    flatness_term = 1.0 - _normalize(stats.height_std)
    score = height_weight * height_term + density_weight * density_term + flatness_weight * flatness_term
    invalid_fill = torch.full_like(score, float("-inf"))
    return torch.where(stats.count > 0, score, invalid_fill)
