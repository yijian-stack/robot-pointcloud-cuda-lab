"""Task-shaped helpers for selecting a grasp cell from BEV features."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .ops import BevStats, score_cells


@dataclass(frozen=True)
class GraspSelection:
    row: int
    col: int
    x_center: float
    y_center: float
    score: float
    mean_height: float
    density: float
    height_std: float


def select_best_grasp_cell(stats: BevStats) -> GraspSelection:
    score_map = score_cells(stats)
    if not torch.any(stats.count > 0):
        raise ValueError("Cannot select a grasp cell from an empty pointcloud.")

    flat_idx = int(torch.argmax(score_map).item())
    row = flat_idx // stats.grid.width
    col = flat_idx % stats.grid.width
    x_center = stats.grid.x_min + (col + 0.5) * stats.grid.cell_size_x
    y_center = stats.grid.y_min + (row + 0.5) * stats.grid.cell_size_y
    return GraspSelection(
        row=row,
        col=col,
        x_center=float(x_center),
        y_center=float(y_center),
        score=float(score_map[row, col].item()),
        mean_height=float(stats.mean_height[row, col].item()),
        density=float(stats.density[row, col].item()),
        height_std=float(stats.height_std[row, col].item()),
    )
