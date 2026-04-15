"""Benchmark helpers for the custom CUDA pointcloud ops."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from .ops import GridSpec, bev_stats


@dataclass(frozen=True)
class BenchmarkRow:
    backend: str
    num_points: int
    mean_ms: float
    speedup_vs_cpu: float


def benchmark_backend(
    points: torch.Tensor,
    grid: GridSpec,
    *,
    backend: str,
    warmup: int = 3,
    iterations: int = 10,
) -> float:
    use_extension = backend == "custom_cuda"

    for _ in range(warmup):
        bev_stats(points, grid, use_extension=use_extension)
        if points.is_cuda:
            torch.cuda.synchronize()

    timings_ms: list[float] = []
    for _ in range(iterations):
        start = time.perf_counter()
        bev_stats(points, grid, use_extension=use_extension)
        if points.is_cuda:
            torch.cuda.synchronize()
        timings_ms.append((time.perf_counter() - start) * 1000.0)
    return sum(timings_ms) / len(timings_ms)


def build_rows(
    *,
    point_counts: list[int],
    cpu_device: str | torch.device = "cpu",
    cuda_device: str | torch.device = "cuda",
) -> list[BenchmarkRow]:
    from .synthetic import generate_pile_cloud

    rows: list[BenchmarkRow] = []
    for num_points in point_counts:
        grid = GridSpec(x_min=-2.5, x_max=2.5, y_min=-2.5, y_max=2.5, height=160, width=160)
        cpu_points = generate_pile_cloud(num_points, device=cpu_device)
        cpu_mean_ms = benchmark_backend(cpu_points, grid, backend="reference")
        rows.append(
            BenchmarkRow(
                backend="cpu_reference",
                num_points=num_points,
                mean_ms=cpu_mean_ms,
                speedup_vs_cpu=1.0,
            )
        )

        if torch.cuda.is_available():
            cuda_points = cpu_points.to(cuda_device)
            cuda_mean_ms = benchmark_backend(cuda_points, grid, backend="custom_cuda")
            rows.append(
                BenchmarkRow(
                    backend="custom_cuda",
                    num_points=num_points,
                    mean_ms=cuda_mean_ms,
                    speedup_vs_cpu=cpu_mean_ms / cuda_mean_ms,
                )
            )
    return rows


def to_csv(rows: list[BenchmarkRow]) -> str:
    header = "backend,num_points,mean_ms,speedup_vs_cpu"
    lines = [
        f"{row.backend},{row.num_points},{row.mean_ms:.4f},{row.speedup_vs_cpu:.4f}"
        for row in rows
    ]
    return "\n".join([header, *lines]) + "\n"


def to_markdown(rows: list[BenchmarkRow]) -> str:
    lines = [
        "# BEV Benchmark",
        "",
        "This benchmark compares a pure reference path against the custom CUDA rasterization kernel.",
        "The goal is not to invent a synthetic leaderboard. The goal is to show that a robotics-shaped preprocessing step was accelerated and measured.",
        "",
        "| Backend | Points | Mean Time (ms) | Speedup vs CPU |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row.backend} | {row.num_points} | {row.mean_ms:.3f} | {row.speedup_vs_cpu:.2f}x |"
        )

    if any(row.backend == "custom_cuda" for row in rows):
        best_cuda = min((row for row in rows if row.backend == "custom_cuda"), key=lambda row: row.mean_ms)
        lines.extend(
            [
                "",
                "## Reading",
                "",
                f"- Fastest CUDA run in this report: `{best_cuda.num_points}` points in `{best_cuda.mean_ms:.3f} ms`.",
                "- This is the right kind of speedup story for interviews because it is attached to a recognizable robotics feature transform.",
            ]
        )
    return "\n".join(lines) + "\n"
