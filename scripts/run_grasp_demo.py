"""Generate a grasp-scoring demo artifact."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch

from robot_pointcloud_cuda_lab import GridSpec, bev_stats, generate_pile_cloud, select_best_grasp_cell
from robot_pointcloud_cuda_lab.ops import score_cells


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grid = GridSpec(x_min=-2.5, x_max=2.5, y_min=-2.5, y_max=2.5, height=160, width=160)
    points = generate_pile_cloud(220_000, device=device)
    stats = bev_stats(points, grid, use_extension=device.type == "cuda")
    score_map = score_cells(stats)
    best = select_best_grasp_cell(stats)
    display_map = torch.where(torch.isfinite(score_map), score_map, torch.zeros_like(score_map))

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    heatmap_path = results_dir / "grasp_heatmap.png"
    summary_path = results_dir / "grasp_demo.md"

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(display_map.detach().cpu().numpy(), origin="lower", cmap="viridis")
    ax.scatter(best.col, best.row, c="red", s=60, marker="x")
    ax.set_title("Grasp Score Heatmap")
    ax.set_xlabel("col")
    ax.set_ylabel("row")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(heatmap_path, dpi=200)
    plt.close(fig)

    summary = "\n".join(
        [
            "# Grasp Demo",
            "",
            f"- Best cell: row `{best.row}`, col `{best.col}`",
            f"- Center: `({best.x_center:.3f}, {best.y_center:.3f})`",
            f"- Score: `{best.score:.4f}`",
            f"- Mean height: `{best.mean_height:.4f}`",
            f"- Density: `{best.density:.2f}`",
            f"- Height std: `{best.height_std:.4f}`",
            "",
            "The scoring rule follows the same intuition many practical pointcloud pipelines use:",
            "prefer high, dense, and locally stable regions over noisy or hollow cells.",
        ]
    )
    summary_path.write_text(summary + "\n", encoding="utf-8")
    print(summary)
    print(f"Saved {heatmap_path}")
    print(f"Saved {summary_path}")


if __name__ == "__main__":
    main()
