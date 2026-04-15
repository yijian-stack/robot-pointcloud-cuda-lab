"""Run and export local BEV benchmark results."""

from __future__ import annotations

from pathlib import Path

from robot_pointcloud_cuda_lab.benchmark import build_rows, to_csv, to_markdown


def main() -> None:
    rows = build_rows(point_counts=[50_000, 200_000, 800_000])
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "bev_benchmark.csv"
    md_path = results_dir / "bev_benchmark.md"
    csv_path.write_text(to_csv(rows), encoding="utf-8")
    md_path.write_text(to_markdown(rows), encoding="utf-8")
    print(to_markdown(rows))
    print(f"Saved {csv_path}")
    print(f"Saved {md_path}")


if __name__ == "__main__":
    main()
