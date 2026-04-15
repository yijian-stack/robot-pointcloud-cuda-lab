import torch

from robot_pointcloud_cuda_lab.ops import GridSpec, bev_stats
from robot_pointcloud_cuda_lab.synthetic import generate_pile_cloud


def test_reference_shapes_and_nonempty_cells() -> None:
    grid = GridSpec(x_min=-2.5, x_max=2.5, y_min=-2.5, y_max=2.5, height=32, width=48)
    points = generate_pile_cloud(4096)
    stats = bev_stats(points, grid, use_extension=False)

    assert stats.count.shape == (32, 48)
    assert stats.max_height.shape == (32, 48)
    assert torch.sum(stats.count).item() == 4096
    assert torch.max(stats.mean_height).item() > 0.0
