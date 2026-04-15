import pytest
import torch

from robot_pointcloud_cuda_lab import GridSpec, bev_stats, extension_available, generate_pile_cloud


@pytest.mark.skipif(not extension_available(), reason="CUDA extension requires a CUDA-capable machine")
def test_extension_matches_reference() -> None:
    grid = GridSpec(x_min=-2.5, x_max=2.5, y_min=-2.5, y_max=2.5, height=48, width=48)
    cpu_points = generate_pile_cloud(10_000)
    reference = bev_stats(cpu_points, grid, use_extension=False)

    cuda_points = cpu_points.to("cuda")
    accelerated = bev_stats(cuda_points, grid, use_extension=True)

    assert torch.equal(reference.count.cpu(), accelerated.count.cpu())
    assert torch.allclose(reference.sum_height.cpu(), accelerated.sum_height.cpu(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(reference.sum_sq_height.cpu(), accelerated.sum_sq_height.cpu(), atol=1e-4, rtol=1e-4)
    assert torch.allclose(reference.max_height.cpu(), accelerated.max_height.cpu(), atol=1e-4, rtol=1e-4)
