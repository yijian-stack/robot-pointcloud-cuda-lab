from robot_pointcloud_cuda_lab import GridSpec, bev_stats, generate_pile_cloud, select_best_grasp_cell


def test_grasp_selection_stays_inside_grid_bounds() -> None:
    grid = GridSpec(x_min=-2.5, x_max=2.5, y_min=-2.5, y_max=2.5, height=64, width=64)
    points = generate_pile_cloud(8192)
    stats = bev_stats(points, grid, use_extension=False)
    best = select_best_grasp_cell(stats)

    assert 0 <= best.row < grid.height
    assert 0 <= best.col < grid.width
    assert grid.x_min <= best.x_center <= grid.x_max
    assert grid.y_min <= best.y_center <= grid.y_max
