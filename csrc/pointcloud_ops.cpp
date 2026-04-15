#include <torch/extension.h>

#include <vector>

std::vector<torch::Tensor> bev_stats_cuda(
    torch::Tensor points,
    double x_min,
    double x_max,
    double y_min,
    double y_max,
    int64_t height,
    int64_t width);

std::vector<torch::Tensor> bev_stats(
    torch::Tensor points,
    double x_min,
    double x_max,
    double y_min,
    double y_max,
    int64_t height,
    int64_t width) {
    TORCH_CHECK(points.is_cuda(), "points must be a CUDA tensor");
    TORCH_CHECK(points.scalar_type() == torch::kFloat32, "points must be float32");
    TORCH_CHECK(points.dim() == 2 && points.size(1) >= 3, "points must have shape [N, 3] or [N, >=3]");
    return bev_stats_cuda(points.contiguous(), x_min, x_max, y_min, y_max, height, width);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bev_stats", &bev_stats, "Pointcloud BEV statistics (CUDA)");
}
