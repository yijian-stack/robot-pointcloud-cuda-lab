#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <limits>
#include <vector>

namespace {

__device__ inline float atomicMaxFloat(float* address, float value) {
    int* address_as_int = reinterpret_cast<int*>(address);
    int old = *address_as_int;
    int assumed;

    do {
        assumed = old;
        float current = __int_as_float(assumed);
        if (current >= value) {
            break;
        }
        old = atomicCAS(address_as_int, assumed, __float_as_int(value));
    } while (assumed != old);

    return __int_as_float(old);
}

__global__ void bev_stats_kernel(
    const float* points,
    int64_t num_points,
    float x_min,
    float x_max,
    float y_min,
    float y_max,
    int64_t height,
    int64_t width,
    float* max_height,
    int* count,
    float* sum_height,
    float* sum_sq_height) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_points) {
        return;
    }

    float x = points[idx * 3 + 0];
    float y = points[idx * 3 + 1];
    float z = points[idx * 3 + 2];

    float cell_size_x = (x_max - x_min) / static_cast<float>(width);
    float cell_size_y = (y_max - y_min) / static_cast<float>(height);
    int col = static_cast<int>(floorf((x - x_min) / cell_size_x));
    int row = static_cast<int>(floorf((y - y_min) / cell_size_y));

    if (row < 0 || row >= height || col < 0 || col >= width) {
        return;
    }

    int offset = row * static_cast<int>(width) + col;
    atomicAdd(&count[offset], 1);
    atomicAdd(&sum_height[offset], z);
    atomicAdd(&sum_sq_height[offset], z * z);
    atomicMaxFloat(&max_height[offset], z);
}

}  // namespace

std::vector<torch::Tensor> bev_stats_cuda(
    torch::Tensor points,
    double x_min,
    double x_max,
    double y_min,
    double y_max,
    int64_t height,
    int64_t width) {
    auto device = points.device();
    auto float_options = torch::TensorOptions().device(device).dtype(torch::kFloat32);
    auto int_options = torch::TensorOptions().device(device).dtype(torch::kInt32);

    auto max_height = torch::full(
        {height, width},
        -std::numeric_limits<float>::infinity(),
        float_options);
    auto count = torch::zeros({height, width}, int_options);
    auto sum_height = torch::zeros({height, width}, float_options);
    auto sum_sq_height = torch::zeros({height, width}, float_options);

    int threads = 256;
    int64_t num_points = points.size(0);
    int blocks = static_cast<int>((num_points + threads - 1) / threads);
    cudaStream_t stream = at::cuda::getDefaultCUDAStream();

    bev_stats_kernel<<<blocks, threads, 0, stream>>>(
        points.data_ptr<float>(),
        num_points,
        static_cast<float>(x_min),
        static_cast<float>(x_max),
        static_cast<float>(y_min),
        static_cast<float>(y_max),
        height,
        width,
        max_height.data_ptr<float>(),
        count.data_ptr<int>(),
        sum_height.data_ptr<float>(),
        sum_sq_height.data_ptr<float>());
    C10_CUDA_CHECK(cudaGetLastError());

    auto zero_mask = count == 0;
    max_height = torch::where(zero_mask, torch::zeros_like(max_height), max_height);
    return {max_height, count, sum_height, sum_sq_height};
}
