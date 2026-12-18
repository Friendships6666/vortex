#include "volume_preprocess.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace vortex::internal {
namespace {

constexpr float kMajorantPadding = 1.05F;

void check_cuda(const cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

__device__ __forceinline__ void atomic_max_float(float* address, const float value) {
    // Inputs are finite and non-negative, so unsigned integer ordering matches
    // IEEE-754 float ordering.
    atomicMax(reinterpret_cast<unsigned int*>(address), __float_as_uint(value));
}

__device__ __forceinline__ int clamp_index(const int v, const int hi) {
    return v < 0 ? 0 : (v > hi ? hi : v);
}

// One thread per brick. Scans exactly the voxels whose trilinear reconstruction
// can influence that brick (plus a one-voxel safety margin), instead of taking
// the maximum over 27 entire neighbouring bricks.
__global__ void volume_brick_scan_kernel(
    const float* __restrict__ data,
    float* __restrict__ out,
    float* __restrict__ global_max,
    const std::uint32_t dim_x,
    const std::uint32_t dim_y,
    const std::uint32_t dim_z,
    const std::uint32_t bx,
    const std::uint32_t by,
    const std::uint32_t bz) {
    const std::size_t index =
        static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t count = static_cast<std::size_t>(bx) * by * bz;
    if (index >= count) {
        return;
    }
    const std::uint32_t i = static_cast<std::uint32_t>(index % bx);
    const std::size_t jk = index / bx;
    const std::uint32_t j = static_cast<std::uint32_t>(jk % by);
    const std::uint32_t k = static_cast<std::uint32_t>(jk / by);

    const float inv_bx = 1.0f / static_cast<float>(bx);
    const float inv_by = 1.0f / static_cast<float>(by);
    const float inv_bz = 1.0f / static_cast<float>(bz);
    const int x0 = clamp_index(
        static_cast<int>(floorf(static_cast<float>(i) * inv_bx * static_cast<float>(dim_x) - 0.5f)) - 1,
        static_cast<int>(dim_x) - 1);
    const int x1 = clamp_index(
        static_cast<int>(floorf(static_cast<float>(i + 1U) * inv_bx * static_cast<float>(dim_x) - 0.5f)) + 2,
        static_cast<int>(dim_x) - 1);
    const int y0 = clamp_index(
        static_cast<int>(floorf(static_cast<float>(j) * inv_by * static_cast<float>(dim_y) - 0.5f)) - 1,
        static_cast<int>(dim_y) - 1);
    const int y1 = clamp_index(
        static_cast<int>(floorf(static_cast<float>(j + 1U) * inv_by * static_cast<float>(dim_y) - 0.5f)) + 2,
        static_cast<int>(dim_y) - 1);
    const int z0 = clamp_index(
        static_cast<int>(floorf(static_cast<float>(k) * inv_bz * static_cast<float>(dim_z) - 0.5f)) - 1,
        static_cast<int>(dim_z) - 1);
    const int z1 = clamp_index(
        static_cast<int>(floorf(static_cast<float>(k + 1U) * inv_bz * static_cast<float>(dim_z) - 0.5f)) + 2,
        static_cast<int>(dim_z) - 1);

    float m = 0.0f;
    for (int z = z0; z <= z1; ++z) {
        for (int y = y0; y <= y1; ++y) {
            const std::size_t row =
                (static_cast<std::size_t>(z) * dim_y + static_cast<std::uint32_t>(y)) * dim_x;
            for (int x = x0; x <= x1; ++x) {
                const float v = data[row + static_cast<std::uint32_t>(x)];
                if (isfinite(v) && v > m) {
                    m = v;
                }
            }
        }
    }
    const float padded = (m > 0.0f) ? (m * kMajorantPadding) : 0.0f;
    out[index] = padded;
    if (padded > 0.0f) {
        atomic_max_float(global_max, padded);
    }
}

} // namespace

float build_dense_volume_majorants_gpu(
    const float* host_data,
    const std::uint32_t dim_x,
    const std::uint32_t dim_y,
    const std::uint32_t dim_z,
    float* out_majorants,
    const std::uint32_t bx,
    const std::uint32_t by,
    const std::uint32_t bz,
    cudaStream_t stream) {
    const std::size_t voxel_count =
        static_cast<std::size_t>(dim_x) * dim_y * dim_z;
    const std::size_t brick_count =
        static_cast<std::size_t>(bx) * by * bz;
    if (voxel_count == 0 || brick_count == 0 || host_data == nullptr || out_majorants == nullptr) {
        return 0.0f;
    }

    float* d_raw = nullptr;
    float* d_max = nullptr;
    const std::size_t raw_bytes = voxel_count * sizeof(float);
    check_cuda(cudaMallocAsync(reinterpret_cast<void**>(&d_raw), raw_bytes, stream), "cudaMallocAsync(volume_raw)");
    check_cuda(cudaMallocAsync(reinterpret_cast<void**>(&d_max), sizeof(float), stream), "cudaMallocAsync(volume_max)");

    check_cuda(cudaMemcpyAsync(d_raw, host_data, raw_bytes, cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync(volume_raw)");
    check_cuda(cudaMemsetAsync(out_majorants, 0, brick_count * sizeof(float), stream), "cudaMemsetAsync(volume_majorants)");
    check_cuda(cudaMemsetAsync(d_max, 0, sizeof(float), stream), "cudaMemsetAsync(volume_max)");

    constexpr std::uint32_t kThreads = 256U;
    const std::uint32_t brick_blocks = static_cast<std::uint32_t>((brick_count + kThreads - 1U) / kThreads);
    volume_brick_scan_kernel<<<brick_blocks, kThreads, 0, stream>>>(
        d_raw, out_majorants, d_max, dim_x, dim_y, dim_z, bx, by, bz);
    check_cuda(cudaGetLastError(), "volume_brick_scan_kernel");

    float max_value = 0.0f;
    check_cuda(cudaMemcpyAsync(&max_value, d_max, sizeof(float), cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync(volume_max)");
    check_cuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(volume_majorants)");

    const float exact_max = (max_value > 0.0f) ? (max_value / kMajorantPadding) : 0.0f;
    check_cuda(cudaFreeAsync(d_raw, stream), "cudaFreeAsync(volume_raw)");
    check_cuda(cudaFreeAsync(d_max, stream), "cudaFreeAsync(volume_max)");
    return exact_max;
}

} // namespace vortex::internal
