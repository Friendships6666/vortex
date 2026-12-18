#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace vortex::internal {

// Build a conservative dilated brick-max majorant grid on the GPU.
// `out_majorants` must already be allocated for bx*by*bz floats on `stream`.
// Returns the exact maximum (non-negative, finite) of the normalized input grid.
[[nodiscard]] float build_dense_volume_majorants_gpu(
    const float* host_data,
    std::uint32_t dim_x,
    std::uint32_t dim_y,
    std::uint32_t dim_z,
    float* out_majorants,
    std::uint32_t bx,
    std::uint32_t by,
    std::uint32_t bz,
    cudaStream_t stream);

} // namespace vortex::internal
