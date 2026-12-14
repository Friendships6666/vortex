#include <vortex/gpu_scene.hpp>

#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <expected>
#include <iostream>
#include <unordered_map>
#include <vector>

import vortex;
#include "gpu_resource_pool.hpp"

#define VORTEX_TEST_CHECK(expr)                                                     \
    do {                                                                            \
        if (!(expr)) {                                                              \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": "  \
                      << #expr << '\n';                                             \
            return 1;                                                               \
        }                                                                           \
    } while (false)

int main() {
    VORTEX_TEST_CHECK(cudaFree(nullptr) == cudaSuccess);
    CUcontext cu_ctx = nullptr;
    VORTEX_TEST_CHECK(cuCtxGetCurrent(&cu_ctx) == CUDA_SUCCESS && cu_ctx != nullptr);
    VORTEX_TEST_CHECK(optixInit() == OPTIX_SUCCESS);

    OptixDeviceContextOptions opts{};
    OptixDeviceContext optix_ctx = nullptr;
    VORTEX_TEST_CHECK(optixDeviceContextCreate(cu_ctx, &opts, &optix_ctx) == OPTIX_SUCCESS);

    {
        vortex::internal::GpuResourcePool pool(optix_ctx, /*max_idle_epochs=*/2, /*max_cache_bytes=*/64ULL * 1024ULL * 1024ULL);

        vortex::internal::LoweredMesh mesh{
            .positions = {{-1.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 0.0F}, {0.0F, 1.0F, 0.0F}},
            .normals = {{0.0F, 0.0F, 1.0F}, {0.0F, 0.0F, 1.0F}, {0.0F, 0.0F, 1.0F}},
            .indices = {0, 1, 2},
        };
        vortex::internal::LoweredTexture tex{
            .width = 4,
            .height = 4,
            .format = vortex::PixelFormat::RGBA8_SRGB,
            .color_space = vortex::ColorSpace::SRGB,
            .pixels = std::vector<std::byte>(4U * 4U * 4U, std::byte{200}),
        };

        // Epoch 1: miss on both mesh & texture
        pool.begin_epoch();
        const auto& m1 = pool.acquire_mesh(mesh);
        const auto& t1 = pool.acquire_texture(tex);
        VORTEX_TEST_CHECK(m1.gas_handle != 0);
        VORTEX_TEST_CHECK(t1.gpu_handle.cuda_texture_object != 0);
        VORTEX_TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        pool.collect_garbage();
        auto s = pool.stats();
        VORTEX_TEST_CHECK(s.mesh_misses == 1 && s.mesh_hits == 0);
        VORTEX_TEST_CHECK(s.texture_misses == 1 && s.texture_hits == 0);
        VORTEX_TEST_CHECK(s.cached_meshes == 1 && s.cached_textures == 1);

        // Epoch 2: hit on both mesh & texture
        pool.begin_epoch();
        const auto& m2 = pool.acquire_mesh(mesh);
        const auto& t2 = pool.acquire_texture(tex);
        VORTEX_TEST_CHECK(m2.gas_handle == m1.gas_handle);
        VORTEX_TEST_CHECK(t2.gpu_handle.cuda_texture_object == t1.gpu_handle.cuda_texture_object);
        pool.collect_garbage();
        s = pool.stats();
        VORTEX_TEST_CHECK(s.mesh_hits == 1 && s.texture_hits == 1);

        // Epoch 3: texture absent, age = 1 (< max_idle_epochs 2) -> retained
        pool.begin_epoch();
        (void)pool.acquire_mesh(mesh);
        pool.collect_garbage();
        s = pool.stats();
        VORTEX_TEST_CHECK(s.cached_meshes == 1 && s.cached_textures == 1);
        VORTEX_TEST_CHECK(s.evicted_count == 0);

        // Epoch 4: texture absent again, age = 2 (>= 2) -> evicted
        pool.begin_epoch();
        (void)pool.acquire_mesh(mesh);
        pool.collect_garbage();
        s = pool.stats();
        VORTEX_TEST_CHECK(s.cached_meshes == 1 && s.cached_textures == 0);
        VORTEX_TEST_CHECK(s.evicted_count == 1);

        // Epoch 5: texture re-appears -> cleanly re-uploaded
        pool.begin_epoch();
        const auto& t3 = pool.acquire_texture(tex);
        VORTEX_TEST_CHECK(t3.gpu_handle.cuda_texture_object != 0);
        VORTEX_TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);
        pool.collect_garbage();
        s = pool.stats();
        VORTEX_TEST_CHECK(s.texture_misses == 2 && s.cached_textures == 1);

        // Epoch 6: verify R32F, RG16F, RGBA16F, RGBA32F pixel formats
        pool.begin_epoch();
        for (const auto& [fmt, bpp] : {
                 std::pair{vortex::PixelFormat::R32F, 4U},
                 std::pair{vortex::PixelFormat::RG16F, 4U},
                 std::pair{vortex::PixelFormat::RGBA16F, 8U},
                 std::pair{vortex::PixelFormat::RGBA32F, 16U}}) {
            vortex::internal::LoweredTexture fmt_tex{
                .width = 4,
                .height = 4,
                .format = fmt,
                .color_space = vortex::ColorSpace::Linear,
                .pixels = std::vector<std::byte>(4U * 4U * bpp, std::byte{0}),
            };
            const auto& entry = pool.acquire_texture(fmt_tex);
            VORTEX_TEST_CHECK(entry.gpu_handle.cuda_texture_object != 0);
        }
        VORTEX_TEST_CHECK(cudaDeviceSynchronize() == cudaSuccess);
    }

    optixDeviceContextDestroy(optix_ctx);
    std::cout << "vortex pool gc test passed\n";
    return 0;
}
