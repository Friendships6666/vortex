#pragma once

#include <vortex/core.hpp>
#include <vortex/gpu_scene.hpp>

#include <cstdint>
#include <vector>

namespace vortex {

struct LoweredMesh {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<Vec4> tangents;
    std::vector<Vec2> texcoords;
    std::vector<std::uint32_t> indices;
};

struct LoweredTexture {
    std::uint32_t width{};
    std::uint32_t height{};
    PixelFormat format{PixelFormat::RGBA8_UNorm};
    ColorSpace color_space{ColorSpace::SRGB};
    WrapMode wrap_u{WrapMode::Repeat};
    WrapMode wrap_v{WrapMode::Repeat};
    std::vector<std::byte> pixels;
};

struct LoweredScene {
    std::vector<LoweredMesh> meshes;
    std::vector<LoweredTexture> textures;
    std::vector<gpu::GpuMeshSlice> slices;
    std::vector<gpu::GpuRenderInstance> instances;
    std::vector<gpu::GpuArtProfile> art_profiles;
    std::vector<gpu::GpuShaderHeader> shader_headers;
    std::vector<gpu::GpuOpenPbrShader> openpbr_shaders;
    std::vector<gpu::GpuAnimeShader> anime_shaders;
    std::vector<gpu::GpuMaskedMixShader> masked_mix_shaders;
    std::vector<gpu::GpuLight> lights;
    gpu::GpuCamera camera{};
    gpu::GpuEnvironment environment{};
    gpu::GpuIntegrator integrator{};
};

[[nodiscard]] Result<LoweredScene> lower_scene(
    const SceneData& scene,
    std::uint32_t width = 512,
    std::uint32_t height = 512);

} // namespace vortex
