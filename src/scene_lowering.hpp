#pragma once

#include <vortex/gpu_scene.hpp>

#include <cstddef>
#include <cstdint>
#include <expected>
#include <vector>

extern "C++" {
namespace vortex::internal {

struct LoweredMesh {
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<Vec4> tangents;
    std::vector<Vec2> uv_data;
    std::uint32_t uv_set_count{};
    std::vector<Vec4> colors;
    std::vector<std::uint32_t> indices;
};

struct LoweredTexture {
    std::uint32_t width{};
    std::uint32_t height{};
    PixelFormat format{PixelFormat::RGBA8_UNorm};
    ColorSpace color_space{ColorSpace::SRGB};
    WrapMode wrap_u{WrapMode::Repeat};
    WrapMode wrap_v{WrapMode::Repeat};
    FilterMode filter{FilterMode::Linear};
    std::vector<std::byte> pixels;
    const std::byte* pixels_view{nullptr};
    std::size_t pixels_view_size{0};

    [[nodiscard]] const std::byte* pixel_data() const noexcept {
        return pixels_view != nullptr ? pixels_view : pixels.data();
    }
    [[nodiscard]] std::size_t pixel_size() const noexcept {
        return pixels_view != nullptr ? pixels_view_size : pixels.size();
    }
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
    std::vector<gpu::GpuEmissiveTri> emissive_tris;
    std::vector<float> emissive_cdf;
    float emissive_total_power{};
    std::vector<gpu::GpuLightTreeNode> light_tree_nodes;
    std::vector<std::uint32_t> light_tree_indices;
    std::vector<gpu::GpuVolumeArt> volume_arts;
    std::vector<std::uint32_t> volume_art_resource_indices;
    std::vector<std::uint32_t> volume_art_temp_resource_indices;
    std::vector<gpu::GpuVolumeInstance> volume_instances;
    gpu::GpuCamera camera{};
    gpu::GpuEnvironment environment{};
    gpu::GpuIntegrator integrator{};
    gpu::GpuDlss dlss{};
    gpu::GpuAiGen ai_gen{};
    gpu::GpuAntiAliasing anti_aliasing{};
};

struct DlssResolution {
    std::uint32_t render_width{};
    std::uint32_t render_height{};
    float scale{1.0F};
};

[[nodiscard]] DlssResolution compute_dlss_render_resolution(
    std::uint32_t display_width,
    std::uint32_t display_height,
    const SceneDlss& dlss);

[[nodiscard]] std::expected<LoweredScene, Error> lower_scene(
    const SceneData& scene,
    std::uint32_t width = 512,
    std::uint32_t height = 512);

} // namespace vortex::internal
}
