#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

import vortex;

namespace {

vortex::MeshAsset make_sphere(vortex::Id id, float radius, int stacks, int slices) {
    vortex::MeshAsset mesh{};
    mesh.id = id;
    constexpr float kPi = 3.14159265358979323846F;
    for (int i = 0; i <= stacks; ++i) {
        const float v = static_cast<float>(i) / static_cast<float>(stacks);
        const float phi = v * kPi;
        for (int j = 0; j <= slices; ++j) {
            const float u = static_cast<float>(j) / static_cast<float>(slices);
            const float theta = u * 2.0F * kPi;
            const float x = std::sin(phi) * std::cos(theta);
            const float y = std::cos(phi);
            const float z = std::sin(phi) * std::sin(theta);
            mesh.positions.push_back({x * radius, y * radius, z * radius});
            mesh.normals.push_back({x, y, z});
            const float len_xz = std::sqrt(x * x + z * z);
            if (len_xz > 1.0e-5F) {
                mesh.tangents.push_back({-z / len_xz, 0.0F, x / len_xz, 1.0F});
            } else {
                mesh.tangents.push_back({1.0F, 0.0F, 0.0F, 1.0F});
            }
            mesh.uv_sets.resize(1);
            mesh.uv_sets[0].push_back({u, 1.0F - v});
        }
    }
    const int stride = slices + 1;
    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            const auto i0 = static_cast<std::uint32_t>(i * stride + j);
            const auto i1 = i0 + 1U;
            const auto i2 = i0 + static_cast<std::uint32_t>(stride);
            const auto i3 = i2 + 1U;
            mesh.indices.push_back(i0);
            mesh.indices.push_back(i2);
            mesh.indices.push_back(i1);
            mesh.indices.push_back(i1);
            mesh.indices.push_back(i2);
            mesh.indices.push_back(i3);
        }
    }
    return mesh;
}

vortex::MeshAsset make_quad(
    vortex::Id id,
    vortex::Vec3 p0,
    vortex::Vec3 p1,
    vortex::Vec3 p2,
    vortex::Vec3 p3,
    vortex::Vec3 n) {
    return vortex::MeshAsset{
        .id = id,
        .positions = {p0, p1, p2, p3},
        .normals = {n, n, n, n},
        .tangents = {{1.0F, 0.0F, 0.0F, 1.0F}, {1.0F, 0.0F, 0.0F, 1.0F}, {1.0F, 0.0F, 0.0F, 1.0F}, {1.0F, 0.0F, 0.0F, 1.0F}},
        .uv_sets = {{{0.0F, 0.0F}, {0.0F, 1.0F}, {1.0F, 1.0F}, {1.0F, 0.0F}}},
        .indices = {0, 1, 2, 0, 2, 3},
    };
}

vortex::TextureAsset load_tex(vortex::Id id, const char* filename, vortex::ColorSpace cs) {
    vortex::TextureAsset tex{};
    tex.id = id;
    tex.color_space = cs;
    tex.format = (cs == vortex::ColorSpace::SRGB)
        ? vortex::PixelFormat::RGBA8_SRGB
        : vortex::PixelFormat::RGBA8_UNorm;
    std::filesystem::path p = std::filesystem::path("assets/textures") / filename;
    int w = 0, h = 0, ch = 0;
    stbi_uc* data = stbi_load(p.c_str(), &w, &h, &ch, 4);
    if (data != nullptr && w > 0 && h > 0) {
        tex.width = static_cast<std::uint32_t>(w);
        tex.height = static_cast<std::uint32_t>(h);
        const std::size_t bytes = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4U;
        tex.pixels.resize(bytes);
        std::memcpy(tex.pixels.data(), data, bytes);
        stbi_image_free(data);
    }
    return tex;
}

vortex::Mat4 translate_mat_row_major(float tx, float ty, float tz) {
    vortex::Mat4 mat_row_major{};
    mat_row_major.row_major_values[3] = tx;
    mat_row_major.row_major_values[7] = ty;
    mat_row_major.row_major_values[11] = tz;
    return mat_row_major;
}

} // namespace

int main() {
    using namespace vortex;
    using clock = std::chrono::steady_clock;

    const auto t_init0 = clock::now();
    OptixRenderer renderer;
    const auto t_init1 = clock::now();

    MeshAsset sphere = make_sphere(501, 0.75F, 64, 128);
    MeshAsset floor_quad = make_quad(
        502,
        {-8.0F, -0.75F, -8.0F},
        {-8.0F, -0.75F, 8.0F},
        {8.0F, -0.75F, 8.0F},
        {8.0F, -0.75F, -8.0F},
        {0.0F, 1.0F, 0.0F});

    SceneData scene{
        .scene_settings = {
            .camera = {
                .position = {0.0F, 0.85F, 4.2F},
                .target = {0.0F, -0.05F, 0.0F},
                .vertical_fov = 38.0F,
            },
            .denoiser = {.enabled = true, .backend = DenoiserBackend::OptiX},
            .environment = {
                .kind = EnvironmentKind::PhysicalSky,
                .intensity = 1.0F,
                .physical_sky = {.sun_elevation = 28.0F, .sun_azimuth = -38.0F, .sun_intensity = 2.6F},
            },
            .integrator = {
                .samples_per_pixel = 16,
                .bounces = {.max_bounces = 4},
                .acceleration = {.enable_ser = true},
            },
        },
        .resource_pool = {
            .meshes = {sphere, floor_quad},
            .textures = {
                load_tex(1001, "rusty_metal_diff.jpg", ColorSpace::SRGB),
                load_tex(1002, "rusty_metal_nor.jpg", ColorSpace::Linear),
                load_tex(1003, "rusty_metal_rough.jpg", ColorSpace::Linear),
                load_tex(1011, "wood_diff.jpg", ColorSpace::SRGB),
                load_tex(1012, "wood_nor.jpg", ColorSpace::Linear),
                load_tex(1013, "wood_rough.jpg", ColorSpace::Linear),
                load_tex(1021, "leather_diff.jpg", ColorSpace::SRGB),
                load_tex(1022, "leather_nor.jpg", ColorSpace::Linear),
                load_tex(1023, "leather_rough.jpg", ColorSpace::Linear),
                load_tex(1031, "cobble_diff.jpg", ColorSpace::SRGB),
                load_tex(1032, "cobble_nor.jpg", ColorSpace::Linear),
                load_tex(1033, "cobble_rough.jpg", ColorSpace::Linear),
            },
        },
        .art_pool = {
            .profiles = {
                {.id = 1, .surface_id = 101},
                {.id = 2, .surface_id = 102},
                {.id = 3, .surface_id = 103},
                {.id = 4, .surface_id = 104},
            },
            .surfaces = {
                {
                    .id = 101,
                    .surface = OpenPbrShader{
                        .base_color = TextureBinding{.texture_id = 1001, .uv_scale = {2.0F, 1.0F}},
                        .base_metalness = 0.78F,
                        .specular_roughness = TextureBinding{.texture_id = 1003, .uv_scale = {2.0F, 1.0F}},
                        .normal_map = TextureBinding{.texture_id = 1002, .uv_scale = {2.0F, 1.0F}},
                    },
                },
                {
                    .id = 102,
                    .surface = OpenPbrShader{
                        .base_color = TextureBinding{.texture_id = 1011, .uv_scale = {2.0F, 1.0F}},
                        .specular_roughness = TextureBinding{.texture_id = 1013, .uv_scale = {2.0F, 1.0F}},
                        .coat_weight = 0.45F,
                        .coat_roughness = 0.08F,
                        .normal_map = TextureBinding{.texture_id = 1012, .uv_scale = {2.0F, 1.0F}},
                    },
                },
                {
                    .id = 103,
                    .surface = OpenPbrShader{
                        .base_color = TextureBinding{.texture_id = 1021, .uv_scale = {2.0F, 2.0F}},
                        .specular_roughness = TextureBinding{.texture_id = 1023, .uv_scale = {2.0F, 2.0F}},
                        .normal_map = TextureBinding{.texture_id = 1022, .uv_scale = {2.0F, 2.0F}},
                    },
                },
                {
                    .id = 104,
                    .surface = OpenPbrShader{
                        .base_color = TextureBinding{.texture_id = 1031, .uv_scale = {6.0F, 6.0F}},
                        .specular_roughness = TextureBinding{.texture_id = 1033, .uv_scale = {6.0F, 6.0F}},
                        .normal_map = TextureBinding{.texture_id = 1032, .uv_scale = {6.0F, 6.0F}},
                    },
                },
            },
        },
        .binding = {
            .instances = {
                {.id = 1, .target = MeshBinding{.mesh_id = 501, .slices = {{0, static_cast<std::uint32_t>(sphere.indices.size() / 3), 1}}}, .transform_row_major = translate_mat_row_major(-1.75F, 0.0F, 0.0F)},
                {.id = 2, .target = MeshBinding{.mesh_id = 501, .slices = {{0, static_cast<std::uint32_t>(sphere.indices.size() / 3), 2}}}, .transform_row_major = translate_mat_row_major(0.0F, 0.0F, 0.0F)},
                {.id = 3, .target = MeshBinding{.mesh_id = 501, .slices = {{0, static_cast<std::uint32_t>(sphere.indices.size() / 3), 3}}}, .transform_row_major = translate_mat_row_major(1.75F, 0.0F, 0.0F)},
                {.id = 4, .target = MeshBinding{.mesh_id = 502, .slices = {{0, 2, 4}}}},
            },
        },
    };

    const RenderSettings settings{.width = 2560, .height = 1440, .spp = 16};

    auto bench_mode = [&](const char* label, const RenderSettings& s) {
        scene.render_settings = s;
        double cold_ms = 0.0;
        double warm_sum_ms = 0.0;
        double min_ms = 1e9;
        double last5_sum_ms = 0.0;
        constexpr int kFrames = 20;
        for (int f = 0; f < kFrames; ++f) {
            const auto t0 = clock::now();
            auto res = renderer.render_async(scene);
            if (!res) {
                std::cerr << "Render failed\n";
                return;
            }
            res->wait();
            const auto t1 = clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "Vortex frame " << f << ": " << ms << " ms\n";
            if (f == 0) {
                cold_ms = ms;
            } else {
                warm_sum_ms += ms;
                min_ms = std::min(min_ms, ms);
                if (f >= kFrames - 5) {
                    last5_sum_ms += ms;
                }
            }
        }
        std::cout << label << ": cold=" << cold_ms
                  << " ms, warm_avg(1..19)=" << (warm_sum_ms / (kFrames - 1))
                  << " ms, last5_avg=" << (last5_sum_ms / 5.0)
                  << " ms, min=" << min_ms << " ms\n";
    };

    const double init_ms = std::chrono::duration<double, std::milli>(t_init1 - t_init0).count();
    std::cout << "Vortex OptixRenderer init=" << init_ms << " ms\n";

    bench_mode("Vortex Native 2K (2560x1440, 16 spp, 4 bounces, OptiX Denoiser, NO DLSS)", settings);
    return 0;
}
