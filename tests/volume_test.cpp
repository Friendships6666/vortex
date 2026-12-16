#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <nanovdb/tools/CreatePrimitives.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <vector>

import vortex;

#define VORTEX_TEST_CHECK(expr)                                                    \
    do {                                                                           \
        if (!(expr)) {                                                             \
            std::cerr << "CHECK FAILED at " << __FILE__ << ":" << __LINE__ << ": " \
                      << #expr << '\n';                                            \
            return 1;                                                              \
        }                                                                          \
    } while (false)

namespace {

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

vortex::Mat4 translate_mat_row_major(float tx, float ty, float tz) {
    vortex::Mat4 mat_row_major{};
    mat_row_major.row_major_values[3] = tx;
    mat_row_major.row_major_values[7] = ty;
    mat_row_major.row_major_values[11] = tz;
    return mat_row_major;
}

bool save_png(const char* path, const std::vector<std::uint8_t>& rgba, std::uint32_t w, std::uint32_t h) {
    return stbi_write_png(path, static_cast<int>(w), static_cast<int>(h), 4, rgba.data(), static_cast<int>(w * 4U)) != 0;
}

} // namespace

int main() {
    using namespace vortex;
    std::filesystem::create_directories("output");
    OptixRenderer renderer;

    // Build a real NanoVDB fog torus grid in memory
    auto nvdb_handle = nanovdb::tools::createFogVolumeTorus<float>(
        0.95, 0.38, nanovdb::Vec3d(0.0, 0.0, 0.0), 0.035);
    const auto* grid = nvdb_handle.grid<float>();
    VORTEX_TEST_CHECK(grid != nullptr);
    const auto bbox = grid->worldBBox();

    VolumeAsset nvdb_vol{
        .id = 100,
        .format = VolumeFormat::NanoVDB,
        .bounds_min = {static_cast<float>(bbox.min()[0]), static_cast<float>(bbox.min()[1]), static_cast<float>(bbox.min()[2])},
        .bounds_max = {static_cast<float>(bbox.max()[0]), static_cast<float>(bbox.max()[1]), static_cast<float>(bbox.max()[2])},
        .voxel_size = {0.035F, 0.035F, 0.035F},
    };
    nvdb_vol.data.resize(nvdb_handle.bufferSize());
    std::memcpy(nvdb_vol.data.data(), nvdb_handle.data(), nvdb_handle.bufferSize());

    MeshAsset floor_quad = make_quad(
        1,
        {-8.0F, -0.95F, -8.0F},
        {-8.0F, -0.95F, 8.0F},
        {8.0F, -0.95F, 8.0F},
        {8.0F, -0.95F, -8.0F},
        {0.0F, 1.0F, 0.0F});

    // 1. Heterogeneous NanoVDB Cloud/Smoke Torus casting volumetric shadows
    SceneData scene{
        .scene_settings = {
            .camera = {
                .position = {0.0F, 1.35F, 4.2F},
                .target = {0.0F, 0.0F, 0.0F},
                .vertical_fov = 40.0F,
            },
            .denoiser = {.enabled = true, .backend = DenoiserBackend::OptiX},
            .environment = {
                .kind = EnvironmentKind::PhysicalSky,
                .intensity = 1.0F,
                .physical_sky = {.sun_elevation = 28.0F, .sun_azimuth = -35.0F, .sun_intensity = 2.4F},
            },
            .integrator = {
                .samples_per_pixel = 16,
                .bounces = {.max_bounces = 3},
                .volume = {
                    .step_rate = 1.0F,
                    .max_steps = 128,
                    .homogeneous_shortcut = true,
                },
            },
        },
        .resource_pool = {
            .meshes = {floor_quad},
            .volumes = {nvdb_vol},
        },
        .art_pool = {
            .profiles = {
                {.id = 1, .surface_id = 10},
                {.id = 2, .volume_id = 20},
            },
            .surfaces = {
                {.id = 10, .surface = OpenPbrShader{.base_color = Vec3{0.68F, 0.70F, 0.74F}, .specular_roughness = 0.65F}},
            },
            .volumes = {
                {
                    .id = 20,
                    .kind = VolumeKind::Heterogeneous,
                    .volume_resource_id = 100,
                    .scatter_color = {0.92F, 0.94F, 0.98F},
                    .absorption_color = {0.08F, 0.08F, 0.10F},
                    .density = 3.2F,
                    .anisotropy_g = 0.55F,
                },
            },
        },
        .binding = {
            .instances = {
                {.id = 1, .target = MeshBinding{.mesh_id = 1, .slices = {{0, 2, 1}}}},
                {.id = 2, .target = VolumeInstance{.volume_id = 100, .art_profile_id = 2}, .transform_row_major = translate_mat_row_major(0.0F, 0.25F, 0.0F)},
            },
        },
    };

    const RenderSettings settings{.width = 960, .height = 540, .spp = 16};
    scene.render_settings = settings;
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(settings.width) * settings.height * 4U);

    auto res = renderer.render_async(scene);
    VORTEX_TEST_CHECK(res.has_value());
    VORTEX_TEST_CHECK(res->copy_to_host(rgba.data(), rgba.size()).has_value());
    VORTEX_TEST_CHECK(save_png("output/volume_nanovdb_cloud.png", rgba, settings.width, settings.height));

    // 2. Homogeneous Fog Box using homogeneous_shortcut
    VolumeAsset box_bounds{
        .id = 101,
        .format = VolumeFormat::NanoVDB,
        .bounds_min = {-1.8F, -0.95F, -1.8F},
        .bounds_max = {1.8F, 1.2F, 1.8F},
    };
    scene.resource_pool.volumes = {box_bounds};
    scene.art_pool.volumes = {{
        .id = 20,
        .kind = VolumeKind::Homogeneous,
        .volume_resource_id = 101,
        .scatter_color = {0.75F, 0.85F, 1.0F},
        .absorption_color = {0.05F, 0.04F, 0.02F},
        .density = 0.45F,
        .anisotropy_g = 0.40F,
    }};
    scene.binding.instances[1] = {
        .id = 2,
        .target = VolumeInstance{.volume_id = 101, .art_profile_id = 2},
    };

    auto res2 = renderer.render_async(scene);
    VORTEX_TEST_CHECK(res2.has_value());
    VORTEX_TEST_CHECK(res2->copy_to_host(rgba.data(), rgba.size()).has_value());
    VORTEX_TEST_CHECK(save_png("output/volume_homogeneous_fog.png", rgba, settings.width, settings.height));

    // 3. Fire & Smoke Plume (NanoVDB density + temperature blackbody emission + FBM turbulence)
    auto temp_handle = nanovdb::tools::createFogVolumeSphere<float>(
        0.58, nanovdb::Vec3d(0.0, 0.0, 0.0), 0.03);
    const auto* temp_grid = temp_handle.grid<float>();
    VORTEX_TEST_CHECK(temp_grid != nullptr);
    const auto temp_bbox = temp_grid->worldBBox();

    VolumeAsset temp_vol{
        .id = 102,
        .format = VolumeFormat::NanoVDB,
        .bounds_min = {static_cast<float>(temp_bbox.min()[0]), static_cast<float>(temp_bbox.min()[1]), static_cast<float>(temp_bbox.min()[2])},
        .bounds_max = {static_cast<float>(temp_bbox.max()[0]), static_cast<float>(temp_bbox.max()[1]), static_cast<float>(temp_bbox.max()[2])},
        .voxel_size = {0.03F, 0.03F, 0.03F},
    };
    temp_vol.data.resize(temp_handle.bufferSize());
    std::memcpy(temp_vol.data.data(), temp_handle.data(), temp_handle.bufferSize());

    auto smoke_handle = nanovdb::tools::createFogVolumeSphere<float>(
        0.92, nanovdb::Vec3d(0.0, 0.15, 0.0), 0.035);
    const auto* smoke_grid = smoke_handle.grid<float>();
    VORTEX_TEST_CHECK(smoke_grid != nullptr);
    const auto smoke_bbox = smoke_grid->worldBBox();

    VolumeAsset smoke_vol{
        .id = 103,
        .format = VolumeFormat::NanoVDB,
        .bounds_min = {static_cast<float>(smoke_bbox.min()[0]), static_cast<float>(smoke_bbox.min()[1]), static_cast<float>(smoke_bbox.min()[2])},
        .bounds_max = {static_cast<float>(smoke_bbox.max()[0]), static_cast<float>(smoke_bbox.max()[1]), static_cast<float>(smoke_bbox.max()[2])},
        .voxel_size = {0.035F, 0.035F, 0.035F},
    };
    smoke_vol.data.resize(smoke_handle.bufferSize());
    std::memcpy(smoke_vol.data.data(), smoke_handle.data(), smoke_handle.bufferSize());

    scene.resource_pool.volumes = {smoke_vol, temp_vol};
    scene.art_pool.volumes = {{
        .id = 20,
        .kind = VolumeKind::Heterogeneous,
        .volume_resource_id = 103,
        .scatter_color = {0.32F, 0.30F, 0.28F},
        .absorption_color = {0.55F, 0.50F, 0.45F},
        .density = 3.2F,
        .anisotropy_g = 0.25F,
        .emission_intensity = 6.0F,
        .emission_color = {1.0F, 0.45F, 0.10F},
        .use_blackbody_temperature = true,
        .temperature_scale = 3200.0F,
        .temperature_offset = 900.0F,
        .temperature_resource_id = 102,
        .noise_strength = 0.65F,
        .noise_scale = 3.5F,
        .noise_octaves = 3,
        .multi_scatter_boost = 0.35F,
    }};
    scene.binding.instances[1] = {
        .id = 2,
        .target = VolumeInstance{.volume_id = 103, .art_profile_id = 2},
        .transform_row_major = translate_mat_row_major(0.0F, 0.10F, 0.0F),
    };

    auto res3 = renderer.render_async(scene);
    VORTEX_TEST_CHECK(res3.has_value());
    VORTEX_TEST_CHECK(res3->copy_to_host(rgba.data(), rgba.size()).has_value());
    VORTEX_TEST_CHECK(save_png("output/volume_fire_smoke.png", rgba, settings.width, settings.height));

    // 4. Multi-frame warm cache timing loop (1 spp so GPU cache hit speedup is clearly measurable)
    scene.render_settings = {.width = 960, .height = 540, .spp = 1};
    auto hi_smoke_handle = nanovdb::tools::createFogVolumeSphere<float>(
        0.92, nanovdb::Vec3d(0.0, 0.15, 0.0), 0.015);
    const auto* hi_smoke_grid = hi_smoke_handle.grid<float>();
    VORTEX_TEST_CHECK(hi_smoke_grid != nullptr);
    const auto hi_bbox = hi_smoke_grid->worldBBox();
    VolumeAsset hi_smoke_vol{
        .id = 105,
        .format = VolumeFormat::NanoVDB,
        .bounds_min = {static_cast<float>(hi_bbox.min()[0]), static_cast<float>(hi_bbox.min()[1]), static_cast<float>(hi_bbox.min()[2])},
        .bounds_max = {static_cast<float>(hi_bbox.max()[0]), static_cast<float>(hi_bbox.max()[1]), static_cast<float>(hi_bbox.max()[2])},
        .voxel_size = {0.015F, 0.015F, 0.015F},
    };
    hi_smoke_vol.data.resize(hi_smoke_handle.bufferSize());
    std::memcpy(hi_smoke_vol.data.data(), hi_smoke_handle.data(), hi_smoke_handle.bufferSize());

    scene.resource_pool.volumes = {hi_smoke_vol, temp_vol};
    scene.art_pool.volumes[0].volume_resource_id = 105;
    scene.binding.instances[1] = {
        .id = 2,
        .target = VolumeInstance{.volume_id = 105, .art_profile_id = 2},
        .transform_row_major = translate_mat_row_major(0.0F, 0.10F, 0.0F),
    };

    const auto t_cold0 = std::chrono::steady_clock::now();
    auto res_cold = renderer.render_async(scene);
    VORTEX_TEST_CHECK(res_cold.has_value());
    VORTEX_TEST_CHECK(res_cold->copy_to_host(rgba.data(), rgba.size()).has_value());
    const double cold_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_cold0).count();

    double warm_sum_ms = 0.0;
    for (int f = 0; f < 4; ++f) {
        const auto t_warm0 = std::chrono::steady_clock::now();
        auto res_warm = renderer.render_async(scene);
        VORTEX_TEST_CHECK(res_warm.has_value());
        VORTEX_TEST_CHECK(res_warm->copy_to_host(rgba.data(), rgba.size()).has_value());
        warm_sum_ms += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_warm0).count();
    }
    const double warm_avg_ms = warm_sum_ms / 4.0;
    std::cout << "Fire+Smoke cache timing (1 spp, hi-res NanoVDB): cold=" << cold_ms << " ms, warm_avg=" << warm_avg_ms << " ms\n";
    VORTEX_TEST_CHECK(warm_avg_ms <= cold_ms * 1.15);

    // 5. Swirling Ground Mist (Homogeneous + height_falloff + FBM + multi_scatter_boost)
    VolumeAsset mist_bounds{
        .id = 104,
        .format = VolumeFormat::NanoVDB,
        .bounds_min = {-3.5F, -0.95F, -3.5F},
        .bounds_max = {3.5F, 1.35F, 3.5F},
    };
    scene.resource_pool.volumes = {mist_bounds};
    scene.art_pool.volumes = {{
        .id = 20,
        .kind = VolumeKind::Homogeneous,
        .volume_resource_id = 104,
        .scatter_color = {0.80F, 0.88F, 0.98F},
        .absorption_color = {0.03F, 0.03F, 0.04F},
        .density = 1.15F,
        .anisotropy_g = 0.55F,
        .noise_strength = 0.75F,
        .noise_scale = 1.8F,
        .noise_octaves = 3,
        .height_falloff = 1.8F,
        .base_height = -0.95F,
        .multi_scatter_boost = 0.45F,
    }};
    scene.binding.instances[1] = {
        .id = 2,
        .target = VolumeInstance{.volume_id = 104, .art_profile_id = 2},
    };

    scene.render_settings = settings;
    auto res4 = renderer.render_async(scene);
    VORTEX_TEST_CHECK(res4.has_value());
    VORTEX_TEST_CHECK(res4->copy_to_host(rgba.data(), rgba.size()).has_value());
    VORTEX_TEST_CHECK(save_png("output/volume_ground_mist.png", rgba, settings.width, settings.height));

    std::cout << "vortex_volume: NanoVDB cloud, homogeneous fog, fire+smoke, cache timing, and ground mist tests passed\n";
    return 0;
}
