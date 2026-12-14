#include <cstdint>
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

int main() {
    using namespace vortex;

    SceneData scene{
        .scene_settings = {
            .camera = {
                .position = {0.0F, 0.0F, 2.5F},
                .target = {0.0F, 0.0F, 0.0F},
            },
            .integrator = {.samples_per_pixel = 4, .bounces = {.max_bounces = 2}},
        },
        .resource_pool = {
            .meshes = {{
                .id = 1,
                .positions = {{-1.0F, -1.0F, 0.0F}, {1.0F, -1.0F, 0.0F}, {0.0F, 1.0F, 0.0F}},
                .normals = {{0.0F, 0.0F, 1.0F}, {0.0F, 0.0F, 1.0F}, {0.0F, 0.0F, 1.0F}},
                .indices = {0, 1, 2},
            }},
        },
        .art_pool = {
            .profiles = {{.id = 10, .surface_id = 2}},
            .surfaces = {{
                .id = 2,
                .surface = OpenPbrShader{.base_color = Vec3{0.9F, 0.2F, 0.2F}, .specular_roughness = 0.4F},
            }},
        },
        .binding = {
            .instances = {{
                .id = 4,
                .target = MeshBinding{
                    .mesh_id = 1,
                    .slices = {{.first_triangle = 0, .triangle_count = 1, .art_profile_id = 10}},
                },
            }},
        },
        .light_pool = {
            .lights = {{
                .id = 5,
                .shape = DirectionalLight{},
                .color = {1.0F, 1.0F, 1.0F},
                .intensity = 2.0F,
            }},
        },
    };

    OptixRenderer renderer;

    const RenderSettings settings{.width = 128, .height = 128, .spp = 4, .max_bounces = 2};
    scene.render_settings = settings;
    const auto res = renderer.render_async(scene);
    VORTEX_TEST_CHECK(res.has_value());

    const RenderReceipt& receipt = *res;
    VORTEX_TEST_CHECK(receipt.completion_event() != nullptr);
    VORTEX_TEST_CHECK(receipt.image().device_ptr != 0ULL);
    VORTEX_TEST_CHECK(receipt.image().width == 128U);
    VORTEX_TEST_CHECK(receipt.image().height == 128U);
    VORTEX_TEST_CHECK(receipt.image().row_pitch_bytes == 128U * 4U);

    receipt.wait();
    VORTEX_TEST_CHECK(receipt.is_ready());

    std::vector<std::uint32_t> host_pixels(128U * 128U, 0U);
    VORTEX_TEST_CHECK(receipt.copy_to_host(host_pixels.data(), host_pixels.size() * sizeof(std::uint32_t)).has_value());

    // Center pixel should hit the red triangle (non-zero alpha & red channel)
    const std::uint32_t center = host_pixels[64U * 128U + 64U];
    VORTEX_TEST_CHECK((center >> 24U) == 255U);
    VORTEX_TEST_CHECK((center & 0xFFU) > 0U);

    // Verify DebugAlbedo, DebugNormal, DirectLighting, and SER + Sobol + AdaptiveSampling
    for (const auto kind : {
             IntegratorKind::DebugAlbedo,
             IntegratorKind::DebugNormal,
             IntegratorKind::DirectLighting,
             IntegratorKind::PathTracing}) {
        scene.scene_settings.integrator.kind = kind;
        scene.scene_settings.integrator.sampling.sampler = SamplerKind::Sobol;
        scene.scene_settings.integrator.sampling.adaptive_sampling = true;
        scene.scene_settings.integrator.sampling.adaptive_min_samples = 4;
        scene.scene_settings.integrator.acceleration.enable_ser = true;

        const auto mode_res = renderer.render_async(scene);
        VORTEX_TEST_CHECK(mode_res.has_value());
        mode_res->wait();
        VORTEX_TEST_CHECK(mode_res->is_ready());
        VORTEX_TEST_CHECK(mode_res->copy_to_host(host_pixels.data(), host_pixels.size() * sizeof(std::uint32_t)).has_value());
        VORTEX_TEST_CHECK((host_pixels[64U * 128U + 64U] >> 24U) == 255U);
    }

    // Verify SceneEnvironment modes (ConstantColor, PhysicalSky + Atmosphere, Visibility override)
    {
        SceneData env_scene = scene;
        env_scene.scene_settings.environment.kind = EnvironmentKind::PhysicalSky;
        env_scene.scene_settings.environment.atmosphere.enabled = true;
        env_scene.scene_settings.environment.atmosphere.density = 0.05F;
        env_scene.render_settings = settings;
        const auto sky_res = renderer.render_async(env_scene);
        VORTEX_TEST_CHECK(sky_res.has_value());
        sky_res->wait();

        env_scene.scene_settings.environment.kind = EnvironmentKind::ConstantColor;
        env_scene.scene_settings.environment.visibility.override_camera_bg = true;
        env_scene.scene_settings.environment.visibility.camera_bg_color = Vec3{0.1F, 0.8F, 0.2F};
        const auto ovr_res = renderer.render_async(env_scene);
        VORTEX_TEST_CHECK(ovr_res.has_value());
        ovr_res->wait();
        VORTEX_TEST_CHECK(ovr_res->copy_to_host(host_pixels.data(), host_pixels.size() * sizeof(std::uint32_t)).has_value());
        // Corner pixel (miss) should be green-ish from camera_bg_color override
        const std::uint32_t corner = host_pixels[0];
        const std::uint32_t g_ch = (corner >> 8U) & 0xFFU;
        const std::uint32_t r_ch = corner & 0xFFU;
        VORTEX_TEST_CHECK(g_ch > r_ch);
    }

    std::cout << "vortex async render test passed\n";
    return 0;
}
