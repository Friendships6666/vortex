#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <cmath>
#include <cstdint>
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

vortex::TextureAsset make_tech_grid(vortex::Id id, std::uint32_t size = 256) {
    vortex::TextureAsset tex{};
    tex.id = id;
    tex.width = size;
    tex.height = size;
    tex.format = vortex::PixelFormat::RGBA8_SRGB;
    tex.color_space = vortex::ColorSpace::SRGB;
    tex.pixels.resize(static_cast<std::size_t>(size) * size * 4U);
    for (std::uint32_t y = 0; y < size; ++y) {
        for (std::uint32_t x = 0; x < size; ++x) {
            const bool border = (x < 4U || y < 4U || x > size - 5U || y > size - 5U);
            const bool sub = ((x % 64U) < 2U || (y % 64U) < 2U);
            const std::uint8_t r = border ? 95U : (sub ? 70U : 210U);
            const std::uint8_t g = border ? 140U : (sub ? 85U : 215U);
            const std::uint8_t b = border ? 190U : (sub ? 110U : 230U);
            const std::size_t idx = (static_cast<std::size_t>(y) * size + x) * 4U;
            tex.pixels[idx + 0] = std::byte{r};
            tex.pixels[idx + 1] = std::byte{g};
            tex.pixels[idx + 2] = std::byte{b};
            tex.pixels[idx + 3] = std::byte{255U};
        }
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

bool save_png(const char* path, const std::vector<std::uint8_t>& rgba, std::uint32_t w, std::uint32_t h) {
    return stbi_write_png(path, static_cast<int>(w), static_cast<int>(h), 4, rgba.data(), static_cast<int>(w * 4U)) != 0;
}

} // namespace

int main() {
    using namespace vortex;
    std::filesystem::create_directories("output");
    OptixRenderer renderer;

    MeshAsset sphere = make_sphere(1, 0.72F, 48, 96);
    MeshAsset floor_quad = make_quad(
        2,
        {-8.0F, -0.72F, -8.0F},
        {-8.0F, -0.72F, 8.0F},
        {8.0F, -0.72F, 8.0F},
        {8.0F, -0.72F, -8.0F},
        {0.0F, 1.0F, 0.0F});
    TextureAsset tech_grid = make_tech_grid(10);

    SceneData scene{
        .scene_settings = {
            .camera = {
                .position = {0.0F, 0.85F, 4.1F},
                .target = {0.0F, -0.05F, 0.0F},
                .vertical_fov = 38.0F,
            },
            .denoiser = {.enabled = true, .backend = DenoiserBackend::OptiX},
            .environment = {
                .kind = EnvironmentKind::PhysicalSky,
                .intensity = 0.75F,
                .physical_sky = {
                    .sun_elevation = 32.0F,
                    .sun_azimuth = -35.0F,
                    .sun_intensity = 0.70F,
                },
            },
            .integrator = {.samples_per_pixel = 16, .bounces = {.max_bounces = 3}},
        },
        .resource_pool = {
            .meshes = {sphere, floor_quad},
            .textures = {tech_grid},
        },
        .art_pool = {
            .profiles = {
                {.id = 1, .surface_id = 10}, // 1. Genshin/ZZZ Anime Skin/Cloth with SSS terminator & ink outline
                {.id = 2, .surface_id = 11}, // 2. Anime Hair with Kajiya-Kay Angel Ring highlight
                {.id = 3, .surface_id = 12}, // 3. Endfield Hybrid PBR Techwear Metal + Cyan Emission
                {.id = 4, .surface_id = 13}, // 4. Stylized Cel Tech-Grid Floor
            },
            .surfaces = {
                {
                    .id = 10,
                    .surface = AnimeShader{
                        .base_color = Vec3{0.98F, 0.84F, 0.78F},
                        .shadow_color = Vec3{0.72F, 0.52F, 0.56F},
                        .threshold = 0.50F,
                        .deep_shadow_color = Vec3{0.46F, 0.30F, 0.40F},
                        .shadow_softness = 0.03F,
                        .deep_shadow_threshold = 0.22F,
                        .sss_color = {1.0F, 0.30F, 0.18F},
                        .sss_width = 0.10F,
                        .sss_intensity = 0.45F,
                        .specular_color = {1.0F, 0.95F, 0.90F},
                        .specular_intensity = 0.25F,
                        .specular_size = 0.12F,
                        .rim_color = {0.80F, 0.92F, 1.0F},
                        .rim_intensity = 0.70F,
                        .outline_color = {0.18F, 0.09F, 0.12F},
                        .outline_width = 0.16F,
                        .gi_receive_strength = 0.25F,
                    },
                },
                {
                    .id = 11,
                    .surface = AnimeShader{
                        .base_color = Vec3{0.26F, 0.32F, 0.68F},
                        .shadow_color = Vec3{0.14F, 0.16F, 0.42F},
                        .threshold = 0.48F,
                        .deep_shadow_color = Vec3{0.07F, 0.07F, 0.22F},
                        .shadow_softness = 0.025F,
                        .deep_shadow_threshold = 0.20F,
                        .sss_intensity = 0.0F,
                        .roughness = 0.22F,
                        .specular_color = {0.82F, 0.90F, 1.0F},
                        .specular_intensity = 0.95F,
                        .specular_softness = 0.03F,
                        .enable_hair_angel_ring = true,
                        .hair_ring_shift = 0.18F,
                        .hair_ring_width = 0.14F,
                        .rim_color = {0.55F, 0.85F, 1.0F},
                        .rim_intensity = 0.85F,
                        .outline_color = {0.05F, 0.05F, 0.14F},
                        .outline_width = 0.17F,
                        .gi_receive_strength = 0.25F,
                    },
                },
                {
                    .id = 12,
                    .surface = AnimeShader{
                        .base_color = Vec3{0.18F, 0.20F, 0.24F},
                        .shadow_color = Vec3{0.08F, 0.09F, 0.14F},
                        .threshold = 0.45F,
                        .deep_shadow_color = Vec3{0.03F, 0.04F, 0.07F},
                        .shadow_softness = 0.05F,
                        .sss_intensity = 0.0F,
                        .metalness = 0.85F,
                        .roughness = 0.18F,
                        .specular_color = {0.85F, 0.95F, 1.0F},
                        .specular_intensity = 0.90F,
                        .specular_size = 0.28F,
                        .rim_color = {0.25F, 0.95F, 1.0F},
                        .rim_intensity = 1.10F,
                        .outline_color = {0.02F, 0.03F, 0.05F},
                        .outline_width = 0.14F,
                        .emission_color = Vec3{0.08F, 0.85F, 1.0F},
                        .emission_intensity = 0.45F,
                        .gi_receive_strength = 0.65F,
                    },
                },
                {
                    .id = 13,
                    .surface = AnimeShader{
                        .base_color = TextureBinding{.texture_id = 10, .uv_scale = {8.0F, 8.0F}},
                        .shadow_color = Vec3{0.42F, 0.48F, 0.64F},
                        .threshold = 0.48F,
                        .deep_shadow_color = Vec3{0.25F, 0.30F, 0.45F},
                        .shadow_softness = 0.04F,
                        .sss_intensity = 0.0F,
                        .specular_intensity = 0.15F,
                        .rim_intensity = 0.0F,
                        .outline_width = 0.0F,
                        .gi_receive_strength = 0.20F,
                    },
                },
            },
        },
        .binding = {
            .instances = {
                {.id = 1, .target = MeshBinding{.mesh_id = 1, .slices = {{0, static_cast<std::uint32_t>(sphere.indices.size() / 3), 1}}}, .transform_row_major = translate_mat_row_major(-1.70F, 0.0F, 0.0F)},
                {.id = 2, .target = MeshBinding{.mesh_id = 1, .slices = {{0, static_cast<std::uint32_t>(sphere.indices.size() / 3), 2}}}, .transform_row_major = translate_mat_row_major(0.0F, 0.0F, 0.0F)},
                {.id = 3, .target = MeshBinding{.mesh_id = 1, .slices = {{0, static_cast<std::uint32_t>(sphere.indices.size() / 3), 3}}}, .transform_row_major = translate_mat_row_major(1.70F, 0.0F, 0.0F)},
                {.id = 4, .target = MeshBinding{.mesh_id = 2, .slices = {{0, 2, 4}}}},
            },
        },
    };

    const RenderSettings settings{.width = 1920, .height = 1080, .spp = 16};
    scene.render_settings = settings;
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(settings.width) * settings.height * 4U);

    auto res = renderer.render_async(scene);
    VORTEX_TEST_CHECK(res.has_value());
    VORTEX_TEST_CHECK(res->copy_to_host(rgba.data(), rgba.size()).has_value());
    VORTEX_TEST_CHECK(save_png("output/anime_acg_showcase.png", rgba, settings.width, settings.height));

    std::cout << "vortex_anime: 1080p ACG cel-shading + Angel Ring + Hybrid PBR showcase passed\n";

    // 2. Combined Regression: 2K (2560x1440) AnimeShader + DLSS 5 GuidedNeural3D + Camera DoF + Lights + NRC
    {
        SceneData combined = scene;
        combined.binding.instances[0].object_id_aov = 301U;
        combined.binding.instances[1].object_id_aov = 302U;
        combined.binding.instances[2].object_id_aov = 303U;
        combined.binding.instances[3].object_id_aov = 304U;

        combined.scene_settings.camera.depth_of_field = {
            .enabled = true,
            .focus_distance = 4.1F,
            .f_stop = 2.8F,
            .aperture_blades = 6,
            .blade_rotation = 15.0F,
        };
        combined.scene_settings.camera.exposure_ev = 0.1F;
        combined.scene_settings.integrator = {
            .samples_per_pixel = 8,
            .bounces = {.max_bounces = 3},
            .acceleration = {.enable_nrc = true},
        };
        combined.scene_settings.dlss = {
            .enabled = true,
            .mode = DlssMode::GuidedNeural3D,
            .quality = DlssQuality::Quality,
            .controls = {
                .model_preset = DlssPreset::TransformerGen2,
                .show_debug_watermark = true,
            },
            .guided_neural_3d = {
                .style = Dlss5StylePreset::Default,
                .structure_intensity = 0.55F,
                .tone_intensity = 0.0F, // Preserve original ACG cel palette 100%
                .skin_intensity = 0.25F,
                .automask_weight = 0.90F,
                .noise_injection_strength = 0.05F,
                .artistic_intent_lock = 0.85F,
                .contact_shadow_boost = 0.40F,
                .micro_detail_synthesis = 0.35F,
                .enable_semantic_ai_mask = true,
                .use_object_id_semantics = true,
                .semantic_preservation = 0.95F,
                .bypass_object_ids = {301U}, // Left skin sphere 100% bypasses DLSS 5
            },
        };
        combined.light_pool.lights = {
            {
                .id = 401,
                .shape = AreaLight{.shape = AreaShape::Rectangle, .size_xy = {1.5F, 1.5F}, .spread_angle = 130.0F},
                .transform_row_major = translate_mat_row_major(-2.0F, 2.5F, 2.0F),
                .intensity = 10.0F,
                .use_temperature = true,
                .temperature_kelvin = 3200.0F,
                .normalize_by_area = true,
            },
            {
                .id = 402,
                .shape = LaserLight{.beam_radius = 0.12F, .divergence_angle = 1.0F},
                .transform_row_major = translate_mat_row_major(1.70F, 2.5F, 0.2F),
                .color = {0.1F, 0.95F, 1.0F},
                .intensity = 1.2F,
            },
        };

        const RenderSettings settings_2k{.width = 2560, .height = 1440, .spp = 8};
        combined.render_settings = settings_2k;
        std::vector<std::uint8_t> rgba_2k(static_cast<std::size_t>(settings_2k.width) * settings_2k.height * 4U);
        for (int f = 0; f < 3; ++f) {
            auto r2k = renderer.render_async(combined);
            VORTEX_TEST_CHECK(r2k.has_value());
            VORTEX_TEST_CHECK(r2k->copy_to_host(rgba_2k.data(), rgba_2k.size()).has_value());
        }
        VORTEX_TEST_CHECK(save_png("output/anime_dlss5_2k_faithful.png", rgba_2k, settings_2k.width, settings_2k.height));

        // 3. MultiFrameGen (4X) with camera pan on Anime + DLSS 5
        combined.scene_settings.dlss.mode = DlssMode::MultiFrameGen;
        combined.scene_settings.dlss.frame_gen = {
            .mode = MultiFrameGenMode::X4,
            .target_fps = 240,
            .frame_sub_index = 2,
            .enable_optical_flow = true,
            .reflex = ReflexMode::OnPlusBoost,
        };
        combined.scene_settings.camera.position.x = 0.08F;
        auto r_mfg = renderer.render_async(combined);
        VORTEX_TEST_CHECK(r_mfg.has_value());
        VORTEX_TEST_CHECK(r_mfg->copy_to_host(rgba_2k.data(), rgba_2k.size()).has_value());
        VORTEX_TEST_CHECK(save_png("output/anime_dlss5_2k_mfg.png", rgba_2k, settings_2k.width, settings_2k.height));

        // 4. Stateless scene-cut safety: switch back to OpenPBR scene with different assets
        auto r_cut = renderer.render_async(scene);
        VORTEX_TEST_CHECK(r_cut.has_value());
        VORTEX_TEST_CHECK(r_cut->copy_to_host(rgba.data(), rgba.size()).has_value());
    }

    std::cout << "vortex_anime: 2K Anime + DLSS 5 + Camera DoF + Lights + NRC + MFG + Cut regression passed\n";
    return 0;
}
