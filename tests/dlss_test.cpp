#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <cmath>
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

vortex::TextureAsset make_checker_texture(vortex::Id id, std::uint32_t size = 128) {
    vortex::TextureAsset tex{};
    tex.id = id;
    tex.width = size;
    tex.height = size;
    tex.format = vortex::PixelFormat::RGBA8_SRGB;
    tex.color_space = vortex::ColorSpace::SRGB;
    tex.pixels.resize(static_cast<std::size_t>(size) * size * 4);
    for (std::uint32_t y = 0; y < size; ++y) {
        for (std::uint32_t x = 0; x < size; ++x) {
            const bool dark = (((x / 16U) + (y / 16U)) & 1U) == 0U;
            const std::uint8_t c = dark ? 48U : 220U;
            const std::size_t idx = (static_cast<std::size_t>(y) * size + x) * 4;
            tex.pixels[idx + 0] = std::byte{c};
            tex.pixels[idx + 1] = std::byte{c};
            tex.pixels[idx + 2] = std::byte{static_cast<std::uint8_t>(dark ? 56U : 210U)};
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

vortex::TextureAsset load_texture_2k(
    vortex::Id id,
    const char* filename,
    vortex::ColorSpace cs) {
    vortex::TextureAsset tex{};
    tex.id = id;
    tex.color_space = cs;
    tex.format = (cs == vortex::ColorSpace::SRGB)
        ? vortex::PixelFormat::RGBA8_SRGB
        : vortex::PixelFormat::RGBA8_UNorm;

    std::filesystem::path p = std::filesystem::path("assets/textures") / filename;
    if (!std::filesystem::exists(p)) {
        p = std::filesystem::path("/home/friendships666/data/project/vortex/assets/textures") / filename;
    }
    int w = 0, h = 0, ch = 0;
    stbi_uc* data = stbi_load(p.c_str(), &w, &h, &ch, 4);
    if (data != nullptr && w > 0 && h > 0) {
        tex.width = static_cast<std::uint32_t>(w);
        tex.height = static_cast<std::uint32_t>(h);
        const std::size_t bytes = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4U;
        tex.pixels.resize(bytes);
        std::memcpy(tex.pixels.data(), data, bytes);
        stbi_image_free(data);
    } else {
        tex.width = 4;
        tex.height = 4;
        tex.pixels.assign(64, std::byte{128});
    }
    return tex;
}

} // namespace

int main() {
    using namespace vortex;

    std::filesystem::create_directories("output");
    OptixRenderer renderer;

    MeshAsset sphere = make_sphere(1, 0.75F, 32, 64);
    MeshAsset floor_quad = make_quad(
        2,
        {-6.0F, -0.75F, -6.0F},
        {-6.0F, -0.75F, 6.0F},
        {6.0F, -0.75F, 6.0F},
        {6.0F, -0.75F, -6.0F},
        {0.0F, 1.0F, 0.0F});
    TextureAsset checker = make_checker_texture(100);

    SceneData scene{
        .scene_settings = {
            .camera = {
                .position = {0.0F, 0.65F, 3.4F},
                .target = {0.0F, -0.1F, 0.0F},
                .vertical_fov = 40.0F,
            },
            .dlss = {
                .enabled = true,
                .mode = DlssMode::SuperResolution,
                .quality = DlssQuality::Quality,
            },
            .environment = {
                .kind = EnvironmentKind::PhysicalSky,
                .intensity = 1.0F,
                .physical_sky = {
                    .sun_elevation = 32.0F,
                    .sun_azimuth = -35.0F,
                    .sun_intensity = 2.5F,
                },
            },
            .integrator = {
                .samples_per_pixel = 4,
                .bounces = {.max_bounces = 3},
            },
        },
        .resource_pool = {
            .meshes = {sphere, floor_quad},
            .textures = {checker},
        },
        .art_pool = {
            .profiles = {
                {.id = 10, .surface_id = 20},
                {.id = 11, .surface_id = 21},
            },
            .surfaces = {
                {
                    .id = 20,
                    .surface = OpenPbrShader{
                        .base_color = Vec3{0.85F, 0.62F, 0.25F},
                        .base_metalness = 0.85F,
                        .specular_roughness = 0.18F,
                    },
                },
                {
                    .id = 21,
                    .surface = OpenPbrShader{
                        .base_color = TextureBinding{.texture_id = 100, .uv_scale = {6.0F, 6.0F}},
                        .specular_roughness = 0.45F,
                    },
                },
            },
        },
        .binding = {
            .instances = {
                {
                    .id = 1,
                    .target = MeshBinding{
                        .mesh_id = 1,
                        .slices = {{.first_triangle = 0, .triangle_count = static_cast<std::uint32_t>(sphere.indices.size() / 3), .art_profile_id = 10}},
                    },
                    .transform_row_major = translate_mat_row_major(-0.85F, 0.0F, 0.0F),
                },
                {
                    .id = 2,
                    .target = MeshBinding{
                        .mesh_id = 1,
                        .slices = {{.first_triangle = 0, .triangle_count = static_cast<std::uint32_t>(sphere.indices.size() / 3), .art_profile_id = 10}},
                    },
                    .transform_row_major = translate_mat_row_major(0.85F, 0.0F, 0.0F),
                },
                {
                    .id = 3,
                    .target = MeshBinding{
                        .mesh_id = 2,
                        .slices = {{.first_triangle = 0, .triangle_count = 2, .art_profile_id = 11}},
                    },
                },
            },
        },
    };

    const RenderSettings settings{.width = 640, .height = 360, .spp = 4};
    scene.render_settings = settings;

    // 1. Verify require_vulkan_interop guard without external_target
    {
        SceneData guard_scene = scene;
        guard_scene.scene_settings.dlss.controls.require_vulkan_interop = true;
        auto res = renderer.render_async(guard_scene);
        VORTEX_TEST_CHECK(!res.has_value());
        VORTEX_TEST_CHECK(res.error().code == ErrorCode::InvalidScene);
    }

    // 2. Test all DlssQuality modes with SuperResolution
    const DlssQuality qualities[] = {
        DlssQuality::DLAA,
        DlssQuality::Quality,
        DlssQuality::Balanced,
        DlssQuality::Performance,
        DlssQuality::UltraPerformance,
        DlssQuality::CustomScale,
    };
    for (DlssQuality q : qualities) {
        scene.scene_settings.dlss.quality = q;
        scene.scene_settings.dlss.temporal.custom_render_scale = 0.6F;
        auto res = renderer.render_async(scene);
        VORTEX_TEST_CHECK(res.has_value());
        res->wait();
        VORTEX_TEST_CHECK(res->image().width == settings.width);
        VORTEX_TEST_CHECK(res->image().height == settings.height);
    }

    // 3. Multi-frame temporal sequence with RayReconstruction + camera pan + jitter (history is 100% automatic)
    scene.scene_settings.dlss.mode = DlssMode::RayReconstruction;
    scene.scene_settings.dlss.quality = DlssQuality::Performance;
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(settings.width) * settings.height * 4U);
    for (int f = 0; f < 4; ++f) {
        scene.scene_settings.camera.position.x = -0.15F + 0.05F * static_cast<float>(f);
        auto res = renderer.render_async(scene);
        VORTEX_TEST_CHECK(res.has_value());
        VORTEX_TEST_CHECK(res->copy_to_host(rgba.data(), rgba.size()).has_value());
    }
    VORTEX_TEST_CHECK(save_png("output/dlss_rayrecon_4frames.png", rgba, settings.width, settings.height));

    // 4. NeuralRendering + Preset K + BF16 + debug watermark
    scene.scene_settings.dlss.mode = DlssMode::NeuralRendering;
    scene.scene_settings.dlss.quality = DlssQuality::Quality;
    scene.scene_settings.dlss.controls.model_preset = DlssPreset::K;
    scene.scene_settings.dlss.controls.show_debug_watermark = true;
    scene.scene_settings.dlss.controls.auto_exposure = true;
    scene.scene_settings.dlss.controls.pre_exposure = 1.0F;
    scene.scene_settings.dlss.neural_rendering = {
        .neural_strength = 1.1F,
        .lock_geometry_edges = true,
        .feed_material_buffers = true,
        .temporal_consistency = true,
        .precision = NeuralPrecision::BF16,
    };
    {
        auto res = renderer.render_async(scene);
        VORTEX_TEST_CHECK(res.has_value());
        VORTEX_TEST_CHECK(res->copy_to_host(rgba.data(), rgba.size()).has_value());
        VORTEX_TEST_CHECK(save_png("output/dlss_neural_watermark.png", rgba, settings.width, settings.height));
    }

    // 5. DLSS 5 GuidedNeural3D: 4-Layer Control (Cinema + Structure/Tone split + Skin/Noise + Bypass Mask)
    scene.scene_settings.integrator.acceleration.enable_nrc = true;
    scene.binding.instances[0].object_id_aov = 101U;
    scene.binding.instances[1].object_id_aov = 102U;
    scene.binding.instances[2].object_id_aov = 103U;
    scene.scene_settings.dlss.mode = DlssMode::GuidedNeural3D;
    scene.scene_settings.dlss.quality = DlssQuality::Quality;
    scene.scene_settings.dlss.controls.model_preset = DlssPreset::TransformerGen2;
    scene.scene_settings.dlss.controls.show_debug_watermark = true;
    scene.scene_settings.dlss.neural_rendering.precision = NeuralPrecision::FP16;
    scene.scene_settings.dlss.guided_neural_3d = {
        .style = Dlss5StylePreset::Cinema,
        .structure_intensity = 0.85F,
        .tone_intensity = 0.75F,
        .skin_intensity = 0.35F,
        .automask_weight = 0.85F,
        .noise_injection_strength = 0.20F,
        .artistic_intent_lock = 0.75F,
        .contact_shadow_boost = 0.65F,
        .micro_detail_synthesis = 0.65F,
        .enable_semantic_ai_mask = true,
        .use_object_id_semantics = true,
        .semantic_preservation = 0.92F,
        .bypass_object_ids = {101U}, // Left sphere bypasses DLSS 5 100%, right sphere & floor enhanced
    };
    {
        auto res = renderer.render_async(scene);
        VORTEX_TEST_CHECK(res.has_value());
        VORTEX_TEST_CHECK(res->copy_to_host(rgba.data(), rgba.size()).has_value());
        VORTEX_TEST_CHECK(save_png("output/dlss5_guided_neural_3d.png", rgba, settings.width, settings.height));
    }

    // 6. DLSS MultiFrameGen (4X) intermediate frame synthesis
    scene.scene_settings.dlss.mode = DlssMode::MultiFrameGen;
    scene.scene_settings.dlss.guided_neural_3d.bypass_object_ids.clear();
    scene.scene_settings.dlss.frame_gen = {
        .mode = MultiFrameGenMode::X4,
        .target_fps = 240,
        .frame_sub_index = 2,
        .enable_optical_flow = true,
        .reflex = ReflexMode::OnPlusBoost,
    };
    scene.scene_settings.camera.position.x = 0.25F;
    {
        auto res = renderer.render_async(scene);
        VORTEX_TEST_CHECK(res.has_value());
        VORTEX_TEST_CHECK(res->copy_to_host(rgba.data(), rgba.size()).has_value());
        VORTEX_TEST_CHECK(save_png("output/dlss_mfg_x4_sub2.png", rgba, settings.width, settings.height));
    }

    // 7. DLSS 5 + AI Gen (StyleTransfer conditioned on 3D depth/normal/albedo)
    scene.scene_settings.dlss.mode = DlssMode::GuidedNeural3D;
    scene.scene_settings.dlss.frame_gen.mode = MultiFrameGenMode::Off;
    scene.scene_settings.dlss.frame_gen.frame_sub_index = 0;
    scene.scene_settings.camera.position.x = 0.0F;
    scene.scene_settings.ai_gen = {
        .enabled = true,
        .mode = AiGenMode::StyleTransfer,
        .denoise_strength = 0.65F,
        .guidance_scale = 7.5F,
        .depth_control_weight = 0.9F,
        .normal_control_weight = 0.9F,
        .albedo_control_weight = 0.7F,
        .style_tint = {1.12F, 0.98F, 0.88F},
        .style_contrast = 1.15F,
        .seed = 2026,
        .temporal_coherence = true,
    };
    {
        auto res = renderer.render_async(scene);
        VORTEX_TEST_CHECK(res.has_value());
        VORTEX_TEST_CHECK(res->copy_to_host(rgba.data(), rgba.size()).has_value());
        VORTEX_TEST_CHECK(save_png("output/dlss5_aigen_stylized.png", rgba, settings.width, settings.height));
    }

    // 8. Drastic scene & asset change WITHOUT manual reset_history (stateless safety check)
    {
        MeshAsset big_cube_tri = make_quad(
            999,
            {-1.5F, -1.5F, 0.0F},
            {1.5F, -1.5F, 0.0F},
            {1.5F, 1.5F, 0.0F},
            {-1.5F, 1.5F, 0.0F},
            {0.0F, 0.0F, 1.0F});
        SceneData completely_different_scene{
            .scene_settings = {
                .camera = {
                    .position = {0.0F, 0.2F, 4.5F},
                    .target = {0.0F, 0.0F, 0.0F},
                    .vertical_fov = 60.0F,
                },
                .dlss = {
                    .enabled = true,
                    .mode = DlssMode::GuidedNeural3D,
                    .quality = DlssQuality::Performance,
                    .controls = {.show_debug_watermark = true},
                },
                .environment = {
                    .kind = EnvironmentKind::ConstantColor,
                    .background_color = {0.1F, 0.25F, 0.55F},
                },
                .integrator = {.samples_per_pixel = 2, .bounces = {.max_bounces = 2}, .acceleration = {.enable_nrc = true}},
            },
            .resource_pool = {.meshes = {big_cube_tri}},
            .art_pool = {
                .profiles = {{.id = 50, .surface_id = 60}},
                .surfaces = {{.id = 60, .surface = OpenPbrShader{.base_color = Vec3{0.9F, 0.15F, 0.2F}}}},
            },
            .binding = {
                .instances = {{
                    .id = 77,
                    .target = MeshBinding{.mesh_id = 999, .slices = {{.first_triangle = 0, .triangle_count = 2, .art_profile_id = 50}}},
                    .object_id_aov = 77U,
                }},
            },
            .light_pool = {.lights = {{.id = 88, .shape = DirectionalLight{}, .intensity = 2.0F}}},
            .render_settings = settings,
        };
        auto res = renderer.render_async(completely_different_scene);
        VORTEX_TEST_CHECK(res.has_value());
        VORTEX_TEST_CHECK(res->copy_to_host(rgba.data(), rgba.size()).has_value());
    }

    std::cout << "vortex_dlss: all DLSS 4/4.5/5, MFG, NRC, AI Gen, and stateless cut-reset tests passed\n";

    // 9. 2K (2560x1440) Real PBR Showcase: Rusty Metal, Wood, Leather + Cobblestone Floor
    //    Compare Native 2K (DLSS Off) vs DLSS 5 GuidedNeural3D (Quality)
    {
        MeshAsset hi_sphere = make_sphere(501, 0.75F, 64, 128);
        // Generate smooth tangents along +theta for normal-mapped spheres
        hi_sphere.tangents.reserve(hi_sphere.positions.size());
        for (const auto& pos : hi_sphere.positions) {
            const float len_xz = std::sqrt(pos.x * pos.x + pos.z * pos.z);
            if (len_xz > 1.0e-5F) {
                hi_sphere.tangents.push_back({-pos.z / len_xz, 0.0F, pos.x / len_xz, 1.0F});
            } else {
                hi_sphere.tangents.push_back({1.0F, 0.0F, 0.0F, 1.0F});
            }
        }
        MeshAsset hi_floor = make_quad(
            502,
            {-8.0F, -0.75F, -8.0F},
            {-8.0F, -0.75F, 8.0F},
            {8.0F, -0.75F, 8.0F},
            {8.0F, -0.75F, -8.0F},
            {0.0F, 1.0F, 0.0F});

        SceneData showcase_2k{
            .scene_settings = {
                .camera = {
                    .position = {0.0F, 0.85F, 4.2F},
                    .target = {0.0F, -0.05F, 0.0F},
                    .vertical_fov = 38.0F,
                },
                .denoiser = {
                    .enabled = true,
                    .backend = DenoiserBackend::OptiX,
                },
                .dlss = {
                    .enabled = false,
                    .mode = DlssMode::Off,
                },
                .environment = {
                    .kind = EnvironmentKind::PhysicalSky,
                    .intensity = 1.0F,
                    .physical_sky = {
                        .sun_elevation = 28.0F,
                        .sun_azimuth = -38.0F,
                        .sun_intensity = 2.6F,
                    },
                },
                .integrator = {
                    .samples_per_pixel = 16,
                    .bounces = {.max_bounces = 4},
                    .acceleration = {.enable_nrc = true},
                },
            },
            .resource_pool = {
                .meshes = {hi_sphere, hi_floor},
                .textures = {
                    load_texture_2k(1001, "rusty_metal_diff.jpg", ColorSpace::SRGB),
                    load_texture_2k(1002, "rusty_metal_nor.jpg", ColorSpace::Linear),
                    load_texture_2k(1003, "rusty_metal_rough.jpg", ColorSpace::Linear),
                    load_texture_2k(1011, "wood_diff.jpg", ColorSpace::SRGB),
                    load_texture_2k(1012, "wood_nor.jpg", ColorSpace::Linear),
                    load_texture_2k(1013, "wood_rough.jpg", ColorSpace::Linear),
                    load_texture_2k(1021, "leather_diff.jpg", ColorSpace::SRGB),
                    load_texture_2k(1022, "leather_nor.jpg", ColorSpace::Linear),
                    load_texture_2k(1023, "leather_rough.jpg", ColorSpace::Linear),
                    load_texture_2k(1031, "cobble_diff.jpg", ColorSpace::SRGB),
                    load_texture_2k(1032, "cobble_nor.jpg", ColorSpace::Linear),
                    load_texture_2k(1033, "cobble_rough.jpg", ColorSpace::Linear),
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
                    {
                        .id = 1,
                        .target = MeshBinding{
                            .mesh_id = 501,
                            .slices = {{.first_triangle = 0, .triangle_count = static_cast<std::uint32_t>(hi_sphere.indices.size() / 3), .art_profile_id = 1}},
                        },
                        .transform_row_major = translate_mat_row_major(-1.75F, 0.0F, 0.0F),
                        .object_id_aov = 201U,
                    },
                    {
                        .id = 2,
                        .target = MeshBinding{
                            .mesh_id = 501,
                            .slices = {{.first_triangle = 0, .triangle_count = static_cast<std::uint32_t>(hi_sphere.indices.size() / 3), .art_profile_id = 2}},
                        },
                        .transform_row_major = translate_mat_row_major(0.0F, 0.0F, 0.0F),
                        .object_id_aov = 202U,
                    },
                    {
                        .id = 3,
                        .target = MeshBinding{
                            .mesh_id = 501,
                            .slices = {{.first_triangle = 0, .triangle_count = static_cast<std::uint32_t>(hi_sphere.indices.size() / 3), .art_profile_id = 3}},
                        },
                        .transform_row_major = translate_mat_row_major(1.75F, 0.0F, 0.0F),
                        .object_id_aov = 203U,
                    },
                    {
                        .id = 4,
                        .target = MeshBinding{
                            .mesh_id = 502,
                            .slices = {{.first_triangle = 0, .triangle_count = 2, .art_profile_id = 4}},
                        },
                        .object_id_aov = 204U,
                    },
                },
            },
        };

        const RenderSettings settings_2k{.width = 2560, .height = 1440, .spp = 16};
        showcase_2k.render_settings = settings_2k;
        std::vector<std::uint8_t> rgba_2k(static_cast<std::size_t>(settings_2k.width) * settings_2k.height * 4U);

        // Native 2K (DLSS Off)
        {
            auto res = renderer.render_async(showcase_2k);
            VORTEX_TEST_CHECK(res.has_value());
            VORTEX_TEST_CHECK(res->copy_to_host(rgba_2k.data(), rgba_2k.size()).has_value());
            VORTEX_TEST_CHECK(save_png("output/dlss5_2k_native_off.png", rgba_2k, settings_2k.width, settings_2k.height));
        }

        // DLSS 5 GuidedNeural3D (2K Quality, 8 spp, 3 temporal warmup frames)
        showcase_2k.scene_settings.dlss = {
            .enabled = true,
            .mode = DlssMode::GuidedNeural3D,
            .quality = DlssQuality::Quality,
            .controls = {
                .model_preset = DlssPreset::TransformerGen2,
                .show_debug_watermark = true,
            },
            .guided_neural_3d = {
                .style = Dlss5StylePreset::Natural,
                .structure_intensity = 0.75F,
                .tone_intensity = 0.25F,
                .skin_intensity = 0.35F,
                .automask_weight = 0.85F,
                .noise_injection_strength = 0.12F,
                .artistic_intent_lock = 0.80F,
                .contact_shadow_boost = 0.45F,
                .micro_detail_synthesis = 0.55F,
                .enable_semantic_ai_mask = true,
                .use_object_id_semantics = true,
                .semantic_preservation = 0.92F,
            },
        };
        const RenderSettings settings_2k_dlss{.width = 2560, .height = 1440, .spp = 8};
        showcase_2k.render_settings = settings_2k_dlss;
        for (int f = 0; f < 3; ++f) {
            auto res = renderer.render_async(showcase_2k);
            VORTEX_TEST_CHECK(res.has_value());
            VORTEX_TEST_CHECK(res->copy_to_host(rgba_2k.data(), rgba_2k.size()).has_value());
        }
        VORTEX_TEST_CHECK(save_png("output/dlss5_2k_guided_quality.png", rgba_2k, settings_2k.width, settings_2k.height));

        // 10. High Creative Freedom DLSS 5 (low artistic_intent_lock, Cinema tone, high structure/micro-detail)
        showcase_2k.scene_settings.dlss.guided_neural_3d = {
            .style = Dlss5StylePreset::Cinema,
            .structure_intensity = 1.45F,
            .tone_intensity = 1.15F,
            .skin_intensity = 0.55F,
            .automask_weight = 0.85F,
            .noise_injection_strength = 0.22F,
            .artistic_intent_lock = 0.15F,
            .contact_shadow_boost = 1.25F,
            .micro_detail_synthesis = 1.35F,
            .enable_semantic_ai_mask = true,
            .use_object_id_semantics = true,
            .semantic_preservation = 0.90F,
        };
        for (int f = 0; f < 3; ++f) {
            auto res = renderer.render_async(showcase_2k);
            VORTEX_TEST_CHECK(res.has_value());
            VORTEX_TEST_CHECK(res->copy_to_host(rgba_2k.data(), rgba_2k.size()).has_value());
        }
        VORTEX_TEST_CHECK(save_png("output/dlss5_2k_creative_cinema.png", rgba_2k, settings_2k.width, settings_2k.height));
        std::cout << "vortex_dlss: 2K (2560x1440) Native vs DLSS 5 GuidedNeural3D & Creative Cinema showcase rendered\n";
    }
    return 0;
}
