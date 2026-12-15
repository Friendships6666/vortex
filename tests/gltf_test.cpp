#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>
#include <expected>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>
#include <variant>
#include <string>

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
    vortex::Vec3 n,
    std::vector<vortex::Vec4> colors = {}) {
    return vortex::MeshAsset{
        .id = id,
        .positions = {p0, p1, p2, p3},
        .normals = {n, n, n, n},
        .tangents = {{1.0F, 0.0F, 0.0F, 1.0F}, {1.0F, 0.0F, 0.0F, 1.0F}, {1.0F, 0.0F, 0.0F, 1.0F}, {1.0F, 0.0F, 0.0F, 1.0F}},
        .uv_sets = {{{0.0F, 0.0F}, {0.0F, 1.0F}, {1.0F, 1.0F}, {1.0F, 0.0F}}},
        .colors = std::move(colors),
        .indices = {0, 1, 2, 0, 2, 3},
    };
}

vortex::MeshAsset make_sphere(vortex::Id id, float radius, std::uint32_t rings = 24, std::uint32_t slices = 48) {
    vortex::MeshAsset m{.id = id};
    constexpr float kPi = 3.14159265F;
    for (std::uint32_t r = 0; r <= rings; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(rings);
        const float phi = v * kPi;
        for (std::uint32_t s = 0; s <= slices; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(slices);
            const float theta = u * 2.0F * kPi;
            const float x = std::sin(phi) * std::cos(theta);
            const float y = std::cos(phi);
            const float z = std::sin(phi) * std::sin(theta);
            m.positions.push_back({x * radius, y * radius, z * radius});
            m.normals.push_back({x, y, z});
            m.tangents.push_back({-std::sin(theta), 0.0F, std::cos(theta), 1.0F});
            if (m.uv_sets.empty()) {
                m.uv_sets.resize(1);
            }
            m.uv_sets[0].push_back({u, v});
        }
    }
    const std::uint32_t stride = slices + 1U;
    for (std::uint32_t r = 0; r < rings; ++r) {
        for (std::uint32_t s = 0; s < slices; ++s) {
            const std::uint32_t a = r * stride + s;
            const std::uint32_t b = a + stride;
            m.indices.push_back(a);
            m.indices.push_back(b);
            m.indices.push_back(a + 1U);
            m.indices.push_back(a + 1U);
            m.indices.push_back(b);
            m.indices.push_back(b + 1U);
        }
    }
    return m;
}

vortex::Mat4 translate_mat_row_major(float tx, float ty, float tz) {
    vortex::Mat4 mat_row_major{};
    mat_row_major.row_major_values[3] = tx;
    mat_row_major.row_major_values[7] = ty;
    mat_row_major.row_major_values[11] = tz;
    return mat_row_major;
}

vortex::TextureAsset make_cutout_leaf_tex(vortex::Id id) {
    constexpr std::uint32_t W = 128;
    constexpr std::uint32_t H = 128;
    vortex::TextureAsset t{
        .id = id,
        .width = W,
        .height = H,
        .format = vortex::PixelFormat::RGBA8_UNorm,
        .color_space = vortex::ColorSpace::SRGB,
        .wrap_u = vortex::WrapMode::Clamp,
        .wrap_v = vortex::WrapMode::Clamp,
        .filter = vortex::FilterMode::Linear,
    };
    t.pixels.resize(W * H * 4U);
    for (std::uint32_t y = 0; y < H; ++y) {
        for (std::uint32_t x = 0; x < W; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) / static_cast<float>(W) * 2.0F - 1.0F;
            const float v = (static_cast<float>(y) + 0.5F) / static_cast<float>(H) * 2.0F - 1.0F;
            const float leaf_dist = (u * u) * 2.2F + (v * v) * 0.85F;
            const bool inside = leaf_dist < 0.72F && (std::abs(u) > 0.08F || v > -0.8F);
            const std::size_t idx = (static_cast<std::size_t>(y) * W + x) * 4U;
            t.pixels[idx + 0] = static_cast<std::byte>(inside ? 56 : 0);
            t.pixels[idx + 1] = static_cast<std::byte>(inside ? 185 : 0);
            t.pixels[idx + 2] = static_cast<std::byte>(inside ? 68 : 0);
            t.pixels[idx + 3] = static_cast<std::byte>(inside ? 255 : 0);
        }
    }
    return t;
}

vortex::TextureAsset make_orm_nearest_tex(vortex::Id id) {
    constexpr std::uint32_t W = 8;
    constexpr std::uint32_t H = 8;
    vortex::TextureAsset t{
        .id = id,
        .width = W,
        .height = H,
        .format = vortex::PixelFormat::RGBA8_UNorm,
        .color_space = vortex::ColorSpace::Linear,
        .wrap_u = vortex::WrapMode::Repeat,
        .wrap_v = vortex::WrapMode::Repeat,
        .filter = vortex::FilterMode::Nearest,
    };
    t.pixels.resize(W * H * 4U);
    for (std::uint32_t y = 0; y < H; ++y) {
        for (std::uint32_t x = 0; x < W; ++x) {
            const bool odd = ((x + y) & 1U) != 0U;
            const std::size_t idx = (static_cast<std::size_t>(y) * W + x) * 4U;
            // R=Occlusion, G=Roughness, B=Metalness
            t.pixels[idx + 0] = static_cast<std::byte>(odd ? 90 : 255);
            t.pixels[idx + 1] = static_cast<std::byte>(odd ? 210 : 50);
            t.pixels[idx + 2] = static_cast<std::byte>(odd ? 40 : 230);
            t.pixels[idx + 3] = static_cast<std::byte>(255);
        }
    }
    return t;
}

vortex::TextureAsset make_bump_normal_tex(vortex::Id id) {
    constexpr std::uint32_t W = 64;
    constexpr std::uint32_t H = 64;
    vortex::TextureAsset t{
        .id = id,
        .width = W,
        .height = H,
        .format = vortex::PixelFormat::RGBA8_UNorm,
        .color_space = vortex::ColorSpace::Linear,
        .wrap_u = vortex::WrapMode::Repeat,
        .wrap_v = vortex::WrapMode::Repeat,
        .filter = vortex::FilterMode::Linear,
    };
    t.pixels.resize(W * H * 4U);
    for (std::uint32_t y = 0; y < H; ++y) {
        for (std::uint32_t x = 0; x < W; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(W) * 6.2831853F * 4.0F;
            const float v = static_cast<float>(y) / static_cast<float>(H) * 6.2831853F * 4.0F;
            const float nx = std::sin(u) * 0.35F;
            const float ny = std::cos(v) * 0.35F;
            const float nz = std::sqrt(std::max(0.01F, 1.0F - nx * nx - ny * ny));
            const std::size_t idx = (static_cast<std::size_t>(y) * W + x) * 4U;
            t.pixels[idx + 0] = static_cast<std::byte>(static_cast<std::uint8_t>((nx * 0.5F + 0.5F) * 255.0F));
            t.pixels[idx + 1] = static_cast<std::byte>(static_cast<std::uint8_t>((ny * 0.5F + 0.5F) * 255.0F));
            t.pixels[idx + 2] = static_cast<std::byte>(static_cast<std::uint8_t>((nz * 0.5F + 0.5F) * 255.0F));
            t.pixels[idx + 3] = static_cast<std::byte>(255);
        }
    }
    return t;
}

bool save_png(const char* path, const std::vector<std::uint8_t>& rgba, std::uint32_t w, std::uint32_t h) {
    return stbi_write_png(path, static_cast<int>(w), static_cast<int>(h), 4, rgba.data(), static_cast<int>(w * 4U)) != 0;
}

} // namespace

#include "gltf_tangent_regression.hpp"

int main() {
    using namespace vortex;
    std::filesystem::create_directories("output");
    const char* probe_ir = std::getenv("VORTEX_HELMET_NORMAL_IR");
    OptixRenderer renderer(probe_ir == nullptr ? "" : probe_ir);

    const char* compare = std::getenv("VORTEX_HELMET_COMPARE");
    const char* amber_compare = std::getenv("VORTEX_AMBER_COMPARE");
    const bool amber = amber_compare != nullptr && std::string_view(amber_compare) == "1";
    const char* sofa_compare = std::getenv("VORTEX_SOFA_COMPARE");
    const bool sofa = sofa_compare != nullptr && std::string_view(sofa_compare) == "1";
    const char* shared_sky = std::getenv("VORTEX_SOFA_SHARED_SKY");
    const bool sofa_sky = sofa && shared_sky != nullptr && std::string_view(shared_sky) == "1";
    const char* first_surface = std::getenv("VORTEX_SOFA_HDRI_FIRST_SURFACE");
    const bool sofa_first_surface = sofa_sky && first_surface != nullptr && std::string_view(first_surface) == "1";
    VORTEX_TEST_CHECK(!sofa_first_surface || probe_ir == nullptr);
    const char* direct = std::getenv("VORTEX_SOFA_DIRECT");
    const bool sofa_direct = sofa && direct != nullptr && std::string_view(direct) == "1";
    VORTEX_TEST_CHECK(!(sofa_sky && sofa_direct));
    if (sofa || amber || (compare != nullptr && std::string_view(compare) == "1")) {
        const std::string name = sofa ? "SheenWoodLeatherSofa" : amber ? "MosquitoInAmber" : "DamagedHelmet";
        const auto asset = "assets/gltf/" + name + ".glb";
        const auto asset_path = std::filesystem::path(asset);
        auto loaded = load_gltf_file((std::filesystem::exists(asset_path) ? asset_path : ".." / asset_path).string());
        VORTEX_TEST_CHECK(loaded.has_value());
        auto& helmet = *loaded;
        helmet.render_settings = {.width = 960, .height = 540, .spp = 64};
        helmet.scene_settings.denoiser.enabled = false;
        helmet.scene_settings.integrator.bounces = {.max_bounces = 6, .diffuse_bounces = 6,
            .glossy_bounces = 6, .transmission_bounces = 6, .volume_bounces = 6,
            .transparent_max_bounces = 6};
        helmet.scene_settings.environment = {
            .kind = EnvironmentKind::ConstantColor, .background_color = {0.5F, 0.5F, 0.5F},
        };
        if (sofa_sky) {
            constexpr std::uint32_t width = 4096, height = 2048;
            constexpr std::streamsize bytes = static_cast<std::streamsize>(width) * height * 4 * sizeof(float);
            const auto sky = std::filesystem::path("output/cycles_sky_vortex_uv.rgba32f");
            std::ifstream file(std::filesystem::exists(sky) ? sky : ".." / sky, std::ios::binary | std::ios::ate);
            VORTEX_TEST_CHECK(file.is_open() && file.tellg() == bytes);
            Id texture_id = 1;
            for (const auto& texture : helmet.resource_pool.textures) texture_id = std::max(texture_id, texture.id + 1);
            TextureAsset sky_texture{.id = texture_id, .width = width, .height = height,
                .format = PixelFormat::RGBA32F, .color_space = ColorSpace::Linear, .wrap_v = WrapMode::Clamp,
                .pixels = std::vector<std::byte>(bytes)};
            file.seekg(0);
            VORTEX_TEST_CHECK(file.read(reinterpret_cast<char*>(sky_texture.pixels.data()), bytes));
            helmet.resource_pool.textures.push_back(std::move(sky_texture));
            helmet.scene_settings.environment = {.kind = EnvironmentKind::HdriMap, .hdri = {.texture_id = texture_id}};
            helmet.scene_settings.integrator.clamping.clamp_indirect = 0.0F;
            helmet.render_settings.spp = 512;
            if (sofa_first_surface) helmet.scene_settings.integrator.bounces.max_bounces = 1;
        }
        helmet.light_pool.lights.clear();
        if (sofa_direct) {
            helmet.scene_settings.environment.background_color = {};
            helmet.scene_settings.integrator.bounces.max_bounces = 1;
            helmet.render_settings.spp = 128;
            helmet.light_pool.lights.push_back({
                .id = 1, .shape = DirectionalLight{.angular_diameter = 0.0F},
                .transform_row_major = Mat4{{1, 0, 0, 0, 0, 0.8F, 0.6F, 0, 0, -0.6F, 0.8F, 0, 0, 0, 0, 1}},
            });
        }
        const char* ablation = std::getenv("VORTEX_HELMET_ABLATION");
        const std::string_view mode = ablation == nullptr ? "" : ablation;
        VORTEX_TEST_CHECK(mode.empty() || mode == "normal" || mode == "ao" || mode == "emission" || mode == "metallic" || mode == "flip_normal_y" || mode == "flip_normal_x" ||
                          (sofa && (mode == "sheen" || mode == "fringe_two_sided")));
        if (probe_ir != nullptr) {
            helmet.scene_settings.integrator.kind = IntegratorKind::DebugNormal;
            helmet.scene_settings.integrator.clamping.sample_jitter = 0.0F;
        }
        if (mode == "flip_normal_y" || mode == "flip_normal_x") {
            for (auto& mesh : helmet.resource_pool.meshes) {
                for (auto& t : mesh.tangents) {
                    t.w = -t.w;
                    if (mode == "flip_normal_x") { t.x = -t.x; t.y = -t.y; t.z = -t.z; }
                }
            }
        }
        for (auto& surface : helmet.art_pool.surfaces) {
            if (auto* pbr = std::get_if<OpenPbrShader>(&surface.surface)) {
                if (mode == "normal") pbr->normal_map = {};
                if (mode == "ao") pbr->occlusion_strength = 0.0F;
                if (mode == "emission") pbr->emission_luminance = 0.0F;
                if (mode == "metallic") pbr->base_metalness = 0.0F;
                if (mode == "sheen") pbr->fuzz_weight = 0.0F;
                if (mode == "fringe_two_sided" && pbr->alpha_mode == AlphaMode::Blend) pbr->double_sided = true;
            }
        }
        const auto& camera = helmet.scene_settings.camera;
        std::cout << "[Vortex] Camera Y-up: position=" << camera.position.x << ',' << camera.position.y << ',' << camera.position.z
                  << " target=" << camera.target.x << ',' << camera.target.y << ',' << camera.target.z
                  << " vertical FOV=" << camera.vertical_fov << '\n';
        std::vector<std::uint8_t> pixels(static_cast<std::size_t>(960) * 540 * 4);
        auto receipt = renderer.render_async(helmet);
        VORTEX_TEST_CHECK(receipt.has_value());
        VORTEX_TEST_CHECK(receipt->copy_to_host(pixels.data(), pixels.size()).has_value());
        auto output = "output/vortex_" + name + "_controlled";
        if (sofa_sky) output += "_shared_sky";
        if (sofa_first_surface) output += "_first_surface";
        if (sofa_direct) output += "_direct";
        if (probe_ir != nullptr) output += "_world_normal";
        if (!mode.empty()) output += "_" + std::string(mode);
        output += ".png";
        VORTEX_TEST_CHECK(save_png(output.c_str(), pixels, 960, 540));
        std::cout << "[Vortex] Controlled " << name
                  << " (960x540, " << helmet.render_settings.spp << " spp): " << output << '\n';
        return 0;
    }

    if (test_gltf_tangents(renderer) != 0 || test_hdri_alpha_interaction(renderer) != 0) return 1;

    MeshAsset floor_quad = make_quad(
        1,
        {-6.0F, -0.8F, -6.0F},
        {-6.0F, -0.8F, 6.0F},
        {6.0F, -0.8F, 6.0F},
        {6.0F, -0.8F, -6.0F},
        {0.0F, 1.0F, 0.0F});

    // 1. Vertex Color (COLOR_0) rainbow quad
    MeshAsset vcolor_quad = make_quad(
        2,
        {-0.65F, -0.65F, 0.0F},
        {-0.65F, 0.65F, 0.0F},
        {0.65F, 0.65F, 0.0F},
        {0.65F, -0.65F, 0.0F},
        {0.0F, 0.0F, 1.0F},
        {
            {1.0F, 0.15F, 0.15F, 1.0F},
            {0.15F, 1.0F, 0.25F, 1.0F},
            {0.15F, 0.35F, 1.0F, 1.0F},
            {1.0F, 0.90F, 0.15F, 1.0F},
        });

    // 2. Unit quad for Mask, Blend, Unlit, Diffuse Transmission cards
    MeshAsset card_quad = make_quad(
        3,
        {-0.60F, -0.60F, 0.0F},
        {-0.60F, 0.60F, 0.0F},
        {0.60F, 0.60F, 0.0F},
        {0.60F, -0.60F, 0.0F},
        {0.0F, 0.0F, 1.0F});

    // 3. Sphere for ORM + Nearest Filter + Normal Scale + Occlusion Strength
    MeshAsset orm_sphere = make_sphere(4, 0.62F);

    SceneData scene{
        .scene_settings = {
            .camera = {
                .position = {0.0F, 1.15F, 5.2F},
                .target = {0.0F, 0.05F, 0.0F},
                .vertical_fov = 40.0F,
                .exposure_ev = -0.7F,
            },
            .denoiser = {.enabled = true, .backend = DenoiserBackend::OptiX},
            .environment = {
                .kind = EnvironmentKind::PhysicalSky,
                .intensity = 0.55F,
                .physical_sky = {.sun_elevation = 32.0F, .sun_azimuth = -30.0F, .sun_intensity = 1.8F},
            },
            .integrator = {
                .bounces = {.max_bounces = 6},
                .acceleration = {.enable_ser = true},
            },
        },
        .resource_pool = {
            .meshes = {floor_quad, vcolor_quad, card_quad, orm_sphere},
            .textures = {make_cutout_leaf_tex(10), make_orm_nearest_tex(11), make_bump_normal_tex(12)},
        },
        .art_pool = {
            .profiles = {
                {.id = 1, .surface_id = 1}, // Floor
                {.id = 2, .surface_id = 2}, // AlphaMode::Mask cutout leaf
                {.id = 3, .surface_id = 3}, // AlphaMode::Blend glass card
                {.id = 4, .surface_id = 4}, // Vertex Color (COLOR_0) + Diffuse Transmission backlit card
                {.id = 5, .surface_id = 5}, // KHR_materials_unlit card
                {.id = 6, .surface_id = 6}, // ORM packed + Nearest filter + NormalScale + OcclusionStrength
            },
            .surfaces = {
                {
                    .id = 1,
                    .surface = OpenPbrShader{
                        .base_color = Vec3{0.68F, 0.70F, 0.74F},
                        .specular_roughness = 0.75F,
                    },
                },
                {
                    .id = 2,
                    .surface = OpenPbrShader{
                        .base_color = TextureBinding{.texture_id = 10, .factor = {1.1F, 1.0F, 0.9F, 1.0F}},
                        .specular_roughness = 0.45F,
                        .alpha_mode = AlphaMode::Mask,
                        .alpha_cutoff = 0.5F,
                        .double_sided = true,
                    },
                },
                {
                    .id = 3,
                    .surface = OpenPbrShader{
                        .base_color = Vec3{0.25F, 0.65F, 0.98F},
                        .specular_roughness = 0.10F,
                        .geometry_opacity = 0.45F,
                        .alpha_mode = AlphaMode::Blend,
                        .double_sided = true,
                    },
                },
                {
                    .id = 4,
                    .surface = OpenPbrShader{
                        .base_color = Vec3{1.0F, 1.0F, 1.0F},
                        .specular_roughness = 0.65F,
                        .double_sided = true,
                        .diffuse_transmission_weight = 0.35F,
                        .diffuse_transmission_color = Vec3{1.0F, 0.85F, 0.70F},
                    },
                },
                {
                    .id = 5,
                    .surface = OpenPbrShader{
                        .base_color = Vec3{0.98F, 0.42F, 0.15F},
                        .double_sided = true,
                        .unlit = true,
                    },
                },
                {
                    .id = 6,
                    .surface = OpenPbrShader{
                        .base_color = Vec3{0.90F, 0.78F, 0.52F},
                        .base_metalness = TextureBinding{.texture_id = 11, .channel = 2, .uv_scale = {3.0F, 3.0F}},
                        .specular_roughness = TextureBinding{.texture_id = 11, .channel = 1, .uv_scale = {3.0F, 3.0F}},
                        .normal_map = TextureBinding{.texture_id = 12, .uv_scale = {2.0F, 2.0F}},
                        .normal_scale = 1.65F,
                        .occlusion_map = TextureBinding{.texture_id = 11, .channel = 0, .uv_scale = {3.0F, 3.0F}},
                        .occlusion_strength = 0.85F,
                    },
                },
            },
        },
        .binding = {
            .instances = {
                {.id = 1, .target = MeshBinding{.mesh_id = 1, .slices = {{0, 2, 1}}}},
                {.id = 2, .target = MeshBinding{.mesh_id = 3, .slices = {{0, 2, 2}}}, .transform_row_major = translate_mat_row_major(-1.8F, 0.05F, 0.2F)},
                {.id = 3, .target = MeshBinding{.mesh_id = 3, .slices = {{0, 2, 3}}}, .transform_row_major = translate_mat_row_major(-0.6F, 0.05F, 0.4F)},
                {.id = 4, .target = MeshBinding{.mesh_id = 2, .slices = {{0, 2, 4}}}, .transform_row_major = translate_mat_row_major(0.6F, 0.05F, 0.0F)},
                {.id = 5, .target = MeshBinding{.mesh_id = 3, .slices = {{0, 2, 5}}}, .transform_row_major = translate_mat_row_major(1.8F, 0.05F, -0.2F)},
                {.id = 6, .target = MeshBinding{.mesh_id = 4, .slices = {{0, static_cast<std::uint32_t>(orm_sphere.indices.size() / 3), 6}}}, .transform_row_major = translate_mat_row_major(0.0F, -0.15F, 1.55F)},
            },
        },
        .light_pool = {
            .lights = {
                {
                    .id = 1,
                    .shape = PointLight{.radius = 0.15F},
                    .transform_row_major = translate_mat_row_major(0.6F, 0.05F, -1.2F),
                    .color = {1.0F, 0.55F, 0.20F},
                    .intensity = 1.2F,
                },
                {
                    .id = 2,
                    .shape = PointLight{.radius = 0.35F},
                    .transform_row_major = translate_mat_row_major(-1.0F, 1.4F, 2.6F),
                    .color = {1.0F, 0.98F, 0.95F},
                    .intensity = 14.0F,
                },
            },
        },
    };

    scene.render_settings = {.width = 960, .height = 540, .spp = 32};
    std::vector<std::uint8_t> rgba(
        static_cast<std::size_t>(scene.render_settings.width) * scene.render_settings.height * 4U);

    auto res = renderer.render_async(scene);
    VORTEX_TEST_CHECK(res.has_value());
    VORTEX_TEST_CHECK(res->copy_to_host(rgba.data(), rgba.size()).has_value());
    VORTEX_TEST_CHECK(save_png("output/gltf2_features.png", rgba, scene.render_settings.width, scene.render_settings.height));

    // 2-5. Load and render 4 real Khronos glTF 2.0 .glb assets into SceneData
    auto resolve_asset = [](const char* rel) -> std::string {
        if (std::filesystem::exists(rel)) {
            return rel;
        }
        const std::filesystem::path up = std::filesystem::path("..") / rel;
        if (std::filesystem::exists(up)) {
            return up.string();
        }
        return rel;
    };

    struct GlbCase {
        const char* name;
        const char* path;
        const char* out_png;
        float exposure_ev;
        bool from_memory;
        bool add_fill_light;
    };
    const GlbCase cases[] = {
        {"DamagedHelmet", "assets/gltf/DamagedHelmet.glb", "output/vortex_DamagedHelmet.png", 0.0F, false, true},
        {"CesiumMilkTruck", "assets/gltf/CesiumMilkTruck.glb", "output/vortex_CesiumMilkTruck.png", 0.0F, true, false},
        {"MosquitoInAmber", "assets/gltf/MosquitoInAmber.glb", "output/vortex_MosquitoInAmber.png", 0.0F, false, true},
        {"ToyCar", "assets/gltf/ToyCar.glb", "output/vortex_ToyCar.png", 0.0F, false, true},
        {"ABeautifulGame", "assets/gltf/ABeautifulGame.glb", "output/vortex_ABeautifulGame.png", 0.0F, false, true},
        {"DragonAttenuation", "assets/gltf/DragonAttenuation.glb", "output/vortex_DragonAttenuation.png", 0.0F, false, true},
        {"AntiqueCamera", "assets/gltf/AntiqueCamera.glb", "output/vortex_AntiqueCamera.png", 0.0F, false, true},
        {"CommercialRefrigerator", "assets/gltf/CommercialRefrigerator.glb", "output/vortex_CommercialRefrigerator.png", 0.0F, false, true},
        {"SheenWoodLeatherSofa", "assets/gltf/SheenWoodLeatherSofa.glb", "output/vortex_SheenWoodLeatherSofa.png", 0.0F, false, false},
        {"Kitchen", "assets/gltf/kitchen/kitchen_extended.gltf", "output/vortex_Kitchen.png", 0.5F, false, true},
        {"Classroom", "assets/gltf/classroom/classroom_extended.gltf", "output/vortex_Classroom.png", 0.5F, false, false},
        {"Bathroom", "assets/gltf/bathroom/bathroom_extended.gltf", "output/vortex_Bathroom.png", 0.5F, false, true},
    };

    for (const auto& c : cases) {
        SceneLoadResult load_res = std::unexpected(Error{ErrorCode::InvalidScene, ""});
        if (c.from_memory) {
            std::ifstream ifs(resolve_asset(c.path), std::ios::binary | std::ios::ate);
            VORTEX_TEST_CHECK(ifs.is_open());
            const auto sz = static_cast<std::size_t>(ifs.tellg());
            ifs.seekg(0);
            std::vector<std::byte> glb_bytes(sz);
            ifs.read(reinterpret_cast<char*>(glb_bytes.data()), static_cast<std::streamsize>(sz));
            load_res = load_gltf_memory(glb_bytes);
        } else {
            load_res = load_gltf_file(resolve_asset(c.path));
        }
        VORTEX_TEST_CHECK(load_res.has_value());
        SceneData sc = std::move(*load_res);
        VORTEX_TEST_CHECK(!sc.resource_pool.meshes.empty());
        VORTEX_TEST_CHECK(!sc.binding.instances.empty());

        sc.render_settings = {.width = 960, .height = 540, .spp = 32};
        sc.scene_settings.camera.exposure_ev = c.exposure_ev;
        if (c.add_fill_light) {
            const auto& cam = sc.scene_settings.camera;
            sc.light_pool.lights.push_back({
                .id = 900,
                .shape = PointLight{.radius = 0.4F},
                .transform_row_major = translate_mat_row_major(cam.position.x + 1.2F, cam.position.y + 1.0F, cam.position.z + 0.5F),
                .color = {1.0F, 0.96F, 0.90F},
                .intensity = 18.0F,
            });
        }

        const auto t0 = std::chrono::steady_clock::now();
        auto r = renderer.render_async(sc);
        VORTEX_TEST_CHECK(r.has_value());
        VORTEX_TEST_CHECK(r->copy_to_host(rgba.data(), rgba.size()).has_value());
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        std::cout << "[Vortex] " << c.name << " (960x540, 32 spp): " << ms << " ms\n";
        VORTEX_TEST_CHECK(save_png(c.out_png, rgba, sc.render_settings.width, sc.render_settings.height));
    }

    std::cout << "vortex_gltf: glTF 2.0 art & KHR extension features + 4 real .glb loader tests passed\n";
    return 0;
}
