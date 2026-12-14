#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

import vortex;

namespace {

vortex::Mat4 make_translation_row_major(float x, float y, float z) {
    vortex::Mat4 mat_row_major{};
    mat_row_major.row_major_values[3] = x;
    mat_row_major.row_major_values[7] = y;
    mat_row_major.row_major_values[11] = z;
    return mat_row_major;
}

vortex::Mat4 make_direction_transform_row_major(vortex::Vec3 dir) {
    const float len = std::sqrt(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
    const vortex::Vec3 d = len > 1.0e-6F
        ? vortex::Vec3{dir.x / len, dir.y / len, dir.z / len}
        : vortex::Vec3{0.0F, -1.0F, 0.0F};
    // Light local direction is -Z, so column 2 = -d.
    vortex::Mat4 mat_row_major{};
    mat_row_major.row_major_values[2] = -d.x;
    mat_row_major.row_major_values[6] = -d.y;
    mat_row_major.row_major_values[10] = -d.z;
    return mat_row_major;
}

vortex::MeshAsset make_uv_sphere(vortex::Id id, float radius, std::uint32_t rings, std::uint32_t sectors, std::uint32_t& out_top_tris) {
    vortex::MeshAsset mesh{};
    mesh.id = id;
    constexpr float kPi = 3.14159265358979323846F;
    std::vector<vortex::Vec2> uvs;

    for (std::uint32_t r = 0; r <= rings; ++r) {
        const float v = static_cast<float>(r) / static_cast<float>(rings);
        const float theta = v * kPi;
        const float sin_t = std::sin(theta);
        const float cos_t = std::cos(theta);

        for (std::uint32_t s = 0; s <= sectors; ++s) {
            const float u = static_cast<float>(s) / static_cast<float>(sectors);
            const float phi = u * 2.0F * kPi;
            const float nx = sin_t * std::cos(phi);
            const float ny = cos_t;
            const float nz = sin_t * std::sin(phi);
            mesh.positions.push_back({nx * radius, ny * radius, nz * radius});
            mesh.normals.push_back({nx, ny, nz});
            uvs.push_back({u, v});
        }
    }
    mesh.uv_sets.push_back(std::move(uvs));

    const std::uint32_t stride = sectors + 1U;
    out_top_tris = 0U;
    for (std::uint32_t r = 0; r < rings; ++r) {
        const bool top_half = (r < rings / 2U);
        for (std::uint32_t s = 0; s < sectors; ++s) {
            const std::uint32_t i0 = r * stride + s;
            const std::uint32_t i1 = (r + 1U) * stride + s;
            const std::uint32_t i2 = (r + 1U) * stride + (s + 1U);
            const std::uint32_t i3 = r * stride + (s + 1U);

            mesh.indices.push_back(i0);
            mesh.indices.push_back(i1);
            mesh.indices.push_back(i2);

            mesh.indices.push_back(i0);
            mesh.indices.push_back(i2);
            mesh.indices.push_back(i3);

            if (top_half) {
                out_top_tris += 2U;
            }
        }
    }
    return mesh;
}

vortex::MeshAsset make_quad(vortex::Id id, vortex::Vec3 p0, vortex::Vec3 p1, vortex::Vec3 p2, vortex::Vec3 p3, vortex::Vec3 n) {
    return vortex::MeshAsset{
        .id = id,
        .positions = {p0, p1, p2, p3},
        .normals = {n, n, n, n},
        .uv_sets = {{{0.0F, 0.0F}, {0.0F, 1.0F}, {1.0F, 1.0F}, {1.0F, 0.0F}}},
        .indices = {0, 1, 2, 0, 2, 3},
    };
}

std::byte to_u8_byte(float v) {
    const float clamped = v < 0.0F ? 0.0F : (v > 1.0F ? 1.0F : v);
    return static_cast<std::byte>(static_cast<std::uint8_t>(clamped * 255.0F + 0.5F));
}

vortex::TextureAsset make_checker_tile_texture(vortex::Id id, std::uint32_t size) {
    vortex::TextureAsset tex{};
    tex.id = id;
    tex.width = size;
    tex.height = size;
    tex.format = vortex::PixelFormat::RGBA8_SRGB;
    tex.color_space = vortex::ColorSpace::SRGB;
    tex.wrap_u = vortex::WrapMode::Repeat;
    tex.wrap_v = vortex::WrapMode::Repeat;
    tex.pixels.resize(static_cast<std::size_t>(size) * size * 4U);

    for (std::uint32_t y = 0; y < size; ++y) {
        for (std::uint32_t x = 0; x < size; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(size);
            const float v = static_cast<float>(y) / static_cast<float>(size);
            const bool even = ((x / (size / 2U)) + (y / (size / 2U))) % 2U == 0U;
            const bool grout = (u < 0.03F || u > 0.97F || v < 0.03F || v > 0.97F ||
                                std::fabs(u - 0.5F) < 0.015F || std::fabs(v - 0.5F) < 0.015F);
            const float base = grout ? 0.25F : (even ? 0.72F : 0.42F);
            const std::size_t idx = (static_cast<std::size_t>(y) * size + x) * 4U;
            tex.pixels[idx + 0] = to_u8_byte(base * 1.02F);
            tex.pixels[idx + 1] = to_u8_byte(base * 1.00F);
            tex.pixels[idx + 2] = to_u8_byte(base * 0.96F);
            tex.pixels[idx + 3] = std::byte{255};
        }
    }
    return tex;
}

vortex::TextureAsset make_studio_hdri_texture(vortex::Id id, std::uint32_t width, std::uint32_t height) {
    vortex::TextureAsset tex{};
    tex.id = id;
    tex.width = width;
    tex.height = height;
    tex.format = vortex::PixelFormat::RGBA32F;
    tex.color_space = vortex::ColorSpace::Linear;
    tex.wrap_u = vortex::WrapMode::Repeat;
    tex.wrap_v = vortex::WrapMode::Clamp;
    tex.pixels.resize(static_cast<std::size_t>(width) * height * sizeof(float) * 4U);
    constexpr float kPi = 3.14159265358979323846F;

    auto* out = reinterpret_cast<float*>(tex.pixels.data());
    for (std::uint32_t y = 0; y < height; ++y) {
        const float v = (static_cast<float>(y) + 0.5F) / static_cast<float>(height);
        const float theta = v * kPi;
        const float sin_t = std::sin(theta);
        const float cos_t = std::cos(theta);
        for (std::uint32_t x = 0; x < width; ++x) {
            const float u = (static_cast<float>(x) + 0.5F) / static_cast<float>(width);
            const float phi = (u - 0.5F) * 2.0F * kPi;
            const float dx = sin_t * std::cos(phi);
            const float dy = cos_t;
            const float dz = sin_t * std::sin(phi);

            float r = 0.08F + 0.14F * std::max(dy, 0.0F);
            float g = 0.10F + 0.18F * std::max(dy, 0.0F);
            float b = 0.16F + 0.28F * std::max(dy, 0.0F);

            // Warm key softbox
            const float dot1 = dx * (-0.55F) + dy * 0.65F + dz * 0.52F;
            if (dot1 > 0.88F) {
                r += 6.5F; g += 5.2F; b += 3.8F;
            }
            // Cool rim softbox
            const float dot2 = dx * 0.72F + dy * 0.45F + dz * (-0.52F);
            if (dot2 > 0.90F) {
                r += 2.5F; g += 4.2F; b += 7.0F;
            }

            const std::size_t idx = (static_cast<std::size_t>(y) * width + x) * 4U;
            out[idx + 0] = r;
            out[idx + 1] = g;
            out[idx + 2] = b;
            out[idx + 3] = 1.0F;
        }
    }
    return tex;
}

vortex::TextureAsset make_swirl_albedo_texture(vortex::Id id, std::uint32_t size) {
    vortex::TextureAsset tex{};
    tex.id = id;
    tex.width = size;
    tex.height = size;
    tex.format = vortex::PixelFormat::RGBA8_SRGB;
    tex.color_space = vortex::ColorSpace::SRGB;
    tex.pixels.resize(static_cast<std::size_t>(size) * size * 4U);
    constexpr float kPi = 3.14159265358979323846F;

    for (std::uint32_t y = 0; y < size; ++y) {
        for (std::uint32_t x = 0; x < size; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(size);
            const float v = static_cast<float>(y) / static_cast<float>(size);
            const float wave = 0.5F + 0.5F * std::sin((u * 8.0F + std::sin(v * 6.0F * kPi) * 0.35F) * 2.0F * kPi);
            const float r = 0.78F * (1.0F - wave) + 0.94F * wave;
            const float g = 0.14F * (1.0F - wave) + 0.62F * wave;
            const float b = 0.11F * (1.0F - wave) + 0.26F * wave;
            const std::size_t idx = (static_cast<std::size_t>(y) * size + x) * 4U;
            tex.pixels[idx + 0] = to_u8_byte(r);
            tex.pixels[idx + 1] = to_u8_byte(g);
            tex.pixels[idx + 2] = to_u8_byte(b);
            tex.pixels[idx + 3] = std::byte{255};
        }
    }
    return tex;
}

vortex::TextureAsset make_wave_normal_texture(vortex::Id id, std::uint32_t size) {
    vortex::TextureAsset tex{};
    tex.id = id;
    tex.width = size;
    tex.height = size;
    tex.format = vortex::PixelFormat::RGBA8_UNorm;
    tex.color_space = vortex::ColorSpace::Raw;
    tex.pixels.resize(static_cast<std::size_t>(size) * size * 4U);
    constexpr float kPi = 3.14159265358979323846F;

    for (std::uint32_t y = 0; y < size; ++y) {
        for (std::uint32_t x = 0; x < size; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(size);
            const float v = static_cast<float>(y) / static_cast<float>(size);
            const float nx = 0.35F * std::cos(u * 16.0F * 2.0F * kPi);
            const float ny = 0.35F * std::sin(v * 12.0F * 2.0F * kPi);
            const float nz = std::sqrt(std::fmax(0.05F, 1.0F - nx * nx - ny * ny));
            const std::size_t idx = (static_cast<std::size_t>(y) * size + x) * 4U;
            tex.pixels[idx + 0] = to_u8_byte(nx * 0.5F + 0.5F);
            tex.pixels[idx + 1] = to_u8_byte(ny * 0.5F + 0.5F);
            tex.pixels[idx + 2] = to_u8_byte(nz * 0.5F + 0.5F);
            tex.pixels[idx + 3] = std::byte{255};
        }
    }
    return tex;
}

} // namespace

int main(int argc, char** argv) {
    const std::string output_path = argc > 1 ? argv[1] : "output/vortex_openpbr.png";

    using namespace vortex;

    std::uint32_t sphere_top_tris = 0;
    MeshAsset sphere_mesh = make_uv_sphere(1, 0.65F, 48, 64, sphere_top_tris);
    const std::uint32_t sphere_total_tris = static_cast<std::uint32_t>(sphere_mesh.indices.size() / 3);

    MeshAsset floor_mesh = make_quad(
        2,
        {-6.0F, 0.0F, -6.0F},
        {-6.0F, 0.0F, 6.0F},
        {6.0F, 0.0F, 6.0F},
        {6.0F, 0.0F, -6.0F},
        {0.0F, 1.0F, 0.0F});

    MeshAsset wall_mesh = make_quad(
        3,
        {-6.0F, 0.0F, -3.2F},
        {6.0F, 0.0F, -3.2F},
        {6.0F, 5.0F, -3.2F},
        {-6.0F, 5.0F, -3.2F},
        {0.0F, 0.0F, 1.0F});

    std::uint32_t lamp_top_tris = 0;
    MeshAsset lamp_mesh = make_uv_sphere(4, 0.22F, 24, 32, lamp_top_tris);
    const std::uint32_t lamp_total_tris = static_cast<std::uint32_t>(lamp_mesh.indices.size() / 3);

    SceneData scene{
        .scene_settings = {
            .camera = {
                .projection = CameraProjection::Perspective,
                .position = {0.0F, 1.45F, 4.35F},
                .target = {0.0F, 0.65F, 0.0F},
                .up = {0.0F, 1.0F, 0.0F},
                .vertical_fov = 42.0F,
            },
            .denoiser = {
                .enabled = true,
                .backend = DenoiserBackend::OptiX,
                .blend_factor = 1.0F,
                .guides = {.use_albedo = true, .use_normal = true},
            },
            .environment = {
                .kind = EnvironmentKind::Procedural,
                .tint = {1.0F, 1.0F, 1.0F},
                .intensity = 1.0F,
            },
            .integrator = {
                .kind = IntegratorKind::PathTracing,
                .samples_per_pixel = 128,
                .bounces = {.max_bounces = 4, .diffuse_bounces = 3, .glossy_bounces = 4},
                .sampling = {
                    .sampler = SamplerKind::Sobol,
                    .adaptive_sampling = true,
                    .adaptive_threshold = 0.015F,
                    .adaptive_min_samples = 16,
                },
                .clamping = {.clamp_indirect = 10.0F},
                .acceleration = {.enable_ser = true},
            },
        },
        .resource_pool = {
            .meshes = {
                std::move(sphere_mesh),
                std::move(floor_mesh),
                std::move(wall_mesh),
                std::move(lamp_mesh),
            },
            .textures = {
                make_checker_tile_texture(50, 512),
                make_swirl_albedo_texture(51, 512),
                make_wave_normal_texture(52, 512),
                make_studio_hdri_texture(53, 512, 256),
            },
        },
        .art_pool = {
            .profiles = {
                {.id = 100, .surface_id = 10}, // Gold
                {.id = 101, .surface_id = 11}, // Clearcoat Crimson
                {.id = 102, .surface_id = 12}, // Brushed Copper
                {.id = 103, .surface_id = 18}, // MaskedMix (60% Cobalt + 40% Silver)
                {.id = 104, .surface_id = 15}, // Floor Stone
                {.id = 105, .surface_id = 16}, // Backdrop Slate
                {.id = 106, .surface_id = 17}, // Emissive Lamp
            },
            .surfaces = {
                // 10: Anisotropic Brushed Gold
                {
                    .id = 10,
                    .surface = OpenPbrShader{
                        .base_color = Vec3{0.96F, 0.74F, 0.32F},
                        .base_metalness = 1.0F,
                        .specular_weight = 1.0F,
                        .specular_roughness = 0.16F,
                        .specular_roughness_anisotropy = 0.65F,
                    },
                },
                // 11: Textured Clearcoated Ceramic + Normal Map + Thin-Film Iridescence
                {
                    .id = 11,
                    .surface = OpenPbrShader{
                        .base_color = TextureBinding{.texture_id = 51, .uv_scale = {1.0F, 1.0F}},
                        .base_metalness = 0.0F,
                        .specular_weight = 1.0F,
                        .specular_roughness = 0.28F,
                        .coat_weight = 0.85F,
                        .coat_roughness = 0.05F,
                        .thin_film_weight = 0.65F,
                        .thin_film_thickness = 0.48F,
                        .thin_film_ior = 1.45F,
                        .normal_map = TextureBinding{.texture_id = 52, .uv_scale = {1.0F, 1.0F}},
                    },
                },
                // 12: Velvet Fuzz (Sheen)
                {
                    .id = 12,
                    .surface = OpenPbrShader{
                        .base_color = Vec3{0.20F, 0.09F, 0.45F},
                        .base_metalness = 0.0F,
                        .specular_roughness = 0.65F,
                        .fuzz_weight = 0.90F,
                        .fuzz_color = Vec3{0.85F, 0.72F, 1.0F},
                        .fuzz_roughness = 0.45F,
                    },
                },
                // 13: Cobalt Matte
                {
                    .id = 13,
                    .surface = OpenPbrShader{
                        .base_color = Vec3{0.12F, 0.34F, 0.86F},
                        .base_metalness = 0.0F,
                        .specular_roughness = 0.82F,
                    },
                },
                // 14: Satin Silver
                {
                    .id = 14,
                    .surface = OpenPbrShader{
                        .base_color = Vec3{0.90F, 0.91F, 0.93F},
                        .base_metalness = 1.0F,
                        .specular_roughness = 0.18F,
                    },
                },
                // 15: Floor Textured Tile
                {
                    .id = 15,
                    .surface = OpenPbrShader{
                        .base_color = TextureBinding{.texture_id = 50, .uv_scale = {6.0F, 6.0F}},
                        .base_metalness = 0.0F,
                        .specular_roughness = 0.55F,
                    },
                },
                // 16: Backdrop Slate
                {
                    .id = 16,
                    .surface = OpenPbrShader{
                        .base_color = Vec3{0.15F, 0.18F, 0.23F},
                        .base_metalness = 0.0F,
                        .specular_weight = 0.3F,
                        .specular_roughness = 0.90F,
                    },
                },
                // 17: Emissive Warm Lamp
                {
                    .id = 17,
                    .surface = OpenPbrShader{
                        .base_color = Vec3{1.0F, 0.92F, 0.78F},
                        .base_metalness = 0.0F,
                        .specular_roughness = 0.5F,
                        .emission_luminance = 12.0F,
                        .emission_color = Vec3{1.0F, 0.92F, 0.78F},
                    },
                },
                // 18: MaskedMix (60% Cobalt + 40% Silver)
                {
                    .id = 18,
                    .surface = MaskedMixShader{
                        .surface_a = 13,
                        .surface_b = 14,
                        .mask = 0.4F,
                    },
                },
            },
        },
        .binding = {
            .instances = {
                // Left sphere: Gold
                {
                    .id = 1000,
                    .target = MeshBinding{
                        .mesh_id = 1,
                        .slices = {{.first_triangle = 0, .triangle_count = sphere_total_tris, .art_profile_id = 100}},
                    },
                    .transform_row_major = make_translation_row_major(-1.55F, 0.65F, 0.15F),
                },
                // Center sphere: Clearcoated Crimson Ceramic
                {
                    .id = 1001,
                    .target = MeshBinding{
                        .mesh_id = 1,
                        .slices = {{.first_triangle = 0, .triangle_count = sphere_total_tris, .art_profile_id = 101}},
                    },
                    .transform_row_major = make_translation_row_major(0.0F, 0.65F, -0.15F),
                },
                // Right sphere: Multi-slice (Top Copper, Bottom MaskedMix Cobalt+Silver)
                {
                    .id = 1002,
                    .target = MeshBinding{
                        .mesh_id = 1,
                        .slices = {
                            {.first_triangle = 0, .triangle_count = sphere_top_tris, .art_profile_id = 102},
                            {.first_triangle = sphere_top_tris, .triangle_count = sphere_total_tris - sphere_top_tris, .art_profile_id = 103},
                        },
                    },
                    .transform_row_major = make_translation_row_major(1.55F, 0.65F, 0.15F),
                },
                // Floor
                {
                    .id = 1003,
                    .target = MeshBinding{
                        .mesh_id = 2,
                        .slices = {{.first_triangle = 0, .triangle_count = 2, .art_profile_id = 104}},
                    },
                },
                // Backdrop wall
                {
                    .id = 1004,
                    .target = MeshBinding{
                        .mesh_id = 3,
                        .slices = {{.first_triangle = 0, .triangle_count = 2, .art_profile_id = 105}},
                    },
                },
                // Emissive orb
                {
                    .id = 1005,
                    .target = MeshBinding{
                        .mesh_id = 4,
                        .slices = {{.first_triangle = 0, .triangle_count = lamp_total_tris, .art_profile_id = 106}},
                    },
                    .transform_row_major = make_translation_row_major(-1.6F, 2.6F, 1.8F),
                },
            },
        },
        .light_pool = {
            .lights = {
                {
                    .id = 2001,
                    .shape = PointLight{.radius = 0.05F},
                    .transform_row_major = make_translation_row_major(-1.6F, 2.6F, 1.8F),
                    .color = {1.0F, 0.94F, 0.85F},
                    .intensity = 22.0F,
                },
                {
                    .id = 2002,
                    .shape = PointLight{.radius = 0.05F},
                    .transform_row_major = make_translation_row_major(2.4F, 2.2F, 2.2F),
                    .color = {0.70F, 0.85F, 1.0F},
                    .intensity = 10.0F,
                },
                {
                    .id = 2003,
                    .shape = DirectionalLight{},
                    .transform_row_major = make_direction_transform_row_major({0.3F, -0.8F, -0.5F}),
                    .color = {1.0F, 0.98F, 0.95F},
                    .intensity = 1.2F,
                },
            },
        },
    };

    try {
        OptixRenderer renderer;
        const RenderSettings settings{
            .width = 1024,
            .height = 768,
            .spp = 128,
            .max_bounces = 4,
        };

        auto render_and_save = [&](SceneData sc, const RenderSettings& st, const std::string& path) -> bool {
            sc.render_settings = st;
            const auto res = renderer.render_async(sc);
            if (!res) {
                std::cerr << "vortex_openpbr: render failed (" << path << "): " << res.error().message << '\n';
                return false;
            }
            const RenderReceipt& receipt = *res;
            receipt.wait();

            const GpuImageHandle& img = receipt.image();
            std::vector<std::uint32_t> pixels(static_cast<std::size_t>(img.width) * img.height);
            const auto copy_res = receipt.copy_to_host(pixels.data(), pixels.size() * sizeof(std::uint32_t));
            if (!copy_res) {
                std::cerr << "vortex_openpbr: copy_to_host failed: " << copy_res.error().message << '\n';
                return false;
            }
            if (stbi_write_png(
                    path.c_str(),
                    static_cast<int>(img.width),
                    static_cast<int>(img.height),
                    4,
                    pixels.data(),
                    static_cast<int>(img.row_pitch_bytes)) == 0) {
                std::cerr << "vortex_openpbr: unable to write PNG: " << path << '\n';
                return false;
            }
            std::cout << "wrote " << path << " (gpu ptr=0x" << std::hex << img.device_ptr << std::dec << ")\n";
            return true;
        };

        if (output_path == "--gallery") {
            // 1. Glass / Transmission + Thin-Film Soap Bubble + Anisotropic Gold
            {
                SceneData glass_scene = scene;
                glass_scene.scene_settings.integrator.bounces.max_bounces = 8;
                glass_scene.scene_settings.integrator.bounces.glossy_bounces = 8;
                glass_scene.art_pool.surfaces[1].surface = OpenPbrShader{
                    .base_weight = 0.0F,
                    .specular_weight = 1.0F,
                    .specular_roughness = 0.02F,
                    .specular_ior = 1.52F,
                    .transmission_weight = 1.0F,
                    .transmission_color = Vec3{0.85F, 0.98F, 0.94F},
                    .transmission_dispersion_scale = 0.4F,
                };
                glass_scene.art_pool.surfaces[2].surface = OpenPbrShader{
                    .base_weight = 0.0F,
                    .specular_weight = 1.0F,
                    .specular_roughness = 0.02F,
                    .specular_ior = 1.33F,
                    .transmission_weight = 1.0F,
                    .thin_film_weight = 1.0F,
                    .thin_film_thickness = 0.55F,
                    .thin_film_ior = 1.38F,
                    .geometry_thin_walled = true,
                };
                if (!render_and_save(glass_scene, {.width = 1024, .height = 768, .spp = 128, .max_bounces = 8}, "output/test_glass_transmission.png")) return 1;
            }

            // 2. Subsurface Scattering + Velvet Fuzz + Deep Anisotropic Copper
            {
                SceneData sss_scene = scene;
                sss_scene.art_pool.surfaces[0].surface = OpenPbrShader{
                    .base_color = Vec3{0.92F, 0.48F, 0.32F},
                    .base_metalness = 1.0F,
                    .specular_roughness = 0.22F,
                    .specular_roughness_anisotropy = 0.85F,
                    .specular_anisotropy_rotation = 0.25F,
                };
                sss_scene.art_pool.surfaces[1].surface = OpenPbrShader{
                    .base_color = Vec3{0.95F, 0.38F, 0.28F},
                    .subsurface_weight = 0.85F,
                    .subsurface_color = Vec3{0.98F, 0.28F, 0.18F},
                    .subsurface_radius = 0.6F,
                    .specular_roughness = 0.25F,
                    .coat_weight = 0.4F,
                    .coat_roughness = 0.08F,
                };
                sss_scene.art_pool.surfaces[2].surface = OpenPbrShader{
                    .base_color = Vec3{0.08F, 0.35F, 0.22F},
                    .specular_roughness = 0.70F,
                    .fuzz_weight = 1.0F,
                    .fuzz_color = Vec3{0.65F, 0.95F, 0.78F},
                    .fuzz_roughness = 0.35F,
                };
                if (!render_and_save(sss_scene, settings, "output/test_sss_fuzz_aniso.png")) return 1;
            }

            // 3. DebugAlbedo AOV
            {
                SceneData alb_scene = scene;
                alb_scene.scene_settings.denoiser.enabled = false;
                alb_scene.scene_settings.integrator.kind = IntegratorKind::DebugAlbedo;
                if (!render_and_save(alb_scene, {.width = 1024, .height = 768, .spp = 1}, "output/test_debug_albedo.png")) return 1;
            }

            // 4. DebugNormal AOV
            {
                SceneData nrm_scene = scene;
                nrm_scene.scene_settings.denoiser.enabled = false;
                nrm_scene.scene_settings.integrator.kind = IntegratorKind::DebugNormal;
                if (!render_and_save(nrm_scene, {.width = 1024, .height = 768, .spp = 1}, "output/test_debug_normal.png")) return 1;
            }

            // 5. DebugHeatmap (per-pixel GPU cycle cost)
            {
                SceneData heat_scene = scene;
                heat_scene.scene_settings.denoiser.enabled = false;
                heat_scene.scene_settings.integrator.kind = IntegratorKind::DebugHeatmap;
                if (!render_and_save(heat_scene, settings, "output/test_debug_heatmap.png")) return 1;
            }

            // 6. PhysicalSky + EnvironmentAtmosphere (open horizon, golden hour + aerial fog)
            {
                SceneData sky_scene = scene;
                // Remove backdrop wall (instance index 4) so sky & sun horizon are visible
                sky_scene.binding.instances.erase(sky_scene.binding.instances.begin() + 4);
                sky_scene.light_pool.lights.clear();
                sky_scene.scene_settings.environment = {
                    .kind = EnvironmentKind::PhysicalSky,
                    .tint = {1.0F, 1.0F, 1.0F},
                    .intensity = 1.0F,
                    .physical_sky = {
                        .sun_elevation = 16.0F,
                        .sun_azimuth = 18.0F,
                        .sun_angular_radius = 0.53F,
                        .sun_intensity = 1.0F,
                        .turbidity = 2.6F,
                        .ozone = 0.45F,
                        .ground_albedo = {0.25F, 0.22F, 0.20F},
                    },
                    .atmosphere = {
                        .enabled = true,
                        .scatter_color = {0.75F, 0.85F, 1.0F},
                        .absorption_color = {0.02F, 0.02F, 0.02F},
                        .density = 0.015F,
                        .anisotropy_g = 0.55F,
                        .height_falloff = 0.25F,
                        .base_height = 0.0F,
                    },
                };
                if (!render_and_save(sky_scene, settings, "output/test_env_sky_atmo.png")) return 1;
            }

            // 7. HdriMap (procedural RGBA32F equirectangular studio softbox HDRI)
            {
                SceneData hdri_scene = scene;
                hdri_scene.binding.instances.erase(hdri_scene.binding.instances.begin() + 4);
                hdri_scene.light_pool.lights.clear();
                hdri_scene.scene_settings.environment = {
                    .kind = EnvironmentKind::HdriMap,
                    .tint = {1.0F, 1.0F, 1.0F},
                    .intensity = 1.0F,
                    .rotation_yaw = 25.0F,
                    .hdri = {
                        .texture_id = 53,
                        .enable_mis = true,
                    },
                };
                if (!render_and_save(hdri_scene, settings, "output/test_env_hdri.png")) return 1;
            }
            return 0;
        }

        if (!render_and_save(scene, settings, output_path)) {
            return 1;
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "vortex_openpbr: " << ex.what() << '\n';
        return 1;
    }
}
