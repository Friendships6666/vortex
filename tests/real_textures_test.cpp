#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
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
    vortex::Mat4 mat_row_major{};
    mat_row_major.row_major_values[2] = -d.x;
    mat_row_major.row_major_values[6] = -d.y;
    mat_row_major.row_major_values[10] = -d.z;
    return mat_row_major;
}

vortex::TextureAsset load_texture_rgba8(
    vortex::Id id,
    const std::string& path,
    bool is_srgb) {
    int w = 0, h = 0, comp = 0;
    unsigned char* raw = stbi_load(path.c_str(), &w, &h, &comp, 4);
    if (raw == nullptr) {
        throw std::runtime_error("failed to load texture: " + path);
    }
    const std::size_t bytes = static_cast<std::size_t>(w) * h * 4U;
    std::vector<std::byte> pixels(bytes);
    std::memcpy(pixels.data(), raw, bytes);
    stbi_image_free(raw);

    return vortex::TextureAsset{
        .id = id,
        .width = static_cast<std::uint32_t>(w),
        .height = static_cast<std::uint32_t>(h),
        .format = is_srgb ? vortex::PixelFormat::RGBA8_SRGB : vortex::PixelFormat::RGBA8_UNorm,
        .color_space = is_srgb ? vortex::ColorSpace::SRGB : vortex::ColorSpace::Raw,
        .wrap_u = vortex::WrapMode::Repeat,
        .wrap_v = vortex::WrapMode::Repeat,
        .pixels = std::move(pixels),
    };
}

vortex::TextureAsset make_r32f_stripe_mask(vortex::Id id, std::uint32_t size) {
    vortex::TextureAsset tex{};
    tex.id = id;
    tex.width = size;
    tex.height = size;
    tex.format = vortex::PixelFormat::R32F;
    tex.color_space = vortex::ColorSpace::Linear;
    tex.wrap_u = vortex::WrapMode::Repeat;
    tex.wrap_v = vortex::WrapMode::Repeat;
    tex.pixels.resize(static_cast<std::size_t>(size) * size * sizeof(float));
    auto* out = reinterpret_cast<float*>(tex.pixels.data());
    for (std::uint32_t y = 0; y < size; ++y) {
        for (std::uint32_t x = 0; x < size; ++x) {
            const float u = static_cast<float>(x) / static_cast<float>(size);
            const float v = static_cast<float>(y) / static_cast<float>(size);
            const float band = (std::fmod(u * 4.0F + v * 4.0F, 1.0F) < 0.5F) ? 1.0F : 0.0F;
            out[y * size + x] = band;
        }
    }
    return tex;
}

vortex::MeshAsset make_uv_sphere(vortex::Id id, float radius, std::uint32_t rings, std::uint32_t sectors) {
    vortex::MeshAsset mesh{};
    mesh.id = id;
    constexpr float kPi = 3.14159265358979323846F;
    std::vector<vortex::Vec2> uv0;
    std::vector<vortex::Vec2> uv1;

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
            mesh.tangents.push_back({-std::sin(phi), 0.0F, std::cos(phi), 1.0F});
            uv0.push_back({u, v});
            uv1.push_back({nx * 0.5F + 0.5F, ny * 0.5F + 0.5F});
        }
    }
    mesh.uv_sets.push_back(std::move(uv0));
    mesh.uv_sets.push_back(std::move(uv1));

    const std::uint32_t stride = sectors + 1U;
    for (std::uint32_t r = 0; r < rings; ++r) {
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
        }
    }
    return mesh;
}

vortex::MeshAsset make_quad(vortex::Id id, vortex::Vec3 p0, vortex::Vec3 p1, vortex::Vec3 p2, vortex::Vec3 p3, vortex::Vec3 n) {
    return vortex::MeshAsset{
        .id = id,
        .positions = {p0, p1, p2, p3},
        .normals = {n, n, n, n},
        .tangents = {{1.0F, 0.0F, 0.0F, 1.0F}, {1.0F, 0.0F, 0.0F, 1.0F}, {1.0F, 0.0F, 0.0F, 1.0F}, {1.0F, 0.0F, 0.0F, 1.0F}},
        .uv_sets = {{{0.0F, 0.0F}, {0.0F, 1.0F}, {1.0F, 1.0F}, {1.0F, 0.0F}}},
        .indices = {0, 1, 2, 0, 2, 3},
    };
}

} // namespace

int main() {
    using namespace vortex;
    try {
        const std::string tex_dir = "assets/textures/";
        MeshAsset sphere_mesh = make_uv_sphere(1, 0.72F, 64, 96);
        const std::uint32_t sphere_tris = static_cast<std::uint32_t>(sphere_mesh.indices.size() / 3);

        MeshAsset floor_mesh = make_quad(
            2,
            {-8.0F, 0.0F, -8.0F},
            {-8.0F, 0.0F, 8.0F},
            {8.0F, 0.0F, 8.0F},
            {8.0F, 0.0F, -8.0F},
            {0.0F, 1.0F, 0.0F});

        SceneData scene{
            .scene_settings = {
                .camera = {
                    .projection = CameraProjection::Perspective,
                    .position = {0.0F, 1.55F, 4.45F},
                    .target = {0.0F, 0.70F, 0.0F},
                    .up = {0.0F, 1.0F, 0.0F},
                    .vertical_fov = 40.0F,
                },
                .denoiser = {
                    .enabled = true,
                    .backend = DenoiserBackend::OptiX,
                    .blend_factor = 1.0F,
                    .guides = {.use_albedo = true, .use_normal = true},
                },
                .environment = {
                    .kind = EnvironmentKind::PhysicalSky,
                    .tint = {1.0F, 1.0F, 1.0F},
                    .intensity = 1.0F,
                    .physical_sky = {
                        .sun_elevation = 24.0F,
                        .sun_azimuth = 32.0F,
                        .sun_angular_radius = 0.53F,
                        .sun_intensity = 1.15F,
                        .turbidity = 2.4F,
                        .ozone = 0.45F,
                        .ground_albedo = {0.22F, 0.20F, 0.18F},
                    },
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
                .meshes = {std::move(sphere_mesh), std::move(floor_mesh)},
                .textures = {
                    load_texture_rgba8(10, tex_dir + "rusty_metal_diff.jpg", true),
                    load_texture_rgba8(11, tex_dir + "rusty_metal_nor.jpg", false),
                    load_texture_rgba8(12, tex_dir + "rusty_metal_rough.jpg", false),

                    load_texture_rgba8(20, tex_dir + "wood_diff.jpg", true),
                    load_texture_rgba8(21, tex_dir + "wood_nor.jpg", false),
                    load_texture_rgba8(22, tex_dir + "wood_rough.jpg", false),

                    load_texture_rgba8(30, tex_dir + "leather_diff.jpg", true),
                    load_texture_rgba8(31, tex_dir + "leather_nor.jpg", false),
                    load_texture_rgba8(32, tex_dir + "leather_rough.jpg", false),

                    load_texture_rgba8(40, tex_dir + "cobble_diff.jpg", true),
                    load_texture_rgba8(41, tex_dir + "cobble_nor.jpg", false),
                    load_texture_rgba8(42, tex_dir + "cobble_rough.jpg", false),

                    make_r32f_stripe_mask(50, 256),
                },
            },
            .art_pool = {
                .profiles = {
                    {.id = 100, .surface_id = 1},
                    {.id = 101, .surface_id = 2},
                    {.id = 102, .surface_id = 3},
                    {.id = 103, .surface_id = 4},
                },
                .surfaces = {
                    // 1: 2K Rusty Metal
                    {
                        .id = 1,
                        .surface = OpenPbrShader{
                            .base_color = TextureBinding{.texture_id = 10, .uv_scale = {2.0F, 1.0F}},
                            .base_metalness = 0.72F,
                            .specular_roughness = TextureBinding{.texture_id = 12, .uv_scale = {2.0F, 1.0F}},
                            .normal_map = TextureBinding{.texture_id = 11, .uv_scale = {2.0F, 1.0F}},
                        },
                    },
                    // 2: 2K Worn Wood + R32F Varnish Coat Mask on UV Set 1
                    {
                        .id = 2,
                        .surface = OpenPbrShader{
                            .base_color = TextureBinding{.texture_id = 20, .uv_set = 0, .uv_scale = {2.0F, 1.0F}},
                            .base_metalness = 0.0F,
                            .specular_roughness = TextureBinding{.texture_id = 22, .uv_set = 0, .uv_scale = {2.0F, 1.0F}},
                            .coat_weight = TextureBinding{.texture_id = 50, .uv_set = 1},
                            .coat_roughness = 0.04F,
                            .normal_map = TextureBinding{.texture_id = 21, .uv_set = 0, .uv_scale = {2.0F, 1.0F}},
                        },
                    },
                    // 3: 2K Brown Leather + Subtle Fuzz
                    {
                        .id = 3,
                        .surface = OpenPbrShader{
                            .base_color = TextureBinding{.texture_id = 30, .uv_scale = {2.0F, 1.0F}},
                            .base_metalness = 0.0F,
                            .specular_roughness = TextureBinding{.texture_id = 32, .uv_scale = {2.0F, 1.0F}},
                            .fuzz_weight = 0.25F,
                            .fuzz_color = Vec3{0.85F, 0.72F, 0.58F},
                            .fuzz_roughness = 0.55F,
                            .normal_map = TextureBinding{.texture_id = 31, .uv_scale = {2.0F, 1.0F}},
                        },
                    },
                    // 4: 2K Cobblestone Floor
                    {
                        .id = 4,
                        .surface = OpenPbrShader{
                            .base_color = TextureBinding{.texture_id = 40, .uv_scale = {5.0F, 5.0F}},
                            .base_metalness = 0.0F,
                            .specular_roughness = TextureBinding{.texture_id = 42, .uv_scale = {5.0F, 5.0F}},
                            .normal_map = TextureBinding{.texture_id = 41, .uv_scale = {5.0F, 5.0F}},
                        },
                    },
                },
            },
            .binding = {
                .instances = {
                    {
                        .id = 1000,
                        .target = MeshBinding{
                            .mesh_id = 1,
                            .slices = {{.first_triangle = 0, .triangle_count = sphere_tris, .art_profile_id = 100}},
                        },
                        .transform_row_major = make_translation_row_major(-1.68F, 0.72F, 0.15F),
                    },
                    {
                        .id = 1001,
                        .target = MeshBinding{
                            .mesh_id = 1,
                            .slices = {{.first_triangle = 0, .triangle_count = sphere_tris, .art_profile_id = 101}},
                        },
                        .transform_row_major = make_translation_row_major(0.0F, 0.72F, -0.10F),
                    },
                    {
                        .id = 1002,
                        .target = MeshBinding{
                            .mesh_id = 1,
                            .slices = {{.first_triangle = 0, .triangle_count = sphere_tris, .art_profile_id = 102}},
                        },
                        .transform_row_major = make_translation_row_major(1.68F, 0.72F, 0.15F),
                    },
                    {
                        .id = 1003,
                        .target = MeshBinding{
                            .mesh_id = 2,
                            .slices = {{.first_triangle = 0, .triangle_count = 2, .art_profile_id = 103}},
                        },
                    },
                },
            },
            .light_pool = {
                .lights = {
                    {
                        .id = 2001,
                        .shape = PointLight{.radius = 0.1F},
                        .transform_row_major = make_translation_row_major(-2.2F, 2.8F, 2.6F),
                        .color = {1.0F, 0.94F, 0.85F},
                        .intensity = 16.0F,
                    },
                    {
                        .id = 2002,
                        .shape = DirectionalLight{},
                        .transform_row_major = make_direction_transform_row_major({0.4F, -0.6F, -0.7F}),
                        .color = {0.75F, 0.88F, 1.0F},
                        .intensity = 0.65F,
                    },
                },
            },
        };

        OptixRenderer renderer;
        auto render_and_save = [&](SceneData sc, const std::string& path) {
            sc.render_settings = {.width = 1280, .height = 960, .spp = 128, .max_bounces = 4};
            const auto res = renderer.render_async(sc);
            if (!res) {
                throw std::runtime_error(std::string("render failed: ") + std::string(res.error().message));
            }
            res->wait();
            const GpuImageHandle& img = res->image();
            std::vector<std::uint32_t> pixels(static_cast<std::size_t>(img.width) * img.height);
            if (!res->copy_to_host(pixels.data(), pixels.size() * sizeof(std::uint32_t))) {
                throw std::runtime_error("copy_to_host failed");
            }
            if (stbi_write_png(
                    path.c_str(),
                    static_cast<int>(img.width),
                    static_cast<int>(img.height),
                    4,
                    pixels.data(),
                    static_cast<int>(img.row_pitch_bytes)) == 0) {
                throw std::runtime_error("failed to write PNG: " + path);
            }
            std::cout << "wrote " << path << '\n';
        };

        // 1. Wide 2K PBR showcase
        render_and_save(scene, "output/real_pbr_showcase.png");

        // 2. Close-up on center wood & rusty metal + cobblestone normal details (reuses pooled 2K textures!)
        SceneData closeup = scene;
        closeup.scene_settings.camera.position = {-0.75F, 1.10F, 2.35F};
        closeup.scene_settings.camera.target = {-0.60F, 0.68F, 0.0F};
        closeup.scene_settings.camera.vertical_fov = 35.0F;
        render_and_save(closeup, "output/real_pbr_normal_closeup.png");

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "vortex_real_textures: " << ex.what() << '\n';
        return 1;
    }
}
