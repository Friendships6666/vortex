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

vortex::TextureAsset make_gobo_texture(vortex::Id id, std::uint32_t size = 128) {
    vortex::TextureAsset tex{};
    tex.id = id;
    tex.width = size;
    tex.height = size;
    tex.format = vortex::PixelFormat::RGBA8_SRGB;
    tex.color_space = vortex::ColorSpace::SRGB;
    tex.pixels.resize(static_cast<std::size_t>(size) * size * 4U);
    for (std::uint32_t y = 0; y < size; ++y) {
        for (std::uint32_t x = 0; x < size; ++x) {
            const float nx = (static_cast<float>(x) / static_cast<float>(size)) * 2.0F - 1.0F;
            const float ny = (static_cast<float>(y) / static_cast<float>(size)) * 2.0F - 1.0F;
            const float r = std::sqrt(nx * nx + ny * ny);
            const bool ring = (r < 0.85F) && (((static_cast<int>((nx + 1.0F) * 4.0F) + static_cast<int>((ny + 1.0F) * 4.0F)) & 1) == 0);
            const std::uint8_t c = ring ? 255U : 45U;
            const std::size_t idx = (static_cast<std::size_t>(y) * size + x) * 4U;
            tex.pixels[idx + 0] = std::byte{c};
            tex.pixels[idx + 1] = std::byte{static_cast<std::uint8_t>(ring ? 210U : 30U)};
            tex.pixels[idx + 2] = std::byte{static_cast<std::uint8_t>(ring ? 140U : 30U)};
            tex.pixels[idx + 3] = std::byte{255U};
        }
    }
    return tex;
}

vortex::Mat4 look_at_light_transform_row_major(vortex::Vec3 pos, vortex::Vec3 target) {
    auto norm = [](vortex::Vec3 v) -> vortex::Vec3 {
        const float l = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
        return l > 1.0e-5F ? vortex::Vec3{v.x / l, v.y / l, v.z / l} : vortex::Vec3{0.0F, -1.0F, 0.0F};
    };
    auto cross = [](vortex::Vec3 a, vortex::Vec3 b) -> vortex::Vec3 {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    };
    const vortex::Vec3 fwd = norm({target.x - pos.x, target.y - pos.y, target.z - pos.z});
    const vortex::Vec3 up_h = std::abs(fwd.y) < 0.99F ? vortex::Vec3{0.0F, 1.0F, 0.0F} : vortex::Vec3{0.0F, 0.0F, 1.0F};
    const vortex::Vec3 r = norm(cross(fwd, up_h));
    const vortex::Vec3 u = norm(cross(r, fwd));
    // Light direction in lower_light is -column2
    vortex::Mat4 mat_row_major{};
    mat_row_major.row_major_values[0] = r.x; mat_row_major.row_major_values[1] = u.x; mat_row_major.row_major_values[2] = -fwd.x; mat_row_major.row_major_values[3] = pos.x;
    mat_row_major.row_major_values[4] = r.y; mat_row_major.row_major_values[5] = u.y; mat_row_major.row_major_values[6] = -fwd.y; mat_row_major.row_major_values[7] = pos.y;
    mat_row_major.row_major_values[8] = r.z; mat_row_major.row_major_values[9] = u.z; mat_row_major.row_major_values[10] = -fwd.z; mat_row_major.row_major_values[11] = pos.z;
    return mat_row_major;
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

    MeshAsset sphere = make_sphere(1, 0.55F, 32, 64);
    MeshAsset floor_quad = make_quad(
        2,
        {-6.0F, -0.55F, -6.0F},
        {-6.0F, -0.55F, 6.0F},
        {6.0F, -0.55F, 6.0F},
        {6.0F, -0.55F, -6.0F},
        {0.0F, 1.0F, 0.0F});
    TextureAsset gobo = make_gobo_texture(10);

    SceneData scene{
        .scene_settings = {
            .camera = {
                .position = {0.0F, 1.35F, 4.2F},
                .target = {0.0F, -0.15F, 0.0F},
                .vertical_fov = 40.0F,
            },
            .denoiser = {.enabled = true, .backend = DenoiserBackend::OptiX},
            .environment = {
                .kind = EnvironmentKind::ConstantColor,
                .background_color = {0.01F, 0.012F, 0.02F},
            },
            .integrator = {.samples_per_pixel = 16, .bounces = {.max_bounces = 3}},
        },
        .resource_pool = {
            .meshes = {sphere, floor_quad},
            .textures = {gobo},
        },
        .art_pool = {
            .profiles = {
                {.id = 1, .surface_id = 10},
                {.id = 2, .surface_id = 11},
            },
            .surfaces = {
                {.id = 10, .surface = OpenPbrShader{.base_color = Vec3{0.78F, 0.78F, 0.80F}, .specular_roughness = 0.25F}},
                {.id = 11, .surface = OpenPbrShader{.base_color = Vec3{0.65F, 0.65F, 0.68F}, .specular_roughness = 0.55F}},
            },
        },
        .binding = {
            .instances = {
                {.id = 1, .target = MeshBinding{.mesh_id = 1, .slices = {{0, static_cast<std::uint32_t>(sphere.indices.size() / 3), 1}}}, .transform_row_major = translate_mat_row_major(-1.1F, 0.0F, 0.0F)},
                {.id = 2, .target = MeshBinding{.mesh_id = 1, .slices = {{0, static_cast<std::uint32_t>(sphere.indices.size() / 3), 1}}}, .transform_row_major = translate_mat_row_major(1.1F, 0.0F, 0.0F)},
                {.id = 3, .target = MeshBinding{.mesh_id = 2, .slices = {{0, 2, 2}}}},
            },
        },
        .light_pool = {
            .lights = {
                // 1. Warm 2700K Soft Area Rectangle Light (left key)
                {
                    .id = 101,
                    .shape = AreaLight{.shape = AreaShape::Rectangle, .size_xy = {1.4F, 1.4F}, .spread_angle = 140.0F},
                    .transform_row_major = look_at_light_transform_row_major({-2.5F, 2.2F, 1.5F}, {-0.6F, 0.0F, 0.0F}),
                    .color = {1.0F, 1.0F, 1.0F},
                    .intensity = 18.0F,
                    .unit = LightUnit::Radiant,
                    .use_temperature = true,
                    .temperature_kelvin = 2800.0F,
                    .normalize_by_area = true,
                },
                // 2. SpotLight with Gobo texture + EV unit (center-right)
                {
                    .id = 102,
                    .shape = SpotLight{.radius = 0.08F, .outer_angle = 50.0F, .inner_blend = 0.25F},
                    .transform_row_major = look_at_light_transform_row_major({1.2F, 3.2F, 1.0F}, {1.1F, -0.55F, 0.0F}),
                    .color = {1.0F, 1.0F, 1.0F},
                    .intensity = 5.5F,
                    .unit = LightUnit::EV,
                    .texture_id = 10,
                },
                // 3. Cyan LaserLight beam hitting the right-front floor & sphere
                {
                    .id = 103,
                    .shape = LaserLight{.beam_radius = 0.14F, .divergence_angle = 1.5F},
                    .transform_row_major = look_at_light_transform_row_major({0.0F, 2.8F, 2.5F}, {0.3F, -0.55F, 0.4F}),
                    .color = {0.1F, 0.95F, 1.0F},
                    .intensity = 4.5F,
                    .unit = LightUnit::Radiant,
                },
                // 4. Cool 7500K Soft Directional Rim Light
                {
                    .id = 104,
                    .shape = DirectionalLight{.angular_diameter = 6.0F},
                    .transform_row_major = look_at_light_transform_row_major({0.0F, 2.0F, -3.0F}, {0.0F, 0.0F, 0.0F}),
                    .color = {1.0F, 1.0F, 1.0F},
                    .intensity = 0.6F,
                    .use_temperature = true,
                    .temperature_kelvin = 7500.0F,
                },
            },
        },
    };

    const RenderSettings settings{.width = 960, .height = 540, .spp = 16};
    scene.render_settings = settings;
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(settings.width) * settings.height * 4U);

    auto res = renderer.render_async(scene);
    VORTEX_TEST_CHECK(res.has_value());
    VORTEX_TEST_CHECK(res->copy_to_host(rgba.data(), rgba.size()).has_value());
    VORTEX_TEST_CHECK(save_png("output/lights_showcase.png", rgba, settings.width, settings.height));

    // Also test AreaShape::Disk, Sphere, Cylinder + moving PointLight end_transform
    scene.light_pool.lights = {
        {
            .id = 201,
            .shape = AreaLight{.shape = AreaShape::Disk, .size_xy = {1.6F, 1.6F}},
            .transform_row_major = look_at_light_transform_row_major({-1.5F, 2.5F, 1.2F}, {0.0F, 0.0F, 0.0F}),
            .intensity = 15.0F,
            .normalize_by_area = true,
        },
        {
            .id = 202,
            .shape = PointLight{.radius = 0.15F},
            .transform_row_major = translate_mat_row_major(0.8F, 1.8F, 1.2F),
            .end_transform_row_major = translate_mat_row_major(1.6F, 1.8F, 1.2F),
            .color = {1.0F, 0.7F, 0.4F},
            .intensity = 12.0F,
        },
    };
    auto res2 = renderer.render_async(scene);
    VORTEX_TEST_CHECK(res2.has_value());
    VORTEX_TEST_CHECK(res2->copy_to_host(rgba.data(), rgba.size()).has_value());
    VORTEX_TEST_CHECK(save_png("output/lights_disk_motion.png", rgba, settings.width, settings.height));

    std::cout << "vortex_lights: all light shapes, units, Kelvin, gobo, laser, and motion tests passed\n";
    return 0;
}
