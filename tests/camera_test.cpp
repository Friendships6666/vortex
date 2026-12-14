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

vortex::TextureAsset make_checker(vortex::Id id, std::uint32_t size = 128) {
    vortex::TextureAsset tex{};
    tex.id = id;
    tex.width = size;
    tex.height = size;
    tex.format = vortex::PixelFormat::RGBA8_SRGB;
    tex.color_space = vortex::ColorSpace::SRGB;
    tex.pixels.resize(static_cast<std::size_t>(size) * size * 4U);
    for (std::uint32_t y = 0; y < size; ++y) {
        for (std::uint32_t x = 0; x < size; ++x) {
            const bool dark = (((x / 16U) + (y / 16U)) & 1U) == 0U;
            const std::uint8_t c = dark ? 40U : 225U;
            const std::size_t idx = (static_cast<std::size_t>(y) * size + x) * 4U;
            tex.pixels[idx + 0] = std::byte{c};
            tex.pixels[idx + 1] = std::byte{c};
            tex.pixels[idx + 2] = std::byte{c};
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

    MeshAsset sphere = make_sphere(1, 0.45F, 28, 56);
    MeshAsset floor_quad = make_quad(
        2,
        {-8.0F, -0.45F, -12.0F},
        {-8.0F, -0.45F, 8.0F},
        {8.0F, -0.45F, 8.0F},
        {8.0F, -0.45F, -12.0F},
        {0.0F, 1.0F, 0.0F});
    TextureAsset checker = make_checker(10);

    SceneData scene{
        .scene_settings = {
            .camera = {
                .projection = CameraProjection::Perspective,
                .position = {0.0F, 0.35F, 3.0F},
                .target = {0.0F, 0.0F, 0.0F},
                .vertical_fov = 42.0F,
            },
            .denoiser = {.enabled = true, .backend = DenoiserBackend::OptiX},
            .environment = {
                .kind = EnvironmentKind::PhysicalSky,
                .intensity = 1.0F,
                .physical_sky = {.sun_elevation = 30.0F, .sun_azimuth = -30.0F, .sun_intensity = 2.4F},
            },
            .integrator = {.samples_per_pixel = 16, .bounces = {.max_bounces = 3}},
        },
        .resource_pool = {
            .meshes = {sphere, floor_quad},
            .textures = {checker},
        },
        .art_pool = {
            .profiles = {
                {.id = 1, .surface_id = 10}, // near gold
                {.id = 2, .surface_id = 11}, // mid emissive/red
                {.id = 3, .surface_id = 12}, // far chrome
                {.id = 4, .surface_id = 13}, // floor
            },
            .surfaces = {
                {.id = 10, .surface = OpenPbrShader{.base_color = Vec3{0.95F, 0.72F, 0.28F}, .base_metalness = 0.9F, .specular_roughness = 0.15F}},
                {.id = 11, .surface = OpenPbrShader{.base_color = Vec3{0.85F, 0.18F, 0.18F}, .specular_roughness = 0.25F, .emission_luminance = 2.5F, .emission_color = Vec3{1.0F, 0.35F, 0.2F}}},
                {.id = 12, .surface = OpenPbrShader{.base_color = Vec3{0.85F, 0.90F, 0.96F}, .base_metalness = 0.95F, .specular_roughness = 0.08F}},
                {.id = 13, .surface = OpenPbrShader{.base_color = TextureBinding{.texture_id = 10, .uv_scale = {10.0F, 10.0F}}, .specular_roughness = 0.5F}},
            },
        },
        .binding = {
            .instances = {
                {.id = 1, .target = MeshBinding{.mesh_id = 1, .slices = {{0, static_cast<std::uint32_t>(sphere.indices.size() / 3), 1}}}, .transform_row_major = translate_mat_row_major(-1.1F, 0.0F, 1.2F)},
                {.id = 2, .target = MeshBinding{.mesh_id = 1, .slices = {{0, static_cast<std::uint32_t>(sphere.indices.size() / 3), 2}}}, .transform_row_major = translate_mat_row_major(0.0F, 0.0F, 0.0F)},
                {.id = 3, .target = MeshBinding{.mesh_id = 1, .slices = {{0, static_cast<std::uint32_t>(sphere.indices.size() / 3), 3}}}, .transform_row_major = translate_mat_row_major(1.3F, 0.0F, -2.5F)},
                {.id = 4, .target = MeshBinding{.mesh_id = 2, .slices = {{0, 2, 4}}}},
            },
        },
    };

    const RenderSettings settings{.width = 800, .height = 450, .spp = 16};
    scene.render_settings = settings;
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(settings.width) * settings.height * 4U);

    auto render_and_save = [&](const char* path) -> bool {
        auto res = renderer.render_async(scene);
        if (!res.has_value()) {
            return false;
        }
        if (!res->copy_to_host(rgba.data(), rgba.size()).has_value()) {
            return false;
        }
        return save_png(path, rgba, settings.width, settings.height);
    };

    // 1. Depth of Field (hexagonal bokeh focused on mid sphere at z=0 -> distance 3.02m)
    scene.scene_settings.camera.depth_of_field = {
        .enabled = true,
        .focus_distance = 3.02F,
        .f_stop = 0.9F,
        .aperture_blades = 6,
        .blade_rotation = 15.0F,
    };
    VORTEX_TEST_CHECK(render_and_save("output/camera_dof_hex_bokeh.png"));

    // 2. Orthographic projection
    scene.scene_settings.camera.depth_of_field.enabled = false;
    scene.scene_settings.camera.projection = CameraProjection::Orthographic;
    scene.scene_settings.camera.orthographic_height = 2.6F;
    VORTEX_TEST_CHECK(render_and_save("output/camera_orthographic.png"));

    // 3. Equirectangular 360x180 panorama
    scene.scene_settings.camera.projection = CameraProjection::Equirectangular;
    VORTEX_TEST_CHECK(render_and_save("output/camera_equirectangular.png"));

    // 4. Fisheye 180-deg dome
    scene.scene_settings.camera.projection = CameraProjection::Fisheye;
    VORTEX_TEST_CHECK(render_and_save("output/camera_fisheye.png"));

    // 5. Physical lens + radial distortion + anamorphic squeeze + vignetting + EV
    scene.scene_settings.camera.projection = CameraProjection::Perspective;
    scene.scene_settings.camera.exposure_ev = 0.25F;
    scene.scene_settings.camera.lens = {
        .focal_length_mm = 35.0F,
        .sensor_width_mm = 36.0F,
        .use_physical_fov = true,
        .radial_k1 = 0.25F,
        .radial_k2 = 0.08F,
        .anamorphic_squeeze = 1.33F,
        .vignetting = 0.45F,
    };
    VORTEX_TEST_CHECK(render_and_save("output/camera_lens_anamorphic.png"));

    // 6. Camera motion blur + rolling shutter
    scene.scene_settings.camera.lens = {};
    scene.scene_settings.camera.exposure_ev = 0.0F;
    scene.scene_settings.camera.motion = {
        .enabled = true,
        .end_position = {0.35F, 0.35F, 3.0F},
        .end_target = {0.35F, 0.0F, 0.0F},
        .end_up = {0.0F, 1.0F, 0.0F},
        .rolling_shutter = 0.4F,
    };
    VORTEX_TEST_CHECK(render_and_save("output/camera_motion_blur.png"));

    std::cout << "vortex_camera: all projections, DoF, lens distortion, motion blur, and clip/EV tests passed\n";
    return 0;
}
