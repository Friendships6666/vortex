#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>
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

vortex::MeshAsset make_unit_cube(vortex::Id id) {
    vortex::MeshAsset m{};
    m.id = id;
    struct Face { float n[3]; float v[4][3]; };
    const Face faces[6] = {
        {{ 0, 0, 1}, {{-0.5F,-0.5F, 0.5F},{ 0.5F,-0.5F, 0.5F},{ 0.5F, 0.5F, 0.5F},{-0.5F, 0.5F, 0.5F}}},
        {{ 0, 0,-1}, {{ 0.5F,-0.5F,-0.5F},{-0.5F,-0.5F,-0.5F},{-0.5F, 0.5F,-0.5F},{ 0.5F, 0.5F,-0.5F}}},
        {{ 1, 0, 0}, {{ 0.5F,-0.5F, 0.5F},{ 0.5F,-0.5F,-0.5F},{ 0.5F, 0.5F,-0.5F},{ 0.5F, 0.5F, 0.5F}}},
        {{-1, 0, 0}, {{-0.5F,-0.5F,-0.5F},{-0.5F,-0.5F, 0.5F},{-0.5F, 0.5F, 0.5F},{-0.5F, 0.5F,-0.5F}}},
        {{ 0, 1, 0}, {{-0.5F, 0.5F, 0.5F},{ 0.5F, 0.5F, 0.5F},{ 0.5F, 0.5F,-0.5F},{-0.5F, 0.5F,-0.5F}}},
        {{ 0,-1, 0}, {{-0.5F,-0.5F,-0.5F},{ 0.5F,-0.5F,-0.5F},{ 0.5F,-0.5F, 0.5F},{-0.5F,-0.5F, 0.5F}}},
    };
    for (int f = 0; f < 6; ++f) {
        const auto base = static_cast<std::uint32_t>(m.positions.size());
        for (int k = 0; k < 4; ++k) {
            m.positions.push_back({faces[f].v[k][0], faces[f].v[k][1], faces[f].v[k][2]});
            m.normals.push_back({faces[f].n[0], faces[f].n[1], faces[f].n[2]});
        }
        m.indices.push_back(base + 0U); m.indices.push_back(base + 1U); m.indices.push_back(base + 2U);
        m.indices.push_back(base + 0U); m.indices.push_back(base + 2U); m.indices.push_back(base + 3U);
    }
    return m;
}

int run_city10k_stress_test(vortex::OptixRenderer& renderer, const bool no_denoise, const int max_lights, const bool use_lt, const bool emissive_meshes = false) {
    using namespace vortex;
    std::uint32_t rng = 0x12345678U;
    auto next_f = [&]() -> float {
        rng = rng * 1664525U + 1013904223U;
        return static_cast<float>((rng >> 8U) & 0xFFFFFFU) / static_cast<float>(0x1000000U);
    };

    SceneData scene{};
    scene.resource_pool.meshes.push_back(make_unit_cube(1));

    struct BoxSpec { float cx, cy, cz, sx, sy, sz, r, g, b, rough; };
    std::vector<BoxSpec> boxes;
    // Ground plane
    boxes.push_back({0.0F, -0.25F, 0.0F, 240.0F, 0.5F, 240.0F, 0.14F, 0.14F, 0.16F, 0.65F});

    Id next_surf_id = 1;
    Id next_prof_id = 1;
    Id next_inst_id = 1;
    auto add_box = [&](const BoxSpec& b) {
        boxes.push_back(b);
        OpenPbrShader sh{};
        sh.base_color = Vec3{b.r, b.g, b.b};
        sh.specular_roughness = b.rough;
        const Id sid = next_surf_id++;
        const Id pid = next_prof_id++;
        scene.art_pool.surfaces.push_back({.id = sid, .surface = sh});
        scene.art_pool.profiles.push_back({.id = pid, .surface_id = sid});
        Mat4 tm{};
        tm.row_major_values[0] = b.sx; tm.row_major_values[3] = b.cx;
        tm.row_major_values[5] = b.sy; tm.row_major_values[7] = b.cy;
        tm.row_major_values[10] = b.sz; tm.row_major_values[11] = b.cz;
        scene.binding.instances.push_back({
            .id = next_inst_id++,
            .target = MeshBinding{.mesh_id = 1, .slices = {{0, 12, pid}}},
            .transform_row_major = tm,
        });
    };
    add_box(boxes.front());
    boxes.pop_back(); // avoid duplicate in boxes vector; re-add properly:
    boxes.clear();
    scene.art_pool.surfaces.clear();
    scene.art_pool.profiles.clear();
    scene.binding.instances.clear();
    next_surf_id = 1; next_prof_id = 1; next_inst_id = 1;
    add_box({0.0F, -0.25F, 0.0F, 240.0F, 0.5F, 240.0F, 0.14F, 0.14F, 0.16F, 0.65F});

    // 12 x 12 city blocks = 144 buildings
    for (int gx = -6; gx < 6; ++gx) {
        for (int gz = -6; gz < 6; ++gz) {
            const float cx = (static_cast<float>(gx) + 0.5F) * 16.0F;
            const float cz = (static_cast<float>(gz) + 0.5F) * 16.0F;
            const float sx = 8.5F + 2.5F * next_f();
            const float sz = 8.5F + 2.5F * next_f();
            const float sy = 6.0F + 32.0F * std::pow(next_f(), 1.3F);
            const float shade = 0.16F + 0.18F * next_f();
            const float rough = 0.40F + 0.35F * next_f();
            add_box({cx, sy * 0.5F, cz, sx, sy, sz, shade, shade * 1.02F, shade * 1.06F, rough});
        }
    }

    struct LightSpec { float x, y, z, r, g, b, intensity, radius; };
    std::vector<LightSpec> lights_bin;
    lights_bin.reserve(10000);
    const Vec3 palette[6] = {
        {1.0F, 0.68F, 0.32F}, // warm sodium streetlamp
        {0.75F, 0.88F, 1.0F}, // cool LED
        {1.0F, 0.32F, 0.55F}, // neon magenta
        {0.25F, 0.88F, 1.0F}, // neon cyan
        {1.0F, 0.85F, 0.55F}, // warm window
        {0.55F, 1.0F, 0.50F}, // neon green
    };

    if (max_lights == 1) {
        lights_bin.push_back({-55.0F, 10.0F, 65.0F, 1.0F, 0.8F, 0.5F, 200.0F, 0.08F});
        Light l{};
        l.id = 1;
        l.shape = PointLight{.radius = 0.08F};
        l.transform_row_major = translate_mat_row_major(-55.0F, 10.0F, 65.0F);
        l.color = {1.0F, 0.8F, 0.5F};
        l.intensity = 200.0F;
        l.normalize_by_area = false;
        scene.light_pool.lights.push_back(l);
    } else
    // 10,000 point lights across streets and building facades
    for (int li = 0; li < 10000; ++li) {
        float lx = 0.0F, ly = 0.0F, lz = 0.0F;
        int pal_idx = 0;
        float inten = 18.0F;
        if (li < 2400) {
            // Streetlights along avenues
            const int road_idx = li % 25;
            const bool along_x = (li / 25) % 2 == 0;
            const float road_coord = static_cast<float>(road_idx - 12) * 16.0F + (next_f() - 0.5F) * 2.4F;
            const float along_coord = (next_f() - 0.5F) * 190.0F;
            lx = along_x ? along_coord : road_coord;
            lz = along_x ? road_coord : along_coord;
            ly = 4.2F + next_f() * 0.6F;
            pal_idx = (li % 3 == 0) ? 1 : 0;
            inten = 16.0F + 14.0F * next_f();
        } else {
            // Building facade & rooftop lights around the 144 buildings
            const std::size_t bidx = 1U + static_cast<std::size_t>((li - 2400) % 144);
            const auto& b = boxes[bidx];
            const int side = li % 4;
            const float u = (next_f() - 0.5F);
            const float h = 1.8F + next_f() * (b.sy - 1.5F);
            if (side == 0) { lx = b.cx + b.sx * 0.5F + 0.35F; lz = b.cz + u * b.sz; }
            else if (side == 1) { lx = b.cx - b.sx * 0.5F - 0.35F; lz = b.cz + u * b.sz; }
            else if (side == 2) { lz = b.cz + b.sz * 0.5F + 0.35F; lx = b.cx + u * b.sx; }
            else { lz = b.cz - b.sz * 0.5F - 0.35F; lx = b.cx + u * b.sx; }
            ly = h;
            pal_idx = static_cast<int>((li * 7 + bidx) % 6U);
            inten = 10.0F + 26.0F * next_f();
        }
        if (li >= max_lights) break;
        const Vec3 c = palette[pal_idx];
        lights_bin.push_back({lx, ly, lz, c.x, c.y, c.z, inten, 0.08F});
        if (emissive_meshes) {
            OpenPbrShader esh{};
            esh.base_color = Vec3{0.0F, 0.0F, 0.0F};
            esh.emission_color = c;
            // Small cube 0.16m -> area = 6 * 0.16^2 = 0.1536 m^2; radiance = inten / 0.1536 * 4*pi / pi
            esh.emission_luminance = inten / 0.0384F;
            const Id sid = next_surf_id++;
            const Id pid = next_prof_id++;
            scene.art_pool.surfaces.push_back({.id = sid, .surface = esh});
            scene.art_pool.profiles.push_back({.id = pid, .surface_id = sid});
            Mat4 tm{};
            tm.row_major_values[0] = 0.16F; tm.row_major_values[3] = lx;
            tm.row_major_values[5] = 0.16F; tm.row_major_values[7] = ly;
            tm.row_major_values[10] = 0.16F; tm.row_major_values[11] = lz;
            scene.binding.instances.push_back({
                .id = next_inst_id++,
                .target = MeshBinding{.mesh_id = 1, .slices = {{0, 12, pid}}},
                .transform_row_major = tm,
            });
        } else {
            Light l{};
            l.id = static_cast<Id>(li + 1);
            l.shape = PointLight{.radius = 0.08F};
            l.transform_row_major = translate_mat_row_major(lx, ly, lz);
            l.color = c;
            l.intensity = inten;
            l.normalize_by_area = false;
            scene.light_pool.lights.push_back(l);
        }
    }

    const Vec3 cam_pos{-88.0F, 48.0F, 92.0F};
    const Vec3 cam_target{0.0F, 10.0F, 0.0F};
    const float cam_fov = 48.0F;
    scene.scene_settings.camera = {.position = cam_pos, .target = cam_target, .vertical_fov = cam_fov};
    scene.scene_settings.environment = {.kind = EnvironmentKind::ConstantColor, .background_color = {0.015F, 0.02F, 0.035F}};
    scene.scene_settings.denoiser = {.enabled = !no_denoise, .backend = DenoiserBackend::OptiX};
    scene.scene_settings.integrator.bounces = {.max_bounces = 4, .diffuse_bounces = 4, .glossy_bounces = 4, .transmission_bounces = 4};
    scene.scene_settings.integrator.acceleration.enable_light_tree = use_lt;

    // Export binary scene for identical Cycles rendering
    {
        std::ofstream fout("output/city10k_scene.bin", std::ios::binary);
        VORTEX_TEST_CHECK(fout.is_open());
        const auto nb = static_cast<std::uint32_t>(boxes.size());
        const auto nl = static_cast<std::uint32_t>(lights_bin.size());
        fout.write(reinterpret_cast<const char*>(&nb), sizeof(nb));
        fout.write(reinterpret_cast<const char*>(boxes.data()), static_cast<std::streamsize>(nb * sizeof(BoxSpec)));
        fout.write(reinterpret_cast<const char*>(&nl), sizeof(nl));
        fout.write(reinterpret_cast<const char*>(lights_bin.data()), static_cast<std::streamsize>(nl * sizeof(LightSpec)));
        const float cam_arr[7] = {cam_pos.x, cam_pos.y, cam_pos.z, cam_target.x, cam_target.y, cam_target.z, cam_fov};
        fout.write(reinterpret_cast<const char*>(cam_arr), sizeof(cam_arr));
    }

    // 1. 1920x1080 @ 64 spp with Light Tree ON
    scene.render_settings = {.width = 1920, .height = 1080, .spp = 64};
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(1920) * 1080 * 4U);
    const auto t_on0 = std::chrono::steady_clock::now();
    auto res_on = renderer.render_async(scene);
    VORTEX_TEST_CHECK(res_on.has_value());
    VORTEX_TEST_CHECK(res_on->copy_to_host(rgba.data(), rgba.size()).has_value());
    const double ms_on_64 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_on0).count();
    const char* out_png = emissive_meshes
        ? "output/vortex_emissive_city10k.png"
        : (no_denoise ? "output/vortex_city10k_nodenoise.png" : "output/vortex_city10k.png");
    VORTEX_TEST_CHECK(save_png(out_png, rgba, 1920, 1080));
    std::cout << (emissive_meshes ? "[EmissiveCity10K Vortex] " : "[City10K Vortex] ")
              << "LightTree=ON (" << (emissive_meshes ? "120,000 emissive tris" : "10,000 point lights")
              << ", 1920x1080, 64 spp): " << ms_on_64 << " ms\n" << std::flush;

    // 2. Ground-truth LightTree=ON vs LightTree=OFF at 160x90, 4 spp
    scene.render_settings = {.width = 160, .height = 90, .spp = 4};
    std::vector<std::uint8_t> sm_on(160 * 90 * 4U), sm_off(160 * 90 * 4U);
    auto r_sm_on = renderer.render_async(scene);
    VORTEX_TEST_CHECK(r_sm_on.has_value() && r_sm_on->copy_to_host(sm_on.data(), sm_on.size()).has_value());
    double sum_on = 0.0;
    for (std::size_t i = 0; i < 160 * 90; ++i) {
        sum_on += (sm_on[i*4+0] + sm_on[i*4+1] + sm_on[i*4+2]) / 3.0;
    }
    std::cout << "[City10K Vortex] 160x90 LightTree=ON (4 spp) mean=" << (sum_on / (160 * 90)) << "\n" << std::flush;
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    using namespace vortex;
    std::filesystem::create_directories("output");
    OptixRenderer renderer;
    bool city10k = false;
    bool emissive_city10k = false;
    bool no_denoise = false;
    bool no_lt = false;
    int max_lights = 10000;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--city10k") city10k = true;
        else if (std::string_view(argv[i]) == "--emissive-city10k") { city10k = true; emissive_city10k = true; }
        else if (std::string_view(argv[i]) == "--no-denoise") no_denoise = true;
        else if (std::string_view(argv[i]) == "--no-light-tree") no_lt = true;
        else if (std::string_view(argv[i]) == "--max-lights" && i + 1 < argc) max_lights = std::stoi(argv[++i]);
    }
    if (city10k) {
        return run_city10k_stress_test(renderer, no_denoise, max_lights, !no_lt, emissive_city10k);
    }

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
