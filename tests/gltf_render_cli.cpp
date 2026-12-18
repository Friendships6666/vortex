#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wsign-conversion"
#pragma clang diagnostic ignored "-Wimplicit-int-conversion"
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#pragma clang diagnostic ignored "-Wimplicit-int-float-conversion"
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#pragma clang diagnostic pop

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <string>
#include <variant>
#include <vector>

import vortex;

namespace {

bool loadPngTexture(const std::string& path, vortex::Id id, vortex::ColorSpace cs,
                    bool luminanceToAlpha, vortex::TextureAsset& out) {
    int w = 0, h = 0, ch = 0;
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &ch, 4);
    if (!data || w <= 0 || h <= 0) {
        if (data) stbi_image_free(data);
        return false;
    }
    const std::size_t nPix = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    out = vortex::TextureAsset{
        .id = id,
        .width = static_cast<std::uint32_t>(w),
        .height = static_cast<std::uint32_t>(h),
        .format = vortex::PixelFormat::RGBA8_UNorm,
        .color_space = cs,
        .wrap_u = vortex::WrapMode::Repeat,
        .wrap_v = vortex::WrapMode::Clamp,
        .filter = vortex::FilterMode::Linear,
        .pixels = std::vector<std::byte>(nPix * 4U),
    };
    for (std::size_t i = 0; i < nPix; ++i) {
        if (luminanceToAlpha) {
            const unsigned char l = data[i * 4U];
            out.pixels[i * 4U + 0] = static_cast<std::byte>(255);
            out.pixels[i * 4U + 1] = static_cast<std::byte>(255);
            out.pixels[i * 4U + 2] = static_cast<std::byte>(255);
            out.pixels[i * 4U + 3] = static_cast<std::byte>(l);
        } else {
            out.pixels[i * 4U + 0] = static_cast<std::byte>(data[i * 4U + 0]);
            out.pixels[i * 4U + 1] = static_cast<std::byte>(data[i * 4U + 1]);
            out.pixels[i * 4U + 2] = static_cast<std::byte>(data[i * 4U + 2]);
            out.pixels[i * 4U + 3] = static_cast<std::byte>(data[i * 4U + 3]);
        }
    }
    stbi_image_free(data);
    return true;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0] << " <input.glb/.gltf> <output.png> [width] [height] [spp]\n";
        return 1;
    }
    const std::string glbPath = argv[1];
    const std::string outPng = argv[2];
    const std::uint32_t width = (argc > 3) ? static_cast<std::uint32_t>(std::stoul(argv[3])) : 2560U;
    const std::uint32_t height = (argc > 4) ? static_cast<std::uint32_t>(std::stoul(argv[4])) : 1440U;
    const std::uint32_t spp = (argc > 5) ? static_cast<std::uint32_t>(std::stoul(argv[5])) : 128U;

    auto loaded = vortex::load_gltf_file(glbPath);
    if (!loaded.has_value()) {
        std::cerr << "Failed to load glTF: " << glbPath << '\n';
        return 1;
    }

    vortex::SceneData sc = std::move(*loaded);
    std::cout << "Loaded glTF: meshes=" << sc.resource_pool.meshes.size()
              << ", instances=" << sc.binding.instances.size()
              << ", textures=" << sc.resource_pool.textures.size()
              << ", lights=" << sc.light_pool.lights.size() << '\n';
    for (std::size_t i = 0; i < sc.binding.instances.size(); ++i) {
        const auto& inst = sc.binding.instances[i];
        std::cout << "  inst[" << i << "]: id=" << inst.id;
        if (const auto* mb = std::get_if<vortex::MeshBinding>(&inst.target)) {
            std::cout << " mesh_id=" << mb->mesh_id << " slices=" << mb->slices.size();
            if (!mb->slices.empty()) std::cout << " prof=" << mb->slices[0].art_profile_id;
        }
        std::cout << '\n';
    }
    for (std::size_t i = 0; i < sc.art_pool.profiles.size(); ++i) {
        std::cout << "  prof[" << i << "]: id=" << sc.art_pool.profiles[i].id
                  << " surf=" << sc.art_pool.profiles[i].surface_id << '\n';
    }
    for (std::size_t i = 0; i < sc.art_pool.surfaces.size(); ++i) {
        std::cout << "  surf[" << i << "]: id=" << sc.art_pool.surfaces[i].id << '\n';
    }

    // If this is the Earth asset (atmo, surface, cloud) with external 4K PNG textures available
    if (glbPath.find("earth-00.glb") != std::string::npos &&
        sc.binding.instances.size() == 3 &&
        sc.art_pool.surfaces.size() >= 4) {
        // Remove opaque blank 'atmo' shell (instance 0); keep [1]=surface, [2]=cloud
        sc.binding.instances.erase(sc.binding.instances.begin());

        // Prevent ellipsoidal cloud shell (593.2 vs 618.13) from intersecting surface due to different rotation
        auto& cm = sc.binding.instances[1].transform_row_major.row_major_values;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                cm[r * 4 + c] *= 1.05F;
            }
        }

        vortex::TextureAsset colorTex, cloudTex;
        if (std::filesystem::exists("/tmp/earth_color_4k.png") &&
            loadPngTexture("/tmp/earth_color_4k.png", 9101U, vortex::ColorSpace::SRGB, false, colorTex)) {
            sc.resource_pool.textures.push_back(std::move(colorTex));
            // surf[2] (id=5) is 'Material.001' (surface)
            if (auto* surf = std::get_if<vortex::OpenPbrShader>(&sc.art_pool.surfaces[2].surface)) {
                surf->base_color = vortex::TextureBinding{.texture_id = 9101U};
                surf->emission_luminance = 0.0F;
                surf->specular_roughness = 0.55F;
            }
        }
        if (std::filesystem::exists("/tmp/earth_clouds_4k.png") &&
            loadPngTexture("/tmp/earth_clouds_4k.png", 9102U, vortex::ColorSpace::Linear, true, cloudTex)) {
            sc.resource_pool.textures.push_back(std::move(cloudTex));
            // surf[3] (id=7) is 'Material' (cloud)
            if (auto* cld = std::get_if<vortex::OpenPbrShader>(&sc.art_pool.surfaces[3].surface)) {
                cld->base_color = vortex::TextureBinding{.texture_id = 9102U};
                cld->alpha_mode = vortex::AlphaMode::Blend;
                cld->geometry_thin_walled = true;
                cld->specular_roughness = 0.85F;
            }
        }
    }

    sc.render_settings = {
        .width = width,
        .height = height,
        .spp = spp,
        .max_bounces = 8,
    };
    sc.scene_settings.environment.kind = vortex::EnvironmentKind::ConstantColor;
    sc.scene_settings.environment.background_color = {0.003F, 0.005F, 0.012F};
    sc.scene_settings.environment.intensity = 0.06F;

    if (sc.light_pool.lights.empty()) {
        const auto& cam = sc.scene_settings.camera.position;
        const float dist = std::max(1.0F, std::sqrt(cam.x * cam.x + cam.y * cam.y + cam.z * cam.z));
        const float sx = cam.x + dist * 1.3F;
        const float sy = cam.y + dist * 0.7F;
        const float sz = cam.z + dist * 0.4F;
        sc.light_pool.lights.push_back({
            .id = 9001,
            .shape = vortex::PointLight{.radius = dist * 0.10F},
            .transform_row_major = {
                1.0F, 0.0F, 0.0F, sx,
                0.0F, 1.0F, 0.0F, sy,
                0.0F, 0.0F, 1.0F, sz,
                0.0F, 0.0F, 0.0F, 1.0F,
            },
            .color = {1.0F, 0.97F, 0.92F},
            .intensity = 28.0F * dist * dist,
        });
    }

    vortex::OptixRenderer renderer;
    std::vector<std::uint8_t> rgba(static_cast<std::size_t>(width) * height * 4U);
    const auto t0 = std::chrono::steady_clock::now();
    auto res = renderer.render_async(sc);
    if (!res.has_value()) {
        std::cerr << "Vortex render_async failed\n";
        return 1;
    }
    if (!res->copy_to_host(rgba.data(), rgba.size()).has_value()) {
        std::cerr << "Vortex copy_to_host failed\n";
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (stbi_write_png(outPng.c_str(), static_cast<int>(width), static_cast<int>(height), 4, rgba.data(), static_cast<int>(width * 4U)) == 0) {
        std::cerr << "Failed to write PNG: " << outPng << '\n';
        return 1;
    }
    std::cout << "Rendered " << width << "x" << height << " @ " << spp << " spp in "
              << ms << " ms -> " << outPng << '\n';
    return 0;
}
