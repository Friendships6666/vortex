#include <vortex/gpu_scene.hpp>

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <iostream>
#include <vector>

import vortex;
#include "scene_lowering.hpp"

int main() {
    using namespace vortex;
    SceneData scene{
        .resource_pool = {
            .meshes = {{
                .id = 1,
                .positions = {{-1.0F, 0.0F, 0.0F}, {1.0F, 0.0F, 0.0F}, {0.0F, 1.0F, 0.0F}},
                .indices = {0, 1, 2},
            }},
            .textures = {{
                .id = 3,
                .width = 1,
                .height = 1,
            }},
        },
        .art_pool = {
            .profiles = {{.id = 10, .surface_id = 20}},
            .surfaces = {
                {
                    .id = 2,
                    .surface = OpenPbrShader{
                        .base_color = TextureBinding{.texture_id = 3, .uv_scale = {2.0F, 2.0F}},
                        .base_metalness = 0.1F,
                        .specular_roughness = 0.45F,
                    },
                },
                {
                    .id = 3,
                    .surface = OpenPbrShader{
                        .base_color = Vec3{0.2F, 0.6F, 0.9F},
                        .base_metalness = 0.8F,
                        .specular_roughness = 0.20F,
                    },
                },
                {
                    .id = 20,
                    .surface = MaskedMixShader{
                        .surface_a = 2,
                        .surface_b = 3,
                        .mask = 0.25F,
                    },
                },
            },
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
                .intensity = 3.0F,
            }},
        },
    };

    const auto result = validate_scene(scene);
    assert(result.has_value());

    const auto lowered = vortex::internal::lower_scene(scene, 512, 512);
    assert(lowered.has_value());
    assert(lowered->meshes.size() == 1);
    assert(lowered->textures.size() == 1);
    assert(lowered->slices.size() == 1);
    assert(lowered->instances.size() == 1);
    assert(lowered->art_profiles.size() == 1);
    assert(lowered->openpbr_shaders.size() == 2);
    assert(lowered->openpbr_shaders[0].base_color_tex.texture_index == 0U);
    assert(lowered->masked_mix_shaders.size() == 1);
    assert(std::fabs(lowered->masked_mix_shaders[0].mask - 0.25F) < 1.0e-5F);
    assert(lowered->lights.size() == 1);

    std::cout << "vortex smoke passed\n";
}
