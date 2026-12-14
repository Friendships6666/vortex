module;

#include <algorithm>
#include <expected>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <variant>
#include <vector>

module vortex;

namespace vortex {
namespace {

template <typename T>
bool unique_ids(const std::vector<T>& values) {
    std::unordered_set<Id> ids;
    ids.reserve(values.size());
    for (const auto& value : values) {
        if (value.id == 0 || !ids.insert(value.id).second) {
            return false;
        }
    }
    return true;
}

template <typename T>
const T* find_by_id(const std::vector<T>& values, const Id id) {
    const auto it = std::find_if(values.begin(), values.end(), [id](const T& v) { return v.id == id; });
    return it != values.end() ? &(*it) : nullptr;
}

} // namespace

StatusResult validate_scene(const SceneData& scene) {
    const auto& rp = scene.resource_pool;
    if (!unique_ids(rp.meshes)) return std::unexpected(Error{ErrorCode::DuplicateId, "mesh ids must be non-zero and unique"});
    if (!unique_ids(rp.textures)) return std::unexpected(Error{ErrorCode::DuplicateId, "texture ids must be non-zero and unique"});
    if (!unique_ids(rp.volumes)) return std::unexpected(Error{ErrorCode::DuplicateId, "volume ids must be non-zero and unique"});
    if (!unique_ids(rp.curves)) return std::unexpected(Error{ErrorCode::DuplicateId, "curve ids must be non-zero and unique"});
    if (!unique_ids(rp.programs)) return std::unexpected(Error{ErrorCode::DuplicateId, "program ids must be non-zero and unique"});
    if (!unique_ids(rp.external_textures)) return std::unexpected(Error{ErrorCode::DuplicateId, "external texture ids must be non-zero and unique"});

    const auto& ap = scene.art_pool;
    if (!unique_ids(ap.profiles)) return std::unexpected(Error{ErrorCode::DuplicateId, "art profile ids must be non-zero and unique"});
    if (!unique_ids(ap.surfaces)) return std::unexpected(Error{ErrorCode::DuplicateId, "surface shader ids must be non-zero and unique"});
    if (!unique_ids(ap.volumes)) return std::unexpected(Error{ErrorCode::DuplicateId, "volume art ids must be non-zero and unique"});
    if (!unique_ids(ap.modifiers)) return std::unexpected(Error{ErrorCode::DuplicateId, "surface modifier ids must be non-zero and unique"});
    if (!unique_ids(ap.effects)) return std::unexpected(Error{ErrorCode::DuplicateId, "dynamic effect ids must be non-zero and unique"});

    if (!unique_ids(scene.binding.instances)) return std::unexpected(Error{ErrorCode::DuplicateId, "render instance ids must be non-zero and unique"});
    if (!unique_ids(scene.light_pool.lights)) return std::unexpected(Error{ErrorCode::DuplicateId, "light ids must be non-zero and unique"});

    const auto& env = scene.scene_settings.environment;
    if (env.kind == EnvironmentKind::HdriMap && env.hdri.texture_id != 0 &&
        find_by_id(rp.textures, env.hdri.texture_id) == nullptr) {
        return std::unexpected(Error{ErrorCode::MissingReference, "environment hdri references missing texture"});
    }

    for (const auto& surface : ap.surfaces) {
        if (const auto* mix = std::get_if<MaskedMixShader>(&surface.surface)) {
            if (find_by_id(ap.surfaces, mix->surface_a) == nullptr ||
                find_by_id(ap.surfaces, mix->surface_b) == nullptr) {
                return std::unexpected(Error{ErrorCode::MissingReference, "masked mix shader references missing surface"});
            }
        } else if (const auto* pbr = std::get_if<OpenPbrShader>(&surface.surface)) {
            auto check_tex = [&](const TextureBinding& tb) {
                return tb.texture_id == 0 || find_by_id(rp.textures, tb.texture_id) != nullptr;
            };
            auto check_param = [&](const auto& param) {
                if (const auto* tb = std::get_if<TextureBinding>(&param)) {
                    return check_tex(*tb);
                }
                return true;
            };
            if (!check_param(pbr->base_weight) || !check_param(pbr->base_color) ||
                !check_param(pbr->base_diffuse_roughness) || !check_param(pbr->base_metalness) ||
                !check_param(pbr->subsurface_weight) || !check_param(pbr->subsurface_color) ||
                !check_param(pbr->subsurface_radius) || !check_param(pbr->subsurface_radius_scale) ||
                !check_param(pbr->subsurface_scatter_anisotropy) ||
                !check_param(pbr->specular_weight) || !check_param(pbr->specular_color) ||
                !check_param(pbr->specular_roughness) || !check_param(pbr->specular_roughness_anisotropy) ||
                !check_param(pbr->specular_ior) || !check_param(pbr->specular_anisotropy_rotation) ||
                !check_param(pbr->coat_weight) || !check_param(pbr->coat_color) ||
                !check_param(pbr->coat_roughness) || !check_param(pbr->coat_roughness_anisotropy) ||
                !check_param(pbr->coat_ior) || !check_param(pbr->coat_darkening) ||
                !check_param(pbr->coat_anisotropy_rotation) ||
                !check_param(pbr->fuzz_weight) || !check_param(pbr->fuzz_color) || !check_param(pbr->fuzz_roughness) ||
                !check_param(pbr->transmission_weight) || !check_param(pbr->transmission_color) ||
                !check_param(pbr->transmission_depth) || !check_param(pbr->transmission_scatter) ||
                !check_param(pbr->transmission_scatter_anisotropy) ||
                !check_param(pbr->transmission_dispersion_scale) || !check_param(pbr->transmission_dispersion_abbe_number) ||
                !check_param(pbr->thin_film_weight) || !check_param(pbr->thin_film_thickness) || !check_param(pbr->thin_film_ior) ||
                !check_param(pbr->emission_luminance) || !check_param(pbr->emission_color) ||
                !check_param(pbr->geometry_opacity) ||
                !check_tex(pbr->normal_map) || !check_tex(pbr->coat_normal_map)) {
                return std::unexpected(Error{ErrorCode::MissingReference, "openpbr shader references missing texture"});
            }
        }
    }

    for (const auto& profile : ap.profiles) {
        if (profile.surface_id == 0 && profile.volume_id == 0) {
            return std::unexpected(Error{ErrorCode::EmptyArtData, "art profile must reference a surface or volume"});
        }
        if (profile.surface_id != 0 && find_by_id(ap.surfaces, profile.surface_id) == nullptr) {
            return std::unexpected(Error{ErrorCode::MissingReference, "art profile references missing surface shader"});
        }
        if (profile.volume_id != 0 && find_by_id(ap.volumes, profile.volume_id) == nullptr) {
            return std::unexpected(Error{ErrorCode::MissingReference, "art profile references missing volume art"});
        }
        if (profile.modifier_id != 0 && find_by_id(ap.modifiers, profile.modifier_id) == nullptr) {
            return std::unexpected(Error{ErrorCode::MissingReference, "art profile references missing surface modifier"});
        }
    }

    for (const auto& inst : scene.binding.instances) {
        ErrorCode err_code = ErrorCode::InvalidScene;
        std::string_view err_msg;
        bool ok = true;

        std::visit([&](const auto& target) {
            using T = std::decay_t<decltype(target)>;
            if constexpr (std::is_same_v<T, MeshBinding>) {
                const MeshAsset* mesh = find_by_id(rp.meshes, target.mesh_id);
                if (mesh == nullptr) {
                    ok = false;
                    err_code = ErrorCode::MissingReference;
                    err_msg = "mesh binding references missing mesh";
                    return;
                }
                const std::size_t tri_count = !mesh->indices.empty()
                    ? (mesh->indices.size() / 3)
                    : (mesh->positions.size() / 3);
                for (const auto& slice : target.slices) {
                    if (find_by_id(ap.profiles, slice.art_profile_id) == nullptr) {
                        ok = false;
                        err_code = ErrorCode::MissingReference;
                        err_msg = "mesh slice references missing art profile";
                        return;
                    }
                    if (static_cast<std::size_t>(slice.first_triangle) + slice.triangle_count > tri_count) {
                        ok = false;
                        err_code = ErrorCode::InvalidBinding;
                        err_msg = "mesh slice triangle range out of bounds";
                        return;
                    }
                }
            } else if constexpr (std::is_same_v<T, CurveBinding>) {
                if (find_by_id(rp.curves, target.curve_id) == nullptr) {
                    ok = false;
                    err_code = ErrorCode::MissingReference;
                    err_msg = "curve binding references missing curve";
                }
            } else if constexpr (std::is_same_v<T, VolumeInstance>) {
                if (find_by_id(rp.volumes, target.volume_id) == nullptr ||
                    find_by_id(ap.profiles, target.art_profile_id) == nullptr) {
                    ok = false;
                    err_code = ErrorCode::MissingReference;
                    err_msg = "volume instance references missing resource or art profile";
                }
            } else if constexpr (std::is_same_v<T, ProceduralInstance>) {
                if (find_by_id(rp.programs, target.program_id) == nullptr ||
                    find_by_id(ap.profiles, target.art_profile_id) == nullptr) {
                    ok = false;
                    err_code = ErrorCode::MissingReference;
                    err_msg = "procedural instance references missing program or art profile";
                }
            }
        }, inst.target);

        if (!ok) {
            return std::unexpected(Error{err_code, err_msg});
        }
    }

    return {};
}

} // namespace vortex
