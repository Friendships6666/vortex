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

std::expected<void, Error> validate_surface_shader_references(
    const SurfaceShaderAsset& surface,
    const ResourcePool& rp,
    const ArtPool& ap) {
    auto check_tex = [&](const TextureBinding& tb) {
        return tb.texture_id == 0 || find_by_id(rp.textures, tb.texture_id) != nullptr;
    };
    auto check_param = [&](const auto& param) {
        if (const auto* tb = std::get_if<TextureBinding>(&param)) {
            return check_tex(*tb);
        }
        return true;
    };
    return std::visit([&](const auto& sh) -> std::expected<void, Error> {
        using T = std::decay_t<decltype(sh)>;
        if constexpr (std::is_same_v<T, MaskedMixShader>) {
            if (find_by_id(ap.surfaces, sh.surface_a) == nullptr ||
                find_by_id(ap.surfaces, sh.surface_b) == nullptr ||
                !check_param(sh.mask)) {
                return std::unexpected(Error{ErrorCode::MissingReference, "masked mix shader references missing surface or texture"});
            }
        } else if constexpr (std::is_same_v<T, OpenPbrShader>) {
            if (!check_param(sh.base_weight) || !check_param(sh.base_color) ||
                !check_param(sh.base_diffuse_roughness) || !check_param(sh.base_metalness) ||
                !check_param(sh.subsurface_weight) || !check_param(sh.subsurface_color) ||
                !check_param(sh.subsurface_radius) || !check_param(sh.subsurface_radius_scale) ||
                !check_param(sh.subsurface_scatter_anisotropy) ||
                !check_param(sh.specular_weight) || !check_param(sh.specular_color) ||
                !check_param(sh.specular_roughness) || !check_param(sh.specular_roughness_anisotropy) ||
                !check_param(sh.specular_ior) || !check_param(sh.specular_anisotropy_rotation) ||
                !check_param(sh.coat_weight) || !check_param(sh.coat_color) ||
                !check_param(sh.coat_roughness) || !check_param(sh.coat_roughness_anisotropy) ||
                !check_param(sh.coat_ior) || !check_param(sh.coat_darkening) ||
                !check_param(sh.coat_anisotropy_rotation) ||
                !check_param(sh.fuzz_weight) || !check_param(sh.fuzz_color) || !check_param(sh.fuzz_roughness) ||
                !check_param(sh.transmission_weight) || !check_param(sh.transmission_color) ||
                !check_param(sh.transmission_depth) || !check_param(sh.transmission_scatter) ||
                !check_param(sh.transmission_scatter_anisotropy) ||
                !check_param(sh.transmission_dispersion_scale) || !check_param(sh.transmission_dispersion_abbe_number) ||
                !check_param(sh.thin_film_weight) || !check_param(sh.thin_film_thickness) || !check_param(sh.thin_film_ior) ||
                !check_param(sh.emission_luminance) || !check_param(sh.emission_color) ||
                !check_param(sh.geometry_opacity) ||
                !check_tex(sh.normal_map) || !check_tex(sh.coat_normal_map)) {
                return std::unexpected(Error{ErrorCode::MissingReference, "openpbr shader references missing texture"});
            }
        } else if constexpr (std::is_same_v<T, AnimeShader>) {
            if (!check_param(sh.base_color) || !check_param(sh.shadow_color) ||
                !check_param(sh.threshold) || !check_param(sh.opacity) ||
                !check_param(sh.deep_shadow_color) || !check_tex(sh.ramp_texture) ||
                !check_tex(sh.sdf_face_shadow_map) || !check_param(sh.metalness) ||
                !check_param(sh.roughness) || !check_param(sh.emission_color) ||
                !check_tex(sh.matcap_texture) || !check_tex(sh.normal_map)) {
                return std::unexpected(Error{ErrorCode::MissingReference, "anime shader references missing texture"});
            }
        }
        return {};
    }, surface.surface);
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
        if (auto res = validate_surface_shader_references(surface, rp, ap); !res) {
            return res;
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

std::expected<void, Error> validate_surface_shader_references(
    const SurfaceShaderAsset& surface,
    const ResourcePool& rp,
    const ArtPool& ap) {
    auto check_tex = [&](const TextureBinding& tb) {
        return tb.texture_id == 0 || find_by_id(rp.textures, tb.texture_id) != nullptr;
    };
    auto check_param = [&](const auto& param) {
        if (const auto* tb = std::get_if<TextureBinding>(&param)) {
            return check_tex(*tb);
        }
        return true;
    };
    return std::visit([&](const auto& sh) -> std::expected<void, Error> {
        using T = std::decay_t<decltype(sh)>;
        if constexpr (std::is_same_v<T, MaskedMixShader>) {
            if (find_by_id(ap.surfaces, sh.surface_a) == nullptr ||
                find_by_id(ap.surfaces, sh.surface_b) == nullptr ||
                !check_param(sh.mask)) {
                return std::unexpected(Error{ErrorCode::MissingReference, "masked mix shader references missing surface or texture"});
            }
        } else if constexpr (std::is_same_v<T, OpenPbrShader>) {
            if (!check_param(sh.base_weight) || !check_param(sh.base_color) ||
                !check_param(sh.base_diffuse_roughness) || !check_param(sh.base_metalness) ||
                !check_param(sh.subsurface_weight) || !check_param(sh.subsurface_color) ||
                !check_param(sh.subsurface_radius) || !check_param(sh.subsurface_radius_scale) ||
                !check_param(sh.subsurface_scatter_anisotropy) ||
                !check_param(sh.specular_weight) || !check_param(sh.specular_color) ||
                !check_param(sh.specular_roughness) || !check_param(sh.specular_roughness_anisotropy) ||
                !check_param(sh.specular_ior) || !check_param(sh.specular_anisotropy_rotation) ||
                !check_param(sh.coat_weight) || !check_param(sh.coat_color) ||
                !check_param(sh.coat_roughness) || !check_param(sh.coat_roughness_anisotropy) ||
                !check_param(sh.coat_ior) || !check_param(sh.coat_darkening) ||
                !check_param(sh.coat_anisotropy_rotation) ||
                !check_param(sh.fuzz_weight) || !check_param(sh.fuzz_color) || !check_param(sh.fuzz_roughness) ||
                !check_param(sh.transmission_weight) || !check_param(sh.transmission_color) ||
                !check_param(sh.transmission_depth) || !check_param(sh.transmission_scatter) ||
                !check_param(sh.transmission_scatter_anisotropy) ||
                !check_param(sh.transmission_dispersion_scale) || !check_param(sh.transmission_dispersion_abbe_number) ||
                !check_param(sh.thin_film_weight) || !check_param(sh.thin_film_thickness) || !check_param(sh.thin_film_ior) ||
                !check_param(sh.emission_luminance) || !check_param(sh.emission_color) ||
                !check_param(sh.geometry_opacity) ||
                !check_tex(sh.normal_map) || !check_tex(sh.coat_normal_map)) {
                return std::unexpected(Error{ErrorCode::MissingReference, "openpbr shader references missing texture"});
            }
        } else if constexpr (std::is_same_v<T, AnimeShader>) {
            if (!check_param(sh.base_color) || !check_param(sh.shadow_color) ||
                !check_param(sh.threshold) || !check_param(sh.opacity) ||
                !check_param(sh.deep_shadow_color) || !check_tex(sh.ramp_texture) ||
                !check_tex(sh.sdf_face_shadow_map) || !check_param(sh.metalness) ||
                !check_param(sh.roughness) || !check_param(sh.emission_color) ||
                !check_tex(sh.matcap_texture) || !check_tex(sh.normal_map)) {
                return std::unexpected(Error{ErrorCode::MissingReference, "anime shader references missing texture"});
            }
        }
        return {};
    }, surface.surface);
}

} // namespace vortex
