#pragma once

#include <openpbr_vec_cuda.hpp>
#include <interop/openpbr_interop_cuda.h>
#include <openpbr.h>

#include <vortex/gpu_scene.hpp>

namespace vortex::device {

__device__ __forceinline__ float luminance(const vec3 c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

__device__ __forceinline__ OpenPBR_Basis openpbr_make_basis_from_normal(const vec3 n_in) {
    const vec3 n = normalize(n_in);
    const float sign_z = n.z >= 0.0f ? 1.0f : -1.0f;
    const float a = -1.0f / (sign_z + n.z);
    const float b = n.x * n.y * a;
    const vec3 t(1.0f + sign_z * n.x * n.x * a, sign_z * b, -sign_z * n.x);
    const vec3 bit(b, sign_z + n.y * n.y * a, -n.y);
    OpenPBR_Basis basis{};
    basis.t = t;
    basis.b = bit;
    basis.n = n;
    return basis;
}

__device__ __forceinline__ vec3 openpbr_to_world(const OpenPBR_Basis& basis, const vec3 v) {
    return basis.t * v.x + basis.b * v.y + basis.n * v.z;
}

__device__ __forceinline__ OpenPBR_ResolvedInputs openpbr_resolve_inputs(
    const vortex::gpu::GpuOpenPbrShader& s,
    const vec3 normal_world,
    const vec3 coat_normal_world) {
    OpenPBR_ResolvedInputs in = openpbr_make_default_resolved_inputs();

    // Base
    in.base_weight = clamp(s.base_weight, 0.0f, 1.0f);
    in.base_color = clamp(vec3(s.base_color[0], s.base_color[1], s.base_color[2]), 0.0f, 1.0f);
    in.base_diffuse_roughness = clamp(s.base_diffuse_roughness, 0.0f, 1.0f);
    in.base_metalness = clamp(s.base_metalness, 0.0f, 1.0f);

    // Subsurface
    in.subsurface_weight = clamp(s.subsurface_weight, 0.0f, 1.0f);
    in.subsurface_color = clamp(vec3(s.subsurface_color[0], s.subsurface_color[1], s.subsurface_color[2]), 0.0f, 1.0f);
    in.subsurface_radius = fmaxf(s.subsurface_radius, 0.0f);
    in.subsurface_radius_scale = max(vec3(s.subsurface_radius_scale[0], s.subsurface_radius_scale[1], s.subsurface_radius_scale[2]), 0.0f);
    in.subsurface_scatter_anisotropy = clamp(s.subsurface_scatter_anisotropy, -0.99f, 0.99f);

    // Specular (glTF 2.0 KHR_materials_specular allows specularColorFactor > 1.0)
    in.specular_weight = fmaxf(s.specular_weight, 0.0f);
    in.specular_color = max(vec3(s.specular_color[0], s.specular_color[1], s.specular_color[2]), 0.0f);
    // OpenPBR already bounds microfacet alpha internally.
    in.specular_roughness = clamp(s.specular_roughness, 0.0f, 1.0f);
    in.specular_roughness_anisotropy = clamp(s.specular_roughness_anisotropy, 0.0f, 1.0f);
    in.specular_ior = clamp(s.specular_ior, 1.0f, 4.0f);
    const float spec_rot_rad = s.specular_anisotropy_rotation * 6.28318530718f;
    in.specular_anisotropy_rotation_cos_sin = vec2(cosf(spec_rot_rad), sinf(spec_rot_rad));

    // Coat
    in.coat_weight = clamp(s.coat_weight, 0.0f, 1.0f);
    in.coat_color = clamp(vec3(s.coat_color[0], s.coat_color[1], s.coat_color[2]), 0.0f, 1.0f);
    in.coat_roughness = clamp(s.coat_roughness, 0.0f, 1.0f);
    in.coat_roughness_anisotropy = clamp(s.coat_roughness_anisotropy, 0.0f, 1.0f);
    in.coat_ior = clamp(s.coat_ior, 1.0f, 4.0f);
    in.coat_darkening = clamp(s.coat_darkening, 0.0f, 1.0f);
    const float coat_rot_rad = s.coat_anisotropy_rotation * 6.28318530718f;
    in.coat_anisotropy_rotation_cos_sin = vec2(cosf(coat_rot_rad), sinf(coat_rot_rad));

    // Fuzz
    in.fuzz_weight = clamp(s.fuzz_weight, 0.0f, 1.0f);
    in.fuzz_color = clamp(vec3(s.fuzz_color[0], s.fuzz_color[1], s.fuzz_color[2]), 0.0f, 1.0f);
    in.fuzz_roughness = clamp(s.fuzz_roughness, 0.0f, 1.0f);

    // Transmission / volume
    in.transmission_weight = clamp(s.transmission_weight, 0.0f, 1.0f);
    in.transmission_color = clamp(vec3(s.transmission_color[0], s.transmission_color[1], s.transmission_color[2]), 0.0f, 1.0f);
    in.transmission_depth = fmaxf(s.transmission_depth, 0.0f);
    in.transmission_scatter = max(vec3(s.transmission_scatter[0], s.transmission_scatter[1], s.transmission_scatter[2]), 0.0f);
    in.transmission_scatter_anisotropy = clamp(s.transmission_scatter_anisotropy, -0.99f, 0.99f);
    in.transmission_dispersion_scale = clamp(s.transmission_dispersion_scale, 0.0f, 1.0f);
    in.transmission_dispersion_abbe_number = fmaxf(s.transmission_dispersion_abbe_number, 1.0f);

    // Thin-film
    in.thin_film_weight = clamp(s.thin_film_weight, 0.0f, 1.0f);
    in.thin_film_thickness = fmaxf(s.thin_film_thickness, 0.0f);
    in.thin_film_ior = clamp(s.thin_film_ior, 1.0f, 4.0f);

    // Emission
    in.emission_luminance = fmaxf(s.emission_luminance, 0.0f);
    in.emission_color = max(vec3(s.emission_color[0], s.emission_color[1], s.emission_color[2]), 0.0f);

    // Geometry
    in.geometry_opacity = clamp(s.geometry_opacity, 0.0f, 1.0f);
    in.geometry_thin_walled = (s.geometry_thin_walled != 0U);
    in.geometry_basis = openpbr_make_basis_from_normal(normal_world);
    in.geometry_coat_basis = openpbr_make_basis_from_normal(coat_normal_world);
    return in;
}

__device__ __forceinline__ OpenPBR_PreparedBsdf vortex_openpbr_prepare(
    const OpenPBR_ResolvedInputs& inputs,
    const vec3 path_throughput,
    const vec3 view_dir) {
    return ::openpbr_prepare(
        inputs,
        path_throughput,
        OpenPBR_BaseRgbWavelengths_nm,
        OpenPBR_VacuumIor,
        normalize(view_dir));
}

__device__ __forceinline__ vec3 vortex_openpbr_eval(
    const OpenPBR_PreparedBsdf& prepared,
    const vec3 light_dir,
    const float diffuse_scale = 1.0f) {
    const OpenPBR_DiffuseSpecular val = ::openpbr_eval(prepared, normalize(light_dir));
    return val.diffuse * diffuse_scale + val.specular;
}

__device__ __forceinline__ bool vortex_openpbr_sample(
    const OpenPBR_PreparedBsdf& prepared,
    const vec3 rand3,
    vec3& out_light_dir,
    vec3& out_weight,
    float& out_pdf,
    std::uint32_t& out_lobe_kind,
    bool& out_transmission,
    bool& out_delta,
    const float diffuse_scale) {
    OpenPBR_DiffuseSpecular ds_weight{};
    OpenPBR_BsdfLobeType sampled_type = OpenPBR_BsdfLobeTypeNone;
    ::openpbr_sample(prepared, rand3, out_light_dir, ds_weight, out_pdf, sampled_type);
    if (out_pdf <= 1.0e-6f || sampled_type == OpenPBR_BsdfLobeTypeNone) {
        out_weight = vec3(0.0f);
        return false;
    }
    out_weight = ds_weight.diffuse * diffuse_scale + ds_weight.specular;
    out_delta = (sampled_type & OpenPBR_BsdfLobeTypeSpecular) != 0;
    out_lobe_kind = ((sampled_type & OpenPBR_BsdfLobeTypeDiffuse) != 0) ? 0U : 1U;
    out_transmission = (sampled_type & OpenPBR_BsdfLobeTypeTransmission) != 0;
    return true;
}

} // namespace vortex::device
