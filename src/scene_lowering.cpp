#include <vortex/gpu_scene.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

import vortex;
#include "scene_lowering.hpp"

namespace vortex::internal {
namespace {

constexpr float kPi = 3.14159265358979323846F;

template <typename ParamT, typename ValT>
ValT resolve_param_value(const ParamT& param, const ValT& fallback) {
    if (const auto* val = std::get_if<ValT>(&param)) {
        return *val;
    }
    return fallback;
}

gpu::GpuTextureBinding lower_texture_binding(
    const TextureBinding& tb,
    const std::unordered_map<Id, std::uint32_t>& tex_index_by_id) {
    gpu::GpuTextureBinding out{};
    if (tb.texture_id == 0) {
        return out;
    }
    const auto it = tex_index_by_id.find(tb.texture_id);
    if (it == tex_index_by_id.end()) {
        return out;
    }
    out.texture_index = it->second;
    out.uv_set = tb.uv_set;
    out.channel = tb.channel;
    out.uv_scale[0] = tb.uv_scale.x;
    out.uv_scale[1] = tb.uv_scale.y;
    out.uv_offset[0] = tb.uv_offset.x;
    out.uv_offset[1] = tb.uv_offset.y;
    out.uv_rotation = tb.uv_rotation;
    out.factor[0] = tb.factor.x;
    out.factor[1] = tb.factor.y;
    out.factor[2] = tb.factor.z;
    out.factor[3] = tb.factor.w;
    return out;
}

template <typename ParamT>
gpu::GpuTextureBinding lower_art_param_tex(
    const ParamT& param,
    const std::unordered_map<Id, std::uint32_t>& tex_index_by_id) {
    if (const auto* tb = std::get_if<TextureBinding>(&param)) {
        return lower_texture_binding(*tb, tex_index_by_id);
    }
    return gpu::GpuTextureBinding{};
}

Vec3 normalize_or(Vec3 v, Vec3 fallback) {
    const float len = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len <= 1.0e-7F) return fallback;
    return {v.x / len, v.y / len, v.z / len};
}

Vec3 cross_v(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

gpu::GpuCamera lower_camera(const SceneCamera& cam, std::uint32_t width, std::uint32_t height) {
    gpu::GpuCamera out{};
    out.projection = static_cast<gpu::GpuCameraProjection>(cam.projection);
    out.aspect = height > 0 ? static_cast<float>(width) / static_cast<float>(height) : 1.0F;
    if (cam.lens.use_physical_fov && cam.lens.focal_length_mm > 1.0e-3F && cam.lens.sensor_width_mm > 1.0e-3F) {
        const float sensor_height_mm = cam.lens.sensor_width_mm / std::max(out.aspect, 1.0e-4F);
        out.tan_half_fov_y = (0.5F * sensor_height_mm) / cam.lens.focal_length_mm;
    } else {
        const float fov_deg = cam.vertical_fov > 1.0e-3F ? cam.vertical_fov : 45.0F;
        out.tan_half_fov_y = std::tan(0.5F * fov_deg * (kPi / 180.0F));
    }

    auto fill_basis = [](Vec3 pos, Vec3 tgt, Vec3 up_h, float out_p[3], float out_f[3], float out_r[3], float out_u[3]) {
        const Vec3 fwd = normalize_or({tgt.x - pos.x, tgt.y - pos.y, tgt.z - pos.z}, {0.0F, 0.0F, -1.0F});
        const Vec3 uh = normalize_or(up_h, {0.0F, 1.0F, 0.0F});
        const Vec3 r = normalize_or(cross_v(fwd, uh), {1.0F, 0.0F, 0.0F});
        const Vec3 u = normalize_or(cross_v(r, fwd), {0.0F, 1.0F, 0.0F});
        out_p[0] = pos.x; out_p[1] = pos.y; out_p[2] = pos.z;
        out_f[0] = fwd.x; out_f[1] = fwd.y; out_f[2] = fwd.z;
        out_r[0] = r.x;   out_r[1] = r.y;   out_r[2] = r.z;
        out_u[0] = u.x;   out_u[1] = u.y;   out_u[2] = u.z;
    };

    fill_basis(cam.position, cam.target, cam.up, out.position, out.forward, out.right, out.up);

    out.orthographic_height = std::max(cam.orthographic_height, 1.0e-3F);
    out.near_clip = std::max(cam.near_clip, 1.0e-5F);
    out.far_clip = std::max(cam.far_clip, out.near_clip + 1.0e-3F);
    out.exposure_scale = std::pow(2.0F, std::clamp(cam.exposure_ev, -12.0F, 12.0F));

    out.dof_enabled = cam.depth_of_field.enabled ? 1U : 0U;
    out.focus_distance = std::max(cam.depth_of_field.focus_distance, 1.0e-3F);
    if (cam.depth_of_field.enabled) {
        const float focal_m = std::max(cam.lens.focal_length_mm, 1.0F) * 0.001F;
        const float fstop = std::max(cam.depth_of_field.f_stop, 0.1F);
        out.aperture_radius = 0.5F * (focal_m / fstop);
    }
    out.aperture_blades = cam.depth_of_field.aperture_blades;
    out.blade_rotation_rad = cam.depth_of_field.blade_rotation * (kPi / 180.0F);

    out.radial_k1 = cam.lens.radial_k1;
    out.radial_k2 = cam.lens.radial_k2;
    out.anamorphic_squeeze = std::clamp(cam.lens.anamorphic_squeeze, 0.25F, 4.0F);
    out.vignetting = std::clamp(cam.lens.vignetting, 0.0F, 1.0F);

    out.motion_enabled = cam.motion.enabled ? 1U : 0U;
    out.rolling_shutter = std::clamp(cam.motion.rolling_shutter, 0.0F, 1.0F);
    if (cam.motion.enabled) {
        fill_basis(
            cam.motion.end_position, cam.motion.end_target, cam.motion.end_up,
            out.end_position, out.end_forward, out.end_right, out.end_up);
    } else {
        fill_basis(cam.position, cam.target, cam.up, out.end_position, out.end_forward, out.end_right, out.end_up);
    }
    return out;
}

gpu::GpuEnvironment lower_environment(
    const SceneEnvironment& env,
    const std::unordered_map<Id, std::uint32_t>& tex_index_by_id) {
    gpu::GpuEnvironment out{};
    out.kind = static_cast<gpu::GpuEnvironmentKind>(env.kind);
    out.background_color[0] = env.background_color.x;
    out.background_color[1] = env.background_color.y;
    out.background_color[2] = env.background_color.z;
    out.tint[0] = env.tint.x;
    out.tint[1] = env.tint.y;
    out.tint[2] = env.tint.z;
    out.intensity = std::max(env.intensity, 0.0F);
    out.rotation_yaw_rad = env.rotation_yaw * (kPi / 180.0F);

    // HdriMap
    if (env.hdri.texture_id != 0) {
        if (const auto it = tex_index_by_id.find(env.hdri.texture_id); it != tex_index_by_id.end()) {
            out.hdri_texture_index = it->second;
        }
    }
    out.hdri_uv_offset[0] = env.hdri.uv_offset.x;
    out.hdri_uv_offset[1] = env.hdri.uv_offset.y;
    out.hdri_enable_mis = env.hdri.enable_mis ? 1U : 0U;
    out.hdri_clamp_max_luminance = std::max(env.hdri.clamp_max_luminance, 0.0F);

    // PhysicalSky
    const float elev = env.physical_sky.sun_elevation * (kPi / 180.0F);
    const float azim = (env.physical_sky.sun_azimuth + env.rotation_yaw) * (kPi / 180.0F);
    const float cos_e = std::cos(elev);
    out.sun_dir[0] = cos_e * std::sin(azim);
    out.sun_dir[1] = std::sin(elev);
    out.sun_dir[2] = -cos_e * std::cos(azim);
    const float sun_rad = std::clamp(env.physical_sky.sun_angular_radius, 0.05F, 15.0F) * (kPi / 180.0F);
    out.sun_cos_radius = std::cos(sun_rad);
    out.sun_intensity = std::max(env.physical_sky.sun_intensity, 0.0F);
    out.turbidity = std::clamp(env.physical_sky.turbidity, 1.0F, 10.0F);
    out.ozone = std::clamp(env.physical_sky.ozone, 0.0F, 2.0F);
    out.ground_albedo[0] = std::clamp(env.physical_sky.ground_albedo.x, 0.0F, 1.0F);
    out.ground_albedo[1] = std::clamp(env.physical_sky.ground_albedo.y, 0.0F, 1.0F);
    out.ground_albedo[2] = std::clamp(env.physical_sky.ground_albedo.z, 0.0F, 1.0F);

    // Atmosphere
    out.atmo_enabled = (env.atmosphere.enabled && env.atmosphere.density > 0.0F) ? 1U : 0U;
    out.atmo_scatter_color[0] = std::max(env.atmosphere.scatter_color.x, 0.0F);
    out.atmo_scatter_color[1] = std::max(env.atmosphere.scatter_color.y, 0.0F);
    out.atmo_scatter_color[2] = std::max(env.atmosphere.scatter_color.z, 0.0F);
    out.atmo_absorption_color[0] = std::max(env.atmosphere.absorption_color.x, 0.0F);
    out.atmo_absorption_color[1] = std::max(env.atmosphere.absorption_color.y, 0.0F);
    out.atmo_absorption_color[2] = std::max(env.atmosphere.absorption_color.z, 0.0F);
    out.atmo_density = std::max(env.atmosphere.density, 0.0F);
    out.atmo_anisotropy_g = std::clamp(env.atmosphere.anisotropy_g, -0.95F, 0.95F);
    out.atmo_height_falloff = std::max(env.atmosphere.height_falloff, 0.0F);
    out.atmo_base_height = env.atmosphere.base_height;

    // Visibility
    out.visible_to_camera = env.visibility.visible_to_camera ? 1U : 0U;
    out.visible_to_glossy = env.visibility.visible_to_glossy ? 1U : 0U;
    out.visible_to_diffuse = env.visibility.visible_to_diffuse ? 1U : 0U;
    out.override_camera_bg = env.visibility.override_camera_bg ? 1U : 0U;
    out.camera_bg_color[0] = env.visibility.camera_bg_color.x;
    out.camera_bg_color[1] = env.visibility.camera_bg_color.y;
    out.camera_bg_color[2] = env.visibility.camera_bg_color.z;
    return out;
}

gpu::GpuIntegrator lower_integrator(const SceneIntegrator& integ) {
    gpu::GpuIntegrator out{};
    out.kind = static_cast<gpu::GpuIntegratorKind>(integ.kind);
    out.sampler = static_cast<gpu::GpuSamplerKind>(integ.sampling.sampler);
    out.max_bounces = integ.bounces.max_bounces > 0 ? integ.bounces.max_bounces : 1U;
    out.diffuse_bounces = integ.bounces.diffuse_bounces;
    out.glossy_bounces = integ.bounces.glossy_bounces;
    out.transmission_bounces = integ.bounces.transmission_bounces;
    out.adaptive_sampling = integ.sampling.adaptive_sampling ? 1U : 0U;
    out.adaptive_threshold = std::max(integ.sampling.adaptive_threshold, 1.0e-4F);
    out.adaptive_min_samples = std::max(integ.sampling.adaptive_min_samples, 4U);
    out.rr_start_bounce = integ.sampling.rr_start_bounce;
    out.rr_min_survival = std::clamp(integ.sampling.rr_min_survival, 0.01F, 0.99F);
    out.clamp_direct = std::max(integ.clamping.clamp_direct, 0.0F);
    out.clamp_indirect = std::max(integ.clamping.clamp_indirect, 0.0F);
    out.enable_reflective_caustics = integ.clamping.enable_reflective_caustics ? 1U : 0U;
    out.sample_jitter = std::clamp(integ.clamping.sample_jitter, 0.0F, 1.0F);
    out.enable_ser = integ.acceleration.enable_ser ? 1U : 0U;
    out.enable_nrc = integ.acceleration.enable_nrc ? 1U : 0U;
    out.enable_path_guiding = integ.acceleration.enable_path_guiding ? 1U : 0U;
    out.enable_mega_geometry = integ.acceleration.enable_mega_geometry ? 1U : 0U;
    out.volume_step_rate = std::max(integ.volume.step_rate, 0.1F);
    out.volume_max_steps = std::max(integ.volume.max_steps, 8U);
    out.volume_bounces = std::min(integ.bounces.volume_bounces, out.max_bounces);
    out.volume_homogeneous_shortcut = integ.volume.homogeneous_shortcut ? 1U : 0U;
    out.volume_null_scattering_bias = integ.volume.null_scattering_bias;
    out.random_seed = integ.random_seed;
    out.animate_seed = integ.animate_seed ? 1U : 0U;
    return out;
}

gpu::GpuDlss lower_dlss(
    const SceneDlss& dlss,
    const std::unordered_map<Id, std::uint32_t>& tex_index_by_id) {
    gpu::GpuDlss out{};
    out.enabled = (dlss.enabled && dlss.mode != DlssMode::Off) ? 1U : 0U;
    out.mode = static_cast<std::uint32_t>(dlss.mode);
    out.quality = static_cast<std::uint32_t>(dlss.quality);

    out.custom_render_scale = std::clamp(dlss.temporal.custom_render_scale, 0.25F, 1.0F);
    out.enable_subpixel_jitter = dlss.temporal.enable_subpixel_jitter ? 1U : 0U;
    out.motion_vector_scale[0] = dlss.temporal.motion_vector_scale.x;
    out.motion_vector_scale[1] = dlss.temporal.motion_vector_scale.y;
    out.depth_inverted = dlss.temporal.depth_inverted ? 1U : 0U;
    out.jitter_motion_vectors = dlss.temporal.jitter_motion_vectors ? 1U : 0U;

    out.output_diffuse_albedo = dlss.ray_recon_guides.output_diffuse_albedo ? 1U : 0U;
    out.output_specular_albedo = dlss.ray_recon_guides.output_specular_albedo ? 1U : 0U;
    out.output_normals_roughness = dlss.ray_recon_guides.output_normals_roughness ? 1U : 0U;
    out.output_specular_hit_dist = dlss.ray_recon_guides.output_specular_hit_dist ? 1U : 0U;
    out.output_motion_vectors = dlss.ray_recon_guides.output_motion_vectors ? 1U : 0U;

    out.model_preset = static_cast<std::uint32_t>(dlss.controls.model_preset);
    out.auto_exposure = dlss.controls.auto_exposure ? 1U : 0U;
    out.pre_exposure = std::max(dlss.controls.pre_exposure, 1.0e-4F);
    out.require_vulkan_interop = dlss.controls.require_vulkan_interop ? 1U : 0U;
    out.show_debug_watermark = dlss.controls.show_debug_watermark ? 1U : 0U;

    out.neural_strength = std::clamp(dlss.neural_rendering.neural_strength, 0.0F, 2.0F);
    out.lock_geometry_edges = dlss.neural_rendering.lock_geometry_edges ? 1U : 0U;
    out.feed_material_buffers = dlss.neural_rendering.feed_material_buffers ? 1U : 0U;
    out.temporal_consistency = dlss.neural_rendering.temporal_consistency ? 1U : 0U;
    out.precision = static_cast<std::uint32_t>(dlss.neural_rendering.precision);

    out.mfg_mode = static_cast<std::uint32_t>(dlss.frame_gen.mode);
    out.target_fps = std::max(dlss.frame_gen.target_fps, 30U);
    out.frame_sub_index = dlss.frame_gen.frame_sub_index;
    out.enable_optical_flow = dlss.frame_gen.enable_optical_flow ? 1U : 0U;
    out.reflex_mode = static_cast<std::uint32_t>(dlss.frame_gen.reflex);

    out.dlss5_style = static_cast<std::uint32_t>(dlss.guided_neural_3d.style);
    out.structure_intensity = std::clamp(dlss.guided_neural_3d.structure_intensity, 0.0F, 2.0F);
    out.tone_intensity = std::clamp(dlss.guided_neural_3d.tone_intensity, 0.0F, 2.0F);
    out.skin_intensity = std::clamp(dlss.guided_neural_3d.skin_intensity, 0.0F, 1.0F);
    out.automask_weight = std::clamp(dlss.guided_neural_3d.automask_weight, 0.0F, 1.0F);
    out.noise_injection_strength = std::clamp(dlss.guided_neural_3d.noise_injection_strength, 0.0F, 1.0F);
    out.artistic_intent_lock = std::clamp(dlss.guided_neural_3d.artistic_intent_lock, 0.0F, 1.0F);
    out.contact_shadow_boost = std::clamp(dlss.guided_neural_3d.contact_shadow_boost, 0.0F, 2.0F);
    out.micro_detail_synthesis = std::clamp(dlss.guided_neural_3d.micro_detail_synthesis, 0.0F, 2.0F);
    out.enable_semantic_ai_mask = dlss.guided_neural_3d.enable_semantic_ai_mask ? 1U : 0U;
    out.use_object_id_semantics = dlss.guided_neural_3d.use_object_id_semantics ? 1U : 0U;
    out.semantic_preservation = std::clamp(dlss.guided_neural_3d.semantic_preservation, 0.0F, 1.0F);
    if (dlss.guided_neural_3d.engine_mask_texture_id != 0ULL) {
        if (const auto it = tex_index_by_id.find(dlss.guided_neural_3d.engine_mask_texture_id);
            it != tex_index_by_id.end()) {
            out.engine_mask_texture_index = it->second;
        }
    }
    return out;
}

gpu::GpuAiGen lower_ai_gen(const SceneAiGen& ai) {
    gpu::GpuAiGen out{};
    out.enabled = (ai.enabled && ai.mode != AiGenMode::Off) ? 1U : 0U;
    out.mode = static_cast<std::uint32_t>(ai.mode);
    out.denoise_strength = std::clamp(ai.denoise_strength, 0.0F, 1.0F);
    out.guidance_scale = std::clamp(ai.guidance_scale, 0.0F, 20.0F);
    out.depth_control_weight = std::clamp(ai.depth_control_weight, 0.0F, 1.0F);
    out.normal_control_weight = std::clamp(ai.normal_control_weight, 0.0F, 1.0F);
    out.albedo_control_weight = std::clamp(ai.albedo_control_weight, 0.0F, 1.0F);
    out.style_tint[0] = ai.style_tint.x;
    out.style_tint[1] = ai.style_tint.y;
    out.style_tint[2] = ai.style_tint.z;
    out.style_contrast = std::clamp(ai.style_contrast, 0.25F, 2.5F);
    out.seed = ai.seed;
    out.temporal_coherence = ai.temporal_coherence ? 1U : 0U;
    return out;
}

gpu::GpuAntiAliasing lower_anti_aliasing(const AntiAliasingSettings& aa) {
    gpu::GpuAntiAliasing out{};
    out.mode = static_cast<std::uint32_t>(aa.mode);
    out.pixel_filter = static_cast<std::uint32_t>(aa.pixel_filter);
    out.filter_width = std::clamp(aa.filter_width, 0.25F, 4.0F);
    out.enable_blue_noise = aa.enable_blue_noise ? 1U : 0U;
    out.enable_ray_cones = aa.enable_ray_cones ? 1U : 0U;
    out.mip_bias = std::clamp(aa.mip_bias, -2.0F, 2.0F);
    out.enable_roughness_aa = aa.enable_roughness_aa ? 1U : 0U;

    constexpr int kPdfSteps = 512;
    constexpr int kInvSize = 128;
    constexpr float kTwoPi = 6.2831853071795864769F;
    auto eval_filter = [&](const float u) -> float {
        // u in [-0.5, +0.5]
        switch (aa.pixel_filter) {
        case PixelFilterKind::Box:
            return 1.0F;
        case PixelFilterKind::Gaussian: {
            const float x = u * 2.0F; // [-1, 1]
            return std::exp(-2.0F * x * x);
        }
        case PixelFilterKind::Mitchell: {
            const float x = std::fabs(u) * 4.0F; // [0, 2]
            constexpr float B = 1.0F / 3.0F;
            constexpr float C = 1.0F / 3.0F;
            float v = 0.0F;
            if (x < 1.0F) {
                v = ((12.0F - 9.0F * B - 6.0F * C) * x * x * x +
                     (-18.0F + 12.0F * B + 6.0F * C) * x * x +
                     (6.0F - 2.0F * B)) / 6.0F;
            } else if (x < 2.0F) {
                v = ((-B - 6.0F * C) * x * x * x +
                     (6.0F * B + 30.0F * C) * x * x +
                     (-12.0F * B - 48.0F * C) * x +
                     (8.0F * B + 24.0F * C)) / 6.0F;
            }
            return std::max(0.0F, v);
        }
        case PixelFilterKind::BlackmanHarris:
        default: {
            const float t = std::clamp(u + 0.5F, 0.0F, 1.0F);
            return std::max(0.0F,
                0.35875F - 0.48829F * std::cos(kTwoPi * t) +
                0.14128F * std::cos(2.0F * kTwoPi * t) -
                0.01168F * std::cos(3.0F * kTwoPi * t));
        }
        }
    };

    float cdf[kPdfSteps + 1]{};
    for (int i = 0; i < kPdfSteps; ++i) {
        const float u = (static_cast<float>(i) + 0.5F) / static_cast<float>(kPdfSteps) - 0.5F;
        cdf[i + 1] = cdf[i] + eval_filter(u);
    }
    const float total = (cdf[kPdfSteps] > 0.0F) ? cdf[kPdfSteps] : 1.0F;
    for (int i = 0; i <= kPdfSteps; ++i) {
        cdf[i] /= total;
    }

    int cursor = 0;
    for (int k = 0; k < kInvSize; ++k) {
        const float target = static_cast<float>(k) / static_cast<float>(kInvSize - 1);
        while (cursor < kPdfSteps - 1 && cdf[cursor + 1] < target) {
            ++cursor;
        }
        const float c0 = cdf[cursor];
        const float c1 = cdf[cursor + 1];
        const float frac = (c1 > c0) ? std::clamp((target - c0) / (c1 - c0), 0.0F, 1.0F) : 0.0F;
        out.filter_inv_cdf[k] = (static_cast<float>(cursor) + frac) / static_cast<float>(kPdfSteps) - 0.5F;
    }
    out.filter_inv_cdf[0] = -0.5F;
    out.filter_inv_cdf[kInvSize - 1] = 0.5F;
    return out;
}

Vec3 kelvin_to_rgb(float kelvin) {
    const float t = std::clamp(kelvin, 1000.0F, 40000.0F) * 0.01F;
    float r = 1.0F;
    float g = 1.0F;
    float b = 1.0F;
    if (t <= 66.0F) {
        r = 1.0F;
        g = std::clamp((99.4708025861F * std::log(t) - 161.1195681661F) / 255.0F, 0.0F, 1.0F);
        b = (t <= 19.0F)
            ? 0.0F
            : std::clamp((138.5177312231F * std::log(t - 10.0F) - 305.0447927307F) / 255.0F, 0.0F, 1.0F);
    } else {
        r = std::clamp((329.698727446F * std::pow(t - 60.0F, -0.1332047592F)) / 255.0F, 0.0F, 1.0F);
        g = std::clamp((288.1221695283F * std::pow(t - 60.0F, -0.0755148492F)) / 255.0F, 0.0F, 1.0F);
        b = 1.0F;
    }
    return {std::pow(r, 2.2F), std::pow(g, 2.2F), std::pow(b, 2.2F)};
}

gpu::GpuLight lower_light(
    const Light& light,
    const std::unordered_map<Id, std::uint32_t>& tex_index_by_id) {
    gpu::GpuLight out{};
    out.position[0] = light.transform_row_major.row_major_values[3];
    out.position[1] = light.transform_row_major.row_major_values[7];
    out.position[2] = light.transform_row_major.row_major_values[11];

    const Vec3 dir = normalize_or(
        {-light.transform_row_major.row_major_values[2], -light.transform_row_major.row_major_values[6], -light.transform_row_major.row_major_values[10]},
        {0.0F, -1.0F, 0.0F});
    const Vec3 right = normalize_or(
        {light.transform_row_major.row_major_values[0], light.transform_row_major.row_major_values[4], light.transform_row_major.row_major_values[8]},
        {1.0F, 0.0F, 0.0F});
    const Vec3 up = normalize_or(
        {light.transform_row_major.row_major_values[1], light.transform_row_major.row_major_values[5], light.transform_row_major.row_major_values[9]},
        {0.0F, 1.0F, 0.0F});
    out.direction[0] = dir.x; out.direction[1] = dir.y; out.direction[2] = dir.z;
    out.right[0] = right.x;   out.right[1] = right.y;   out.right[2] = right.z;
    out.up[0] = up.x;         out.up[1] = up.y;         out.up[2] = up.z;

    Vec3 col = light.color;
    if (light.use_temperature) {
        const Vec3 temp_col = kelvin_to_rgb(light.temperature_kelvin);
        col = {col.x * temp_col.x, col.y * temp_col.y, col.z * temp_col.z};
    }
    out.color[0] = col.x;
    out.color[1] = col.y;
    out.color[2] = col.z;

    out.cast_shadow = light.visibility.cast_shadow ? 1U : 0U;
    out.visible_to_diffuse = light.visibility.visible_to_diffuse ? 1U : 0U;
    out.visible_to_glossy = light.visibility.visible_to_glossy ? 1U : 0U;
    out.light_group_aov = light.light_group_aov;

    if (light.texture_id != 0ULL) {
        if (const auto it = tex_index_by_id.find(light.texture_id); it != tex_index_by_id.end()) {
            out.texture_index = it->second;
        }
    }

    if (light.end_transform_row_major.has_value()) {
        out.motion_enabled = 1U;
        const auto& end_mat_row_major = *light.end_transform_row_major;
        out.end_position[0] = end_mat_row_major.row_major_values[3];
        out.end_position[1] = end_mat_row_major.row_major_values[7];
        out.end_position[2] = end_mat_row_major.row_major_values[11];
        const Vec3 edir = normalize_or(
            {-end_mat_row_major.row_major_values[2], -end_mat_row_major.row_major_values[6], -end_mat_row_major.row_major_values[10]},
            dir);
        out.end_direction[0] = edir.x;
        out.end_direction[1] = edir.y;
        out.end_direction[2] = edir.z;
    }

    float area = 1.0F;
    std::visit([&](const auto& shape) {
        using T = std::decay_t<decltype(shape)>;
        if constexpr (std::is_same_v<T, PointLight>) {
            out.kind = gpu::GpuLightKind::Point;
            out.radius = std::max(shape.radius, 0.0F);
            if (out.radius > 0.0F) {
                area = 4.0F * kPi * out.radius * out.radius;
            }
        } else if constexpr (std::is_same_v<T, SpotLight>) {
            out.kind = gpu::GpuLightKind::Spot;
            out.radius = std::max(shape.radius, 0.0F);
            out.outer_angle = std::clamp(shape.outer_angle, 1.0F, 179.0F);
            out.inner_blend = std::clamp(shape.inner_blend, 0.0F, 1.0F);
            if (out.radius > 0.0F) {
                area = 4.0F * kPi * out.radius * out.radius;
            }
        } else if constexpr (std::is_same_v<T, DirectionalLight>) {
            out.kind = gpu::GpuLightKind::Directional;
            out.angular_diameter_rad = std::clamp(shape.angular_diameter, 0.0F, 45.0F) * (kPi / 180.0F);
        } else if constexpr (std::is_same_v<T, AreaLight>) {
            out.kind = gpu::GpuLightKind::Area;
            out.area_shape = static_cast<gpu::GpuAreaLightShape>(shape.shape);
            out.size_xy[0] = std::max(shape.size_xy.x, 1.0e-3F);
            out.size_xy[1] = std::max(shape.size_xy.y, 1.0e-3F);
            out.spread_angle_rad = std::clamp(shape.spread_angle, 1.0F, 180.0F) * (kPi / 180.0F);
            switch (shape.shape) {
            case AreaShape::Rectangle:
                area = out.size_xy[0] * out.size_xy[1];
                break;
            case AreaShape::Disk:
                area = kPi * 0.25F * out.size_xy[0] * out.size_xy[1];
                break;
            case AreaShape::Sphere:
                area = kPi * out.size_xy[0] * out.size_xy[0];
                break;
            case AreaShape::Cylinder:
                area = kPi * out.size_xy[0] * out.size_xy[1];
                break;
            }
        } else if constexpr (std::is_same_v<T, LaserLight>) {
            out.kind = gpu::GpuLightKind::Laser;
            out.radius = std::max(shape.beam_radius, 1.0e-4F);
            out.divergence_rad = std::clamp(shape.divergence_angle, 0.0F, 45.0F) * (kPi / 180.0F);
            area = kPi * out.radius * out.radius;
        }
    }, light.shape);

    float effective_intensity = light.intensity;
    switch (light.unit) {
    case LightUnit::Radiant:
        break;
    case LightUnit::Luminous:
        effective_intensity /= 68.3F; // Normalized luminous efficacy scale for practical scene units
        break;
    case LightUnit::Nit:
        effective_intensity = (effective_intensity / 68.3F) * area;
        break;
    case LightUnit::EV:
        effective_intensity = std::pow(2.0F, std::clamp(light.intensity, -12.0F, 16.0F));
        break;
    }
    if (light.normalize_by_area && area > 1.0e-5F && light.unit != LightUnit::Nit &&
        out.kind == gpu::GpuLightKind::Area) {
        effective_intensity /= area;
    }
    out.intensity = std::max(effective_intensity, 0.0F);

    return out;
}

} // namespace

std::expected<LoweredScene, Error> lower_scene(const SceneData& scene, std::uint32_t width, std::uint32_t height) {
    if (auto valid = validate_scene(scene); !valid) {
        return std::unexpected(valid.error());
    }

    LoweredScene out{};
    std::unordered_map<Id, std::uint32_t> mesh_index_by_id;
    mesh_index_by_id.reserve(scene.resource_pool.meshes.size());

    for (const auto& m : scene.resource_pool.meshes) {
        LoweredMesh mesh{};
        mesh.positions = m.positions;
        mesh.normals = m.normals;
        mesh.tangents = m.tangents;
        const std::size_t vcount = m.positions.size();
        for (const auto& uv_set : m.uv_sets) {
            if (uv_set.size() == vcount) {
                mesh.uv_data.insert(mesh.uv_data.end(), uv_set.begin(), uv_set.end());
                ++mesh.uv_set_count;
            }
        }
        if (m.colors.size() == vcount) {
            mesh.colors = m.colors;
        }
        mesh.indices = m.indices;
        if (mesh.indices.empty() && !mesh.positions.empty()) {
            mesh.indices.resize(mesh.positions.size());
            for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(mesh.positions.size()); ++i) {
                mesh.indices[i] = i;
            }
        }
        if (mesh.positions.empty() || mesh.indices.size() % 3 != 0) {
            return std::unexpected(Error{ErrorCode::InvalidScene, "mesh must have positions and triangle-aligned indices"});
        }
        mesh_index_by_id[m.id] = static_cast<std::uint32_t>(out.meshes.size());
        out.meshes.push_back(std::move(mesh));
    }

    std::unordered_map<Id, std::uint32_t> tex_index_by_id;
    tex_index_by_id.reserve(scene.resource_pool.textures.size());
    for (const auto& t : scene.resource_pool.textures) {
        tex_index_by_id[t.id] = static_cast<std::uint32_t>(out.textures.size());
        out.textures.push_back(LoweredTexture{
            .width = t.width,
            .height = t.height,
            .format = t.format,
            .color_space = t.color_space,
            .wrap_u = t.wrap_u,
            .wrap_v = t.wrap_v,
            .filter = t.filter,
            .pixels = {},
            .pixels_view = t.pixels.data(),
            .pixels_view_size = t.pixels.size(),
        });
    }

    // Lower surfaces first and map SurfaceShaderAsset::id -> shader_headers index.
    std::unordered_map<Id, std::uint32_t> surface_header_by_id;
    surface_header_by_id.reserve(scene.art_pool.surfaces.size());
    for (std::size_t i = 0; i < scene.art_pool.surfaces.size(); ++i) {
        surface_header_by_id[scene.art_pool.surfaces[i].id] = static_cast<std::uint32_t>(i);
    }

    for (const auto& s_asset : scene.art_pool.surfaces) {
        std::visit([&](const auto& s) {
            using T = std::decay_t<decltype(s)>;
            if constexpr (std::is_same_v<T, OpenPbrShader>) {
                const auto param_idx = static_cast<std::uint32_t>(out.openpbr_shaders.size());
                const Vec3 base_c = resolve_param_value(s.base_color, Vec3{0.8F, 0.8F, 0.8F});
                const Vec3 sss_c = resolve_param_value(s.subsurface_color, Vec3{0.8F, 0.8F, 0.8F});
                const Vec3 sss_r = resolve_param_value(s.subsurface_radius_scale, Vec3{1.0F, 0.5F, 0.25F});
                const Vec3 spec_c = resolve_param_value(s.specular_color, Vec3{1.0F, 1.0F, 1.0F});
                const Vec3 coat_c = resolve_param_value(s.coat_color, Vec3{1.0F, 1.0F, 1.0F});
                const Vec3 fuzz_c = resolve_param_value(s.fuzz_color, Vec3{1.0F, 1.0F, 1.0F});
                const Vec3 trans_c = resolve_param_value(s.transmission_color, Vec3{1.0F, 1.0F, 1.0F});
                const Vec3 trans_s = resolve_param_value(s.transmission_scatter, Vec3{0.0F, 0.0F, 0.0F});
                const Vec3 emit_c = resolve_param_value(s.emission_color, Vec3{1.0F, 1.0F, 1.0F});
                const Vec3 dtrans_c = resolve_param_value(s.diffuse_transmission_color, Vec3{1.0F, 1.0F, 1.0F});
                out.openpbr_shaders.push_back(gpu::GpuOpenPbrShader{
                    .base_weight = resolve_param_value(s.base_weight, 1.0F),
                    .base_color = {base_c.x, base_c.y, base_c.z},
                    .base_diffuse_roughness = resolve_param_value(s.base_diffuse_roughness, 0.0F),
                    .base_metalness = resolve_param_value(s.base_metalness, 0.0F),
                    .subsurface_weight = resolve_param_value(s.subsurface_weight, 0.0F),
                    .subsurface_color = {sss_c.x, sss_c.y, sss_c.z},
                    .subsurface_radius = resolve_param_value(s.subsurface_radius, 1.0F),
                    .subsurface_radius_scale = {sss_r.x, sss_r.y, sss_r.z},
                    .subsurface_scatter_anisotropy = resolve_param_value(s.subsurface_scatter_anisotropy, 0.0F),
                    .specular_weight = resolve_param_value(s.specular_weight, 1.0F),
                    .specular_color = {spec_c.x, spec_c.y, spec_c.z},
                    .specular_roughness = resolve_param_value(s.specular_roughness, 0.3F),
                    .specular_roughness_anisotropy = resolve_param_value(s.specular_roughness_anisotropy, 0.0F),
                    .specular_ior = resolve_param_value(s.specular_ior, 1.5F),
                    .specular_anisotropy_rotation = resolve_param_value(s.specular_anisotropy_rotation, 0.0F),
                    .coat_weight = resolve_param_value(s.coat_weight, 0.0F),
                    .coat_color = {coat_c.x, coat_c.y, coat_c.z},
                    .coat_roughness = resolve_param_value(s.coat_roughness, 0.0F),
                    .coat_roughness_anisotropy = resolve_param_value(s.coat_roughness_anisotropy, 0.0F),
                    .coat_ior = resolve_param_value(s.coat_ior, 1.6F),
                    .coat_darkening = resolve_param_value(s.coat_darkening, 1.0F),
                    .coat_anisotropy_rotation = resolve_param_value(s.coat_anisotropy_rotation, 0.0F),
                    .fuzz_weight = resolve_param_value(s.fuzz_weight, 0.0F),
                    .fuzz_color = {fuzz_c.x, fuzz_c.y, fuzz_c.z},
                    .fuzz_roughness = resolve_param_value(s.fuzz_roughness, 0.5F),
                    .transmission_weight = resolve_param_value(s.transmission_weight, 0.0F),
                    .transmission_color = {trans_c.x, trans_c.y, trans_c.z},
                    .transmission_depth = resolve_param_value(s.transmission_depth, 0.0F),
                    .transmission_scatter = {trans_s.x, trans_s.y, trans_s.z},
                    .transmission_scatter_anisotropy = resolve_param_value(s.transmission_scatter_anisotropy, 0.0F),
                    .transmission_dispersion_scale = resolve_param_value(s.transmission_dispersion_scale, 0.0F),
                    .transmission_dispersion_abbe_number = resolve_param_value(s.transmission_dispersion_abbe_number, 20.0F),
                    .thin_film_weight = resolve_param_value(s.thin_film_weight, 0.0F),
                    .thin_film_thickness = resolve_param_value(s.thin_film_thickness, 0.5F),
                    .thin_film_thickness_min = std::max(s.thin_film_thickness_min, 0.0F),
                    .thin_film_ior = resolve_param_value(s.thin_film_ior, 1.4F),
                    .emission_luminance = resolve_param_value(s.emission_luminance, 0.0F),
                    .emission_color = {emit_c.x, emit_c.y, emit_c.z},
                    .geometry_opacity = resolve_param_value(s.geometry_opacity, 1.0F),
                    .geometry_thin_walled = s.geometry_thin_walled ? 1U : 0U,
                    .normal_scale = s.normal_scale,
                    .coat_normal_scale = s.coat_normal_scale,
                    .occlusion_strength = std::clamp(s.occlusion_strength, 0.0F, 1.0F),
                    .alpha_mode = static_cast<std::uint32_t>(s.alpha_mode),
                    .alpha_cutoff = std::clamp(s.alpha_cutoff, 0.0F, 1.0F),
                    .double_sided = s.double_sided ? 1U : 0U,
                    .unlit = s.unlit ? 1U : 0U,
                    .diffuse_transmission_weight = std::clamp(resolve_param_value(s.diffuse_transmission_weight, 0.0F), 0.0F, 1.0F),
                    .diffuse_transmission_color = {dtrans_c.x, dtrans_c.y, dtrans_c.z},
                    .base_weight_tex = lower_art_param_tex(s.base_weight, tex_index_by_id),
                    .base_color_tex = lower_art_param_tex(s.base_color, tex_index_by_id),
                    .base_metalness_tex = lower_art_param_tex(s.base_metalness, tex_index_by_id),
                    .specular_weight_tex = lower_art_param_tex(s.specular_weight, tex_index_by_id),
                    .specular_color_tex = lower_art_param_tex(s.specular_color, tex_index_by_id),
                    .specular_roughness_tex = lower_art_param_tex(s.specular_roughness, tex_index_by_id),
                    .coat_weight_tex = lower_art_param_tex(s.coat_weight, tex_index_by_id),
                    .coat_roughness_tex = lower_art_param_tex(s.coat_roughness, tex_index_by_id),
                    .fuzz_weight_tex = lower_art_param_tex(s.fuzz_weight, tex_index_by_id),
                    .fuzz_color_tex = lower_art_param_tex(s.fuzz_color, tex_index_by_id),
                    .fuzz_roughness_tex = lower_art_param_tex(s.fuzz_roughness, tex_index_by_id),
                    .transmission_weight_tex = lower_art_param_tex(s.transmission_weight, tex_index_by_id),
                    .transmission_color_tex = lower_art_param_tex(s.transmission_color, tex_index_by_id),
                    .thin_film_weight_tex = lower_art_param_tex(s.thin_film_weight, tex_index_by_id),
                    .thin_film_thickness_tex = lower_art_param_tex(s.thin_film_thickness, tex_index_by_id),
                    .emission_color_tex = lower_art_param_tex(s.emission_color, tex_index_by_id),
                    .normal_map_tex = lower_texture_binding(s.normal_map, tex_index_by_id),
                    .coat_normal_map_tex = lower_texture_binding(s.coat_normal_map, tex_index_by_id),
                    .occlusion_map_tex = lower_texture_binding(s.occlusion_map, tex_index_by_id),
                    .diffuse_transmission_weight_tex = lower_art_param_tex(s.diffuse_transmission_weight, tex_index_by_id),
                    .diffuse_transmission_color_tex = lower_art_param_tex(s.diffuse_transmission_color, tex_index_by_id),
                    .specular_anisotropy_tex = lower_texture_binding(s.specular_anisotropy_map, tex_index_by_id),
                });
                out.shader_headers.push_back(gpu::GpuShaderHeader{
                    .kind = gpu::GpuShaderKind::OpenPbr,
                    .parameter_offset = param_idx,
                    .flags = 0U,
                });
            } else if constexpr (std::is_same_v<T, AnimeShader>) {
                const auto param_idx = static_cast<std::uint32_t>(out.anime_shaders.size());
                const Vec3 base_c = resolve_param_value(s.base_color, Vec3{1.0F, 1.0F, 1.0F});
                const Vec3 shd_c = resolve_param_value(s.shadow_color, Vec3{0.42F, 0.38F, 0.52F});
                const Vec3 dshd_c = resolve_param_value(s.deep_shadow_color, Vec3{0.22F, 0.19F, 0.30F});
                const Vec3 emit_c = resolve_param_value(s.emission_color, Vec3{0.0F, 0.0F, 0.0F});
                out.anime_shaders.push_back(gpu::GpuAnimeShader{
                    .base_color = {base_c.x, base_c.y, base_c.z},
                    .shadow_color = {shd_c.x, shd_c.y, shd_c.z},
                    .deep_shadow_color = {dshd_c.x, dshd_c.y, dshd_c.z},
                    .threshold = resolve_param_value(s.threshold, 0.5F),
                    .shadow_softness = std::max(s.shadow_softness, 1.0e-4F),
                    .deep_shadow_threshold = s.deep_shadow_threshold,
                    .opacity = resolve_param_value(s.opacity, 1.0F),
                    .sss_color = {s.sss_color.x, s.sss_color.y, s.sss_color.z},
                    .sss_width = std::max(s.sss_width, 0.0F),
                    .sss_intensity = std::max(s.sss_intensity, 0.0F),
                    .metalness = std::clamp(resolve_param_value(s.metalness, 0.0F), 0.0F, 1.0F),
                    .roughness = std::clamp(resolve_param_value(s.roughness, 0.35F), 0.02F, 1.0F),
                    .specular_color = {s.specular_color.x, s.specular_color.y, s.specular_color.z},
                    .specular_intensity = std::max(s.specular_intensity, 0.0F),
                    .specular_size = std::clamp(s.specular_size, 0.01F, 1.0F),
                    .specular_softness = std::max(s.specular_softness, 1.0e-4F),
                    .enable_hair_angel_ring = s.enable_hair_angel_ring ? 1U : 0U,
                    .hair_ring_shift = s.hair_ring_shift,
                    .hair_ring_width = std::max(s.hair_ring_width, 1.0e-3F),
                    .rim_color = {s.rim_color.x, s.rim_color.y, s.rim_color.z},
                    .rim_intensity = std::max(s.rim_intensity, 0.0F),
                    .rim_power = std::max(s.rim_power, 0.1F),
                    .rim_threshold = std::clamp(s.rim_threshold, 0.0F, 1.0F),
                    .rim_softness = std::max(s.rim_softness, 1.0e-4F),
                    .rim_light_mask = std::clamp(s.rim_light_mask, 0.0F, 1.0F),
                    .outline_color = {s.outline_color.x, s.outline_color.y, s.outline_color.z},
                    .outline_width = std::clamp(s.outline_width, 0.0F, 0.9F),
                    .emission_color = {emit_c.x, emit_c.y, emit_c.z},
                    .emission_intensity = std::max(s.emission_intensity, 0.0F),
                    .matcap_intensity = std::max(s.matcap_intensity, 0.0F),
                    .gi_receive_strength = std::clamp(s.gi_receive_strength, 0.0F, 1.0F),
                    .alpha_mode = static_cast<std::uint32_t>(s.alpha_mode),
                    .alpha_cutoff = std::clamp(s.alpha_cutoff, 0.0F, 1.0F),
                    .double_sided = s.double_sided ? 1U : 0U,
                    .base_color_tex = lower_art_param_tex(s.base_color, tex_index_by_id),
                    .shadow_color_tex = lower_art_param_tex(s.shadow_color, tex_index_by_id),
                    .deep_shadow_color_tex = lower_art_param_tex(s.deep_shadow_color, tex_index_by_id),
                    .threshold_tex = lower_art_param_tex(s.threshold, tex_index_by_id),
                    .metalness_tex = lower_art_param_tex(s.metalness, tex_index_by_id),
                    .roughness_tex = lower_art_param_tex(s.roughness, tex_index_by_id),
                    .emission_color_tex = lower_art_param_tex(s.emission_color, tex_index_by_id),
                    .ramp_tex = lower_texture_binding(s.ramp_texture, tex_index_by_id),
                    .sdf_face_shadow_tex = lower_texture_binding(s.sdf_face_shadow_map, tex_index_by_id),
                    .matcap_tex = lower_texture_binding(s.matcap_texture, tex_index_by_id),
                    .normal_map_tex = lower_texture_binding(s.normal_map, tex_index_by_id),
                });
                out.shader_headers.push_back(gpu::GpuShaderHeader{
                    .kind = gpu::GpuShaderKind::Anime,
                    .parameter_offset = param_idx,
                    .flags = 0U,
                });
            } else if constexpr (std::is_same_v<T, MaskedMixShader>) {
                const auto param_idx = static_cast<std::uint32_t>(out.masked_mix_shaders.size());
                out.masked_mix_shaders.push_back(gpu::GpuMaskedMixShader{
                    .surface_a_header_idx = surface_header_by_id.at(s.surface_a),
                    .surface_b_header_idx = surface_header_by_id.at(s.surface_b),
                    .mask = std::clamp(resolve_param_value(s.mask, 0.5F), 0.0F, 1.0F),
                });
                out.shader_headers.push_back(gpu::GpuShaderHeader{
                    .kind = gpu::GpuShaderKind::MaskedMix,
                    .parameter_offset = param_idx,
                    .flags = 0U,
                });
            } else {
                out.shader_headers.push_back(gpu::GpuShaderHeader{
                    .kind = gpu::GpuShaderKind::Custom,
                    .parameter_offset = s.program_id,
                    .flags = 0U,
                });
            }
        }, s_asset.surface);
    }

    std::unordered_map<Id, std::uint32_t> vol_res_index_by_id;
    vol_res_index_by_id.reserve(scene.resource_pool.volumes.size());
    for (std::size_t i = 0; i < scene.resource_pool.volumes.size(); ++i) {
        vol_res_index_by_id[scene.resource_pool.volumes[i].id] = static_cast<std::uint32_t>(i);
    }

    std::unordered_map<Id, std::uint32_t> vol_art_index_by_id;
    vol_art_index_by_id.reserve(scene.art_pool.volumes.size());
    for (const auto& va : scene.art_pool.volumes) {
        gpu::GpuVolumeArt gva{};
        gva.kind = static_cast<gpu::GpuVolumeKind>(va.kind);
        gva.scatter_color[0] = va.scatter_color.x;
        gva.scatter_color[1] = va.scatter_color.y;
        gva.scatter_color[2] = va.scatter_color.z;
        gva.absorption_color[0] = va.absorption_color.x;
        gva.absorption_color[1] = va.absorption_color.y;
        gva.absorption_color[2] = va.absorption_color.z;
        gva.density = std::max(va.density, 0.0F);
        gva.anisotropy_g = std::clamp(va.anisotropy_g, -0.95F, 0.95F);
        gva.emission_intensity = std::max(va.emission_intensity, 0.0F);
        gva.emission_color[0] = va.emission_color.x;
        gva.emission_color[1] = va.emission_color.y;
        gva.emission_color[2] = va.emission_color.z;
        gva.use_blackbody_temperature = va.use_blackbody_temperature ? 1U : 0U;
        gva.temperature_scale = std::max(va.temperature_scale, 0.0F);
        gva.temperature_offset = va.temperature_offset;
        gva.noise_strength = std::clamp(va.noise_strength, 0.0F, 1.0F);
        gva.noise_scale = std::max(va.noise_scale, 0.05F);
        gva.noise_octaves = std::clamp(va.noise_octaves, 1U, 5U);
        gva.height_falloff = std::max(va.height_falloff, 0.0F);
        gva.base_height = va.base_height;
        gva.multi_scatter_boost = std::clamp(va.multi_scatter_boost, 0.0F, 1.0F);
        gva.phase_rayleigh_weight = std::clamp(va.phase_rayleigh_weight, 0.0F, 1.0F);

        std::uint32_t res_idx = 0xFFFFFFFFU;
        if (va.volume_resource_id != 0ULL) {
            if (const auto it = vol_res_index_by_id.find(va.volume_resource_id); it != vol_res_index_by_id.end()) {
                res_idx = it->second;
                const auto& vres = scene.resource_pool.volumes[res_idx];
                gva.format = static_cast<std::uint32_t>(vres.format);
                gva.bounds_min[0] = vres.bounds_min.x;
                gva.bounds_min[1] = vres.bounds_min.y;
                gva.bounds_min[2] = vres.bounds_min.z;
                gva.bounds_max[0] = vres.bounds_max.x;
                gva.bounds_max[1] = vres.bounds_max.y;
                gva.bounds_max[2] = vres.bounds_max.z;
                gva.voxel_size[0] = std::max(vres.voxel_size.x, 1.0e-4F);
                gva.voxel_size[1] = std::max(vres.voxel_size.y, 1.0e-4F);
                gva.voxel_size[2] = std::max(vres.voxel_size.z, 1.0e-4F);
                gva.data_bytes = vres.data.size();
            }
        }
        std::uint32_t temp_res_idx = 0xFFFFFFFFU;
        if (va.temperature_resource_id != 0ULL) {
            if (const auto it = vol_res_index_by_id.find(va.temperature_resource_id); it != vol_res_index_by_id.end()) {
                temp_res_idx = it->second;
                const auto& tres = scene.resource_pool.volumes[temp_res_idx];
                gva.temperature_bounds_min[0] = tres.bounds_min.x;
                gva.temperature_bounds_min[1] = tres.bounds_min.y;
                gva.temperature_bounds_min[2] = tres.bounds_min.z;
                gva.temperature_bounds_max[0] = tres.bounds_max.x;
                gva.temperature_bounds_max[1] = tres.bounds_max.y;
                gva.temperature_bounds_max[2] = tres.bounds_max.z;
            }
        } else {
            gva.temperature_bounds_min[0] = gva.bounds_min[0];
            gva.temperature_bounds_min[1] = gva.bounds_min[1];
            gva.temperature_bounds_min[2] = gva.bounds_min[2];
            gva.temperature_bounds_max[0] = gva.bounds_max[0];
            gva.temperature_bounds_max[1] = gva.bounds_max[1];
            gva.temperature_bounds_max[2] = gva.bounds_max[2];
        }
        vol_art_index_by_id[va.id] = static_cast<std::uint32_t>(out.volume_arts.size());
        out.volume_arts.push_back(gva);
        out.volume_art_resource_indices.push_back(res_idx);
        out.volume_art_temp_resource_indices.push_back(temp_res_idx);
    }

    std::unordered_map<Id, std::uint32_t> profile_index_by_id;
    profile_index_by_id.reserve(scene.art_pool.profiles.size());
    for (const auto& prof : scene.art_pool.profiles) {
        gpu::GpuArtProfile gpu_prof{};
        if (prof.surface_id != 0) {
            gpu_prof.surface_header_idx = surface_header_by_id.at(prof.surface_id);
        }
        if (prof.volume_id != 0) {
            if (const auto it = vol_art_index_by_id.find(prof.volume_id); it != vol_art_index_by_id.end()) {
                gpu_prof.volume_idx = it->second;
            }
        }
        profile_index_by_id[prof.id] = static_cast<std::uint32_t>(out.art_profiles.size());
        out.art_profiles.push_back(gpu_prof);
    }

    auto invert_3x4 = [](const Mat4& mat_row_major, float out_inv_row_major[12]) {
        const float a00 = mat_row_major.row_major_values[0], a01 = mat_row_major.row_major_values[1], a02 = mat_row_major.row_major_values[2],  tx = mat_row_major.row_major_values[3];
        const float a10 = mat_row_major.row_major_values[4], a11 = mat_row_major.row_major_values[5], a12 = mat_row_major.row_major_values[6],  ty = mat_row_major.row_major_values[7];
        const float a20 = mat_row_major.row_major_values[8], a21 = mat_row_major.row_major_values[9], a22 = mat_row_major.row_major_values[10], tz = mat_row_major.row_major_values[11];
        const float c00 = a11 * a22 - a12 * a21;
        const float c01 = a02 * a21 - a01 * a22;
        const float c02 = a01 * a12 - a02 * a11;
        const float c10 = a12 * a20 - a10 * a22;
        const float c11 = a00 * a22 - a02 * a20;
        const float c12 = a02 * a10 - a00 * a12;
        const float c20 = a10 * a21 - a11 * a20;
        const float c21 = a01 * a20 - a00 * a21;
        const float c22 = a00 * a11 - a01 * a10;
        const float det = a00 * c00 + a01 * c10 + a02 * c20;
        const float inv_det = (std::abs(det) > 1.0e-8F) ? (1.0F / det) : 1.0F;
        out_inv_row_major[0] = c00 * inv_det; out_inv_row_major[1] = c01 * inv_det; out_inv_row_major[2]  = c02 * inv_det;
        out_inv_row_major[4] = c10 * inv_det; out_inv_row_major[5] = c11 * inv_det; out_inv_row_major[6]  = c12 * inv_det;
        out_inv_row_major[8] = c20 * inv_det; out_inv_row_major[9] = c21 * inv_det; out_inv_row_major[10] = c22 * inv_det;
        out_inv_row_major[3]  = -(out_inv_row_major[0] * tx + out_inv_row_major[1] * ty + out_inv_row_major[2]  * tz);
        out_inv_row_major[7]  = -(out_inv_row_major[4] * tx + out_inv_row_major[5] * ty + out_inv_row_major[6]  * tz);
        out_inv_row_major[11] = -(out_inv_row_major[8] * tx + out_inv_row_major[9] * ty + out_inv_row_major[10] * tz);
    };

    for (const auto& inst : scene.binding.instances) {
        if (const auto* vi = std::get_if<VolumeInstance>(&inst.target)) {
            const std::uint32_t prof_idx = profile_index_by_id.at(vi->art_profile_id);
            const std::uint32_t v_art_idx = out.art_profiles[prof_idx].volume_idx;
            if (v_art_idx < out.volume_arts.size()) {
                gpu::GpuVolumeInstance gvi{};
                gvi.volume_art_idx = v_art_idx;
                gvi.cast_shadow = inst.visibility.cast_shadow ? 1U : 0U;
                gvi.visible_to_volume = inst.visibility.visible_to_volume ? 1U : 0U;
                const auto& va = out.volume_arts[v_art_idx];
                gvi.bounds_min[0] = va.bounds_min[0];
                gvi.bounds_min[1] = va.bounds_min[1];
                gvi.bounds_min[2] = va.bounds_min[2];
                gvi.bounds_max[0] = va.bounds_max[0];
                gvi.bounds_max[1] = va.bounds_max[1];
                gvi.bounds_max[2] = va.bounds_max[2];
                if (const auto it = vol_res_index_by_id.find(vi->volume_id); it != vol_res_index_by_id.end()) {
                    const auto& vr = scene.resource_pool.volumes[it->second];
                    gvi.bounds_min[0] = vr.bounds_min.x; gvi.bounds_min[1] = vr.bounds_min.y; gvi.bounds_min[2] = vr.bounds_min.z;
                    gvi.bounds_max[0] = vr.bounds_max.x; gvi.bounds_max[1] = vr.bounds_max.y; gvi.bounds_max[2] = vr.bounds_max.z;
                }
                invert_3x4(inst.transform_row_major, gvi.inv_transform_row_major);
                out.volume_instances.push_back(gvi);
            }
            continue;
        }
        const auto* mb = std::get_if<MeshBinding>(&inst.target);
        if (mb == nullptr) {
            return std::unexpected(Error{ErrorCode::InvalidScene, "only MeshBinding and VolumeInstance are supported"});
        }

        gpu::GpuRenderInstance gpu_inst{};
        gpu_inst.mesh_index = mesh_index_by_id.at(mb->mesh_id);
        gpu_inst.slice_offset = static_cast<std::uint32_t>(out.slices.size());
        gpu_inst.slice_count = static_cast<std::uint32_t>(mb->slices.size());
        gpu_inst.object_id_aov = inst.object_id_aov;
        gpu_inst.cast_shadow = inst.visibility.cast_shadow ? 1U : 0U;
        gpu_inst.visible_to_camera = inst.visibility.visible_to_camera ? 1U : 0U;
        for (int i = 0; i < 16; ++i) {
            gpu_inst.transform_row_major[i] = inst.transform_row_major.row_major_values[i];
        }

        for (const auto& slice : mb->slices) {
            out.slices.push_back(gpu::GpuMeshSlice{
                .first_triangle = slice.first_triangle,
                .triangle_count = slice.triangle_count,
                .art_profile_idx = profile_index_by_id.at(slice.art_profile_id),
            });
        }

        out.instances.push_back(gpu_inst);
    }

    out.lights.reserve(scene.light_pool.lights.size());
    for (const auto& light : scene.light_pool.lights) {
        out.lights.push_back(lower_light(light, tex_index_by_id));
    }

    // Collect emissive mesh triangles first so both analytic lights and emissive meshes
    // share the unified SAOH Light BVH (with emissive_cdf retained as 1-emitter fallback).
    {
        struct SurfaceEmissionInfo {
            float r{0.0F};
            float g{0.0F};
            float b{0.0F};
            std::uint32_t double_sided{0U};
            bool valid{false};
        };
        auto extract_surface_emission = [&](const std::uint32_t hdr_idx) -> SurfaceEmissionInfo {
            SurfaceEmissionInfo res{};
            if (hdr_idx >= out.shader_headers.size()) {
                return res;
            }
            const auto& hdr = out.shader_headers[hdr_idx];
            if (hdr.kind == gpu::GpuShaderKind::OpenPbr && hdr.parameter_offset < out.openpbr_shaders.size()) {
                const auto& sh = out.openpbr_shaders[hdr.parameter_offset];
                if (sh.emission_luminance > 0.0F && sh.emission_color_tex.texture_index == 0xFFFFFFFFU) {
                    res = {
                        sh.emission_color[0] * sh.emission_luminance,
                        sh.emission_color[1] * sh.emission_luminance,
                        sh.emission_color[2] * sh.emission_luminance,
                        sh.double_sided,
                        true,
                    };
                }
            } else if (hdr.kind == gpu::GpuShaderKind::Anime && hdr.parameter_offset < out.anime_shaders.size()) {
                const auto& sh = out.anime_shaders[hdr.parameter_offset];
                if (sh.emission_intensity > 0.0F && sh.emission_color_tex.texture_index == 0xFFFFFFFFU) {
                    res = {
                        sh.emission_color[0] * sh.emission_intensity,
                        sh.emission_color[1] * sh.emission_intensity,
                        sh.emission_color[2] * sh.emission_intensity,
                        sh.double_sided,
                        true,
                    };
                }
            }
            return res;
        };

        std::vector<double> powers;
        double total_power = 0.0;
        for (const auto& ginst : out.instances) {
            if (ginst.mesh_index >= out.meshes.size()) {
                continue;
            }
            const auto& mesh = out.meshes[ginst.mesh_index];
            const float* m = ginst.transform_row_major;
            auto xform_pt = [m](const Vec3& p) -> Vec3 {
                return Vec3{
                    m[0] * p.x + m[1] * p.y + m[2]  * p.z + m[3],
                    m[4] * p.x + m[5] * p.y + m[6]  * p.z + m[7],
                    m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11],
                };
            };
            for (std::uint32_t si = 0; si < ginst.slice_count; ++si) {
                const auto& sl = out.slices[ginst.slice_offset + si];
                if (sl.art_profile_idx >= out.art_profiles.size()) {
                    continue;
                }
                const SurfaceEmissionInfo em = extract_surface_emission(out.art_profiles[sl.art_profile_idx].surface_header_idx);
                if (!em.valid) {
                    continue;
                }
                const float elum = 0.2126F * em.r + 0.7152F * em.g + 0.0722F * em.b;
                if (elum <= 1.0e-6F) {
                    continue;
                }
                for (std::uint32_t t = 0; t < sl.triangle_count; ++t) {
                    const std::uint32_t tri_idx = sl.first_triangle + t;
                    if (static_cast<std::size_t>(tri_idx) * 3U + 2U >= mesh.indices.size()) {
                        break;
                    }
                    const Vec3 p0 = xform_pt(mesh.positions[mesh.indices[tri_idx * 3U + 0U]]);
                    const Vec3 p1 = xform_pt(mesh.positions[mesh.indices[tri_idx * 3U + 1U]]);
                    const Vec3 p2 = xform_pt(mesh.positions[mesh.indices[tri_idx * 3U + 2U]]);
                    const Vec3 e1{p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
                    const Vec3 e2{p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
                    const Vec3 cr{
                        e1.y * e2.z - e1.z * e2.y,
                        e1.z * e2.x - e1.x * e2.z,
                        e1.x * e2.y - e1.y * e2.x,
                    };
                    const float cr_len = std::sqrt(cr.x * cr.x + cr.y * cr.y + cr.z * cr.z);
                    const float area = 0.5F * cr_len;
                    if (area <= 1.0e-10F) {
                        continue;
                    }
                    const float inv_len = 1.0F / cr_len;
                    const double pwr = static_cast<double>(area) * static_cast<double>(elum) *
                                       (em.double_sided != 0U ? 2.0 : 1.0);
                    out.emissive_tris.push_back(gpu::GpuEmissiveTri{
                        .v0 = {p0.x, p0.y, p0.z},
                        .v1 = {p1.x, p1.y, p1.z},
                        .v2 = {p2.x, p2.y, p2.z},
                        .normal = {cr.x * inv_len, cr.y * inv_len, cr.z * inv_len},
                        .area = area,
                        .radiance = {em.r, em.g, em.b},
                        .pdf_discrete = 0.0F,
                        .double_sided = em.double_sided,
                    });
                    powers.push_back(pwr);
                    total_power += pwr;
                }
            }
        }
        if (total_power > 0.0 && !out.emissive_tris.empty()) {
            out.emissive_total_power = static_cast<float>(total_power);
            out.emissive_cdf.resize(out.emissive_tris.size() + 1U, 0.0F);
            double accum = 0.0;
            for (std::size_t i = 0; i < out.emissive_tris.size(); ++i) {
                out.emissive_tris[i].pdf_discrete = static_cast<float>(powers[i] / total_power);
                accum += powers[i];
                out.emissive_cdf[i + 1U] = static_cast<float>(accum / total_power);
            }
            out.emissive_cdf.back() = 1.0F;
        } else {
            out.emissive_tris.clear();
        }
    }

    // Build Unified Spatial + Orientation Light BVH (Conty & Kulla 2018) over analytic lights AND emissive triangles
    const std::size_t total_emitters = out.lights.size() + out.emissive_tris.size();
    if (total_emitters > 1U && (scene.scene_settings.integrator.acceleration.enable_light_tree || total_emitters > 4U)) {
        struct LightBbox {
            float bmin[3];
            float bmax[3];
            float center[3];
            float axis[3];
            float theta_o;
            float theta_e;
            float energy;
        };
        auto merge_cones = [](
            const float a_axis[3], const float a_to, const float a_te,
            const float b_axis[3], const float b_to, const float b_te,
            float out_axis[3], float& out_to, float& out_te) {
            constexpr float kPi = 3.14159265F;
            if (a_te >= kPi - 1.0e-4F || b_te >= kPi - 1.0e-4F) {
                out_axis[0] = 0.0F; out_axis[1] = 0.0F; out_axis[2] = 1.0F;
                out_to = kPi;
                out_te = kPi;
                return;
            }
            const float dot_ab = std::clamp(
                a_axis[0] * b_axis[0] + a_axis[1] * b_axis[1] + a_axis[2] * b_axis[2], -1.0F, 1.0F);
            const float theta_d = std::acos(dot_ab);
            const float theta_o_a = std::max(a_to, b_to);
            const float theta_o_b = std::min(a_to, b_to);
            if (std::min(theta_d + theta_o_b, kPi) <= theta_o_a) {
                const bool a_dom = (a_to >= b_to);
                const float* src = a_dom ? a_axis : b_axis;
                out_axis[0] = src[0]; out_axis[1] = src[1]; out_axis[2] = src[2];
                out_to = theta_o_a;
            } else {
                out_to = std::min(0.5F * (a_to + b_to + theta_d), kPi);
                const float theta_r = std::max(out_to - a_to, 0.0F);
                const float sin_d = std::sin(theta_d);
                if (sin_d > 1.0e-4F) {
                    const float t = std::sin(theta_r) / sin_d;
                    const float s = std::sin(std::max(theta_d - theta_r, 0.0F)) / sin_d;
                    float ax[3] = {
                        s * a_axis[0] + t * b_axis[0],
                        s * a_axis[1] + t * b_axis[1],
                        s * a_axis[2] + t * b_axis[2],
                    };
                    const float len = std::sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
                    if (len > 1.0e-5F) {
                        out_axis[0] = ax[0] / len; out_axis[1] = ax[1] / len; out_axis[2] = ax[2] / len;
                    } else {
                        out_axis[0] = a_axis[0]; out_axis[1] = a_axis[1]; out_axis[2] = a_axis[2];
                    }
                } else {
                    out_axis[0] = a_axis[0]; out_axis[1] = a_axis[1]; out_axis[2] = a_axis[2];
                }
            }
            out_te = std::max(a_te, b_te);
        };

        constexpr std::uint32_t kEmissiveTriBit = 0x80000000U;
        const std::size_t num_analytic = out.lights.size();
        const std::size_t num_em_tris = out.emissive_tris.size();
        std::vector<LightBbox> lboxes(total_emitters);
        out.light_tree_indices.resize(total_emitters);
        constexpr float kPi = 3.14159265F;
        for (std::size_t i = 0; i < num_analytic; ++i) {
            out.light_tree_indices[i] = static_cast<std::uint32_t>(i);
            const auto& L = out.lights[i];
            const float lum = std::max(0.2126F * L.color[0] + 0.7152F * L.color[1] + 0.0722F * L.color[2], 1.0e-4F);
            const float e = std::max(L.intensity * lum, 1.0e-4F);
            float ext = std::max({L.radius, L.size_xy[0], L.size_xy[1], 0.05F});
            float theta_o = 0.0F;
            float theta_e = kPi; // isotropic by default
            float ax[3] = {L.direction[0], L.direction[1], L.direction[2]};
            if (L.kind == gpu::GpuLightKind::Directional) {
                ext = 1.0e4F;
                theta_e = 0.5F * L.angular_diameter_rad;
            } else if (L.kind == gpu::GpuLightKind::Spot) {
                theta_e = 0.5F * L.outer_angle * (kPi / 180.0F);
            } else if (L.kind == gpu::GpuLightKind::Area &&
                       L.area_shape != gpu::GpuAreaLightShape::Sphere) {
                theta_e = 0.5F * kPi;
            } else if (L.kind == gpu::GpuLightKind::Laser) {
                theta_e = 0.5F * L.divergence_rad;
            }
            lboxes[i] = LightBbox{
                .bmin = {L.position[0] - ext, L.position[1] - ext, L.position[2] - ext},
                .bmax = {L.position[0] + ext, L.position[1] + ext, L.position[2] + ext},
                .center = {L.position[0], L.position[1], L.position[2]},
                .axis = {ax[0], ax[1], ax[2]},
                .theta_o = theta_o,
                .theta_e = theta_e,
                .energy = e,
            };
        }
        for (std::size_t ti = 0; ti < num_em_tris; ++ti) {
            const std::size_t slot = num_analytic + ti;
            out.light_tree_indices[slot] = kEmissiveTriBit | static_cast<std::uint32_t>(ti);
            const auto& T = out.emissive_tris[ti];
            const float lum = std::max(0.2126F * T.radiance[0] + 0.7152F * T.radiance[1] + 0.0722F * T.radiance[2], 1.0e-4F);
            const float e = std::max(T.area * lum * (T.double_sided != 0U ? 2.0F : 1.0F), 1.0e-6F);
            lboxes[slot] = LightBbox{
                .bmin = {std::min({T.v0[0], T.v1[0], T.v2[0]}), std::min({T.v0[1], T.v1[1], T.v2[1]}), std::min({T.v0[2], T.v1[2], T.v2[2]})},
                .bmax = {std::max({T.v0[0], T.v1[0], T.v2[0]}), std::max({T.v0[1], T.v1[1], T.v2[1]}), std::max({T.v0[2], T.v1[2], T.v2[2]})},
                .center = {(T.v0[0] + T.v1[0] + T.v2[0]) / 3.0F, (T.v0[1] + T.v1[1] + T.v2[1]) / 3.0F, (T.v0[2] + T.v1[2] + T.v2[2]) / 3.0F},
                .axis = {T.normal[0], T.normal[1], T.normal[2]},
                .theta_o = 0.0F,
                .theta_e = (T.double_sided != 0U) ? kPi : (0.5F * kPi),
                .energy = e,
            };
        }
        auto lbox_of = [&](const std::uint32_t encoded) -> const LightBbox& {
            return ((encoded & kEmissiveTriBit) != 0U)
                ? lboxes[num_analytic + (encoded & ~kEmissiveTriBit)]
                : lboxes[encoded];
        };

        auto build_node = [&](auto& self, const std::uint32_t first, const std::uint32_t count) -> std::uint32_t {
            const auto node_idx = static_cast<std::uint32_t>(out.light_tree_nodes.size());
            out.light_tree_nodes.push_back({});
            float bmin[3]{1.0e30F, 1.0e30F, 1.0e30F};
            float bmax[3]{-1.0e30F, -1.0e30F, -1.0e30F};
            float total_e = 0.0F;
            const auto& lb0 = lbox_of(out.light_tree_indices[first]);
            float c_axis[3]{lb0.axis[0], lb0.axis[1], lb0.axis[2]};
            float c_to = lb0.theta_o;
            float c_te = lb0.theta_e;
            for (std::uint32_t k = 0; k < count; ++k) {
                const auto& lb = lbox_of(out.light_tree_indices[first + k]);
                for (int a = 0; a < 3; ++a) {
                    bmin[a] = std::min(bmin[a], lb.bmin[a]);
                    bmax[a] = std::max(bmax[a], lb.bmax[a]);
                }
                if (k > 0U) {
                    float m_ax[3]{};
                    float m_to = 0.0F, m_te = 0.0F;
                    merge_cones(c_axis, c_to, c_te, lb.axis, lb.theta_o, lb.theta_e, m_ax, m_to, m_te);
                    c_axis[0] = m_ax[0]; c_axis[1] = m_ax[1]; c_axis[2] = m_ax[2];
                    c_to = m_to; c_te = m_te;
                }
                total_e += lb.energy;
            }
            if (count <= 2U) {
                out.light_tree_nodes[node_idx] = gpu::GpuLightTreeNode{
                    .bbox_min = {bmin[0], bmin[1], bmin[2]},
                    .energy = total_e,
                    .bbox_max = {bmax[0], bmax[1], bmax[2]},
                    .cos_theta_o = std::cos(c_to),
                    .axis = {c_axis[0], c_axis[1], c_axis[2]},
                    .cos_theta_e = std::cos(c_te),
                    .left_or_first = first,
                    .right_or_count = count,
                    .is_leaf = 1U,
                };
                return node_idx;
            }
            const float dx = bmax[0] - bmin[0];
            const float dy = bmax[1] - bmin[1];
            const float dz = bmax[2] - bmin[2];
            const float extents[3] = {dx, dy, dz};
            const float max_ext = std::max({dx, dy, dz, 1.0e-5F});

            // Conty & Kulla (2018) SAOH (Surface Area Orientation Heuristic) 8-bin sweep across all 3 axes
            constexpr int kBins = 8;
            int best_axis = (dy > dx && dy >= dz) ? 1 : ((dz > dx && dz > dy) ? 2 : 0);
            int best_split_bin = kBins / 2;
            float best_cost = std::numeric_limits<float>::max();

            auto omega_measure = [&](const float to, const float te) -> float {
                const float tw = std::min(to + te, kPi);
                return 2.0F * kPi * (1.0F - std::cos(to)) +
                       0.5F * kPi * (2.0F * tw * std::sin(to) - std::cos(to - 2.0F * tw) - 2.0F * to * std::sin(to) + std::cos(to));
            };

            for (int ax_i = 0; ax_i < 3; ++ax_i) {
                if (extents[ax_i] <= 1.0e-5F) {
                    continue;
                }
                struct Bin {
                    float bmin[3]{1.0e30F, 1.0e30F, 1.0e30F};
                    float bmax[3]{-1.0e30F, -1.0e30F, -1.0e30F};
                    float axis[3]{0.0F, 0.0F, 1.0F};
                    float to{0.0F};
                    float te{0.0F};
                    float energy{0.0F};
                    std::uint32_t cnt{0U};
                } bins[kBins];

                const float inv_ext = static_cast<float>(kBins) / extents[ax_i];
                for (std::uint32_t k = 0; k < count; ++k) {
                    const auto& lb = lbox_of(out.light_tree_indices[first + k]);
                    const int bi = std::clamp(static_cast<int>((lb.center[ax_i] - bmin[ax_i]) * inv_ext), 0, kBins - 1);
                    auto& B = bins[bi];
                    for (int a = 0; a < 3; ++a) {
                        B.bmin[a] = std::min(B.bmin[a], lb.bmin[a]);
                        B.bmax[a] = std::max(B.bmax[a], lb.bmax[a]);
                    }
                    if (B.cnt == 0U) {
                        B.axis[0] = lb.axis[0]; B.axis[1] = lb.axis[1]; B.axis[2] = lb.axis[2];
                        B.to = lb.theta_o; B.te = lb.theta_e;
                    } else {
                        float m_ax[3]{}, m_to = 0.0F, m_te = 0.0F;
                        merge_cones(B.axis, B.to, B.te, lb.axis, lb.theta_o, lb.theta_e, m_ax, m_to, m_te);
                        B.axis[0] = m_ax[0]; B.axis[1] = m_ax[1]; B.axis[2] = m_ax[2];
                        B.to = m_to; B.te = m_te;
                    }
                    B.energy += lb.energy;
                    ++B.cnt;
                }

                const float kr = max_ext / std::max(extents[ax_i], 1.0e-5F);
                for (int split = 1; split < kBins; ++split) {
                    Bin L{}, R{};
                    for (int i = 0; i < split; ++i) {
                        if (bins[i].cnt == 0U) continue;
                        for (int a = 0; a < 3; ++a) {
                            L.bmin[a] = std::min(L.bmin[a], bins[i].bmin[a]);
                            L.bmax[a] = std::max(L.bmax[a], bins[i].bmax[a]);
                        }
                        if (L.cnt == 0U) {
                            L.axis[0] = bins[i].axis[0]; L.axis[1] = bins[i].axis[1]; L.axis[2] = bins[i].axis[2];
                            L.to = bins[i].to; L.te = bins[i].te;
                        } else {
                            float m_ax[3]{}, m_to = 0.0F, m_te = 0.0F;
                            merge_cones(L.axis, L.to, L.te, bins[i].axis, bins[i].to, bins[i].te, m_ax, m_to, m_te);
                            L.axis[0] = m_ax[0]; L.axis[1] = m_ax[1]; L.axis[2] = m_ax[2];
                            L.to = m_to; L.te = m_te;
                        }
                        L.energy += bins[i].energy;
                        L.cnt += bins[i].cnt;
                    }
                    for (int i = split; i < kBins; ++i) {
                        if (bins[i].cnt == 0U) continue;
                        for (int a = 0; a < 3; ++a) {
                            R.bmin[a] = std::min(R.bmin[a], bins[i].bmin[a]);
                            R.bmax[a] = std::max(R.bmax[a], bins[i].bmax[a]);
                        }
                        if (R.cnt == 0U) {
                            R.axis[0] = bins[i].axis[0]; R.axis[1] = bins[i].axis[1]; R.axis[2] = bins[i].axis[2];
                            R.to = bins[i].to; R.te = bins[i].te;
                        } else {
                            float m_ax[3]{}, m_to = 0.0F, m_te = 0.0F;
                            merge_cones(R.axis, R.to, R.te, bins[i].axis, bins[i].to, bins[i].te, m_ax, m_to, m_te);
                            R.axis[0] = m_ax[0]; R.axis[1] = m_ax[1]; R.axis[2] = m_ax[2];
                            R.to = m_to; R.te = m_te;
                        }
                        R.energy += bins[i].energy;
                        R.cnt += bins[i].cnt;
                    }
                    if (L.cnt == 0U || R.cnt == 0U) continue;
                    auto box_sa = [](const float mn[3], const float mx[3]) -> float {
                        const float x = std::max(mx[0] - mn[0], 0.0F);
                        const float y = std::max(mx[1] - mn[1], 0.0F);
                        const float z = std::max(mx[2] - mn[2], 0.0F);
                        return 2.0F * (x * y + y * z + z * x);
                    };
                    const float cost = kr * (L.energy * box_sa(L.bmin, L.bmax) * omega_measure(L.to, L.te) +
                                             R.energy * box_sa(R.bmin, R.bmax) * omega_measure(R.to, R.te));
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_axis = ax_i;
                        best_split_bin = split;
                    }
                }
            }

            std::uint32_t mid = count / 2U;
            if (best_cost < std::numeric_limits<float>::max()) {
                const float split_pos = bmin[best_axis] +
                    (static_cast<float>(best_split_bin) / static_cast<float>(kBins)) * extents[best_axis];
                const auto mid_it = std::partition(
                    out.light_tree_indices.begin() + first,
                    out.light_tree_indices.begin() + first + count,
                    [&](const std::uint32_t idx) {
                        return lbox_of(idx).center[best_axis] < split_pos;
                    });
                const auto part_mid = static_cast<std::uint32_t>(mid_it - (out.light_tree_indices.begin() + first));
                if (part_mid > 0U && part_mid < count) {
                    mid = part_mid;
                } else {
                    std::nth_element(
                        out.light_tree_indices.begin() + first,
                        out.light_tree_indices.begin() + first + mid,
                        out.light_tree_indices.begin() + first + count,
                        [&](const std::uint32_t a, const std::uint32_t b) {
                            return lbox_of(a).center[best_axis] < lbox_of(b).center[best_axis];
                        });
                }
            } else {
                std::nth_element(
                    out.light_tree_indices.begin() + first,
                    out.light_tree_indices.begin() + first + mid,
                    out.light_tree_indices.begin() + first + count,
                    [&](const std::uint32_t a, const std::uint32_t b) {
                        return lbox_of(a).center[best_axis] < lbox_of(b).center[best_axis];
                    });
            }
            const std::uint32_t left = self(self, first, mid);
            const std::uint32_t right = self(self, first + mid, count - mid);
            float p_ax[3]{};
            float p_to = 0.0F, p_te = 0.0F;
            const auto& ln = out.light_tree_nodes[left];
            const auto& rn = out.light_tree_nodes[right];
            merge_cones(
                ln.axis, std::acos(std::clamp(ln.cos_theta_o, -1.0F, 1.0F)), std::acos(std::clamp(ln.cos_theta_e, -1.0F, 1.0F)),
                rn.axis, std::acos(std::clamp(rn.cos_theta_o, -1.0F, 1.0F)), std::acos(std::clamp(rn.cos_theta_e, -1.0F, 1.0F)),
                p_ax, p_to, p_te);
            out.light_tree_nodes[node_idx] = gpu::GpuLightTreeNode{
                .bbox_min = {bmin[0], bmin[1], bmin[2]},
                .energy = total_e,
                .bbox_max = {bmax[0], bmax[1], bmax[2]},
                .cos_theta_o = std::cos(p_to),
                .axis = {p_ax[0], p_ax[1], p_ax[2]},
                .cos_theta_e = std::cos(p_te),
                .left_or_first = left,
                .right_or_count = right,
                .is_leaf = 0U,
            };
            return node_idx;
        };
        build_node(build_node, 0U, static_cast<std::uint32_t>(total_emitters));
    }

    out.camera = lower_camera(scene.scene_settings.camera, width, height);
    out.environment = lower_environment(scene.scene_settings.environment, tex_index_by_id);
    out.integrator = lower_integrator(scene.scene_settings.integrator);
    out.dlss = lower_dlss(scene.scene_settings.dlss, tex_index_by_id);
    out.ai_gen = lower_ai_gen(scene.scene_settings.ai_gen);
    out.anti_aliasing = lower_anti_aliasing(scene.anti_aliasing);
    return out;
}

DlssResolution compute_dlss_render_resolution(
    const std::uint32_t display_width,
    const std::uint32_t display_height,
    const SceneDlss& dlss) {
    if (!dlss.enabled || dlss.mode == DlssMode::Off) {
        return {display_width, display_height, 1.0F};
    }

    float scale = 1.0F;
    switch (dlss.quality) {
    case DlssQuality::DLAA:
        scale = 1.0F;
        break;
    case DlssQuality::Quality:
        scale = 1.0F / 1.5F;
        break;
    case DlssQuality::Balanced:
        scale = 1.0F / 1.724138F;
        break;
    case DlssQuality::Performance:
        scale = 0.5F;
        break;
    case DlssQuality::UltraPerformance:
        scale = 1.0F / 3.0F;
        break;
    case DlssQuality::CustomScale:
        scale = std::clamp(dlss.temporal.custom_render_scale, 0.25F, 1.0F);
        break;
    }

    auto scaled_dim = [&](std::uint32_t d) -> std::uint32_t {
        if (scale >= 0.999F) {
            return d;
        }
        const auto raw = static_cast<std::uint32_t>(std::lround(static_cast<float>(d) * scale));
        const std::uint32_t even = (raw + 1U) & ~1U;
        return std::clamp(even, std::min(64U, d), d);
    };

    return {scaled_dim(display_width), scaled_dim(display_height), scale};
}

} // namespace vortex::internal
