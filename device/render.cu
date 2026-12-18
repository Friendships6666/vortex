#include <optix.h>
#include <cuda_runtime.h>
#include <vortex/gpu_scene.hpp>

extern "C" {
__constant__ vortex::gpu::LaunchParams params;
}

// Scene-wide OpenPBR feature specialization. Disabled feature blocks are skipped
// at runtime only when the host proved that no material in the scene uses them.
__device__ __forceinline__ bool vortex_openpbr_feature_enabled(const std::uint32_t bit) {
    return (params.scene.openpbr_feature_mask & bit) != 0U;
}
#define VORTEX_OPENPBR_FEATURE_EnableSheenAndCoat 1U
#define VORTEX_OPENPBR_FEATURE_EnableDispersion 2U
#define VORTEX_OPENPBR_FEATURE_EnableTranslucency 4U
#define VORTEX_OPENPBR_FEATURE_EnableMetallic 8U
#define OPENPBR_GET_SPECIALIZATION_CONSTANT(name) \
    vortex_openpbr_feature_enabled(VORTEX_OPENPBR_FEATURE_##name)

#ifdef VORTEX_HAS_NANOVDB
#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/SampleFromVoxels.h>
#endif

#include <openpbr_vec_cuda.hpp>
#include <openpbr_adapter.hpp>

namespace {

#include <samplers.cuh>
#include <path_guiding.cuh>
#include <shader_eval.cuh>
#include <surface_closure.cuh>
#include <light_sampling.cuh>

__device__ __forceinline__ void trace_radiance_ray(
    const vec3 ray_origin,
    const vec3 ray_dir,
    const bool use_ser,
    const float tmin,
    const float tmax,
    unsigned int& hit,
    unsigned int& px, unsigned int& py, unsigned int& pz,
    unsigned int& nx, unsigned int& ny, unsigned int& nz,
    unsigned int& inst_idx,
    unsigned int& prim_idx,
    unsigned int& uvx,
    unsigned int& uvy) {
    if (use_ser) {
        optixTraverse(
            static_cast<OptixTraversableHandle>(params.traversable),
            to_float3(ray_origin),
            to_float3(ray_dir),
            tmin,
            tmax,
            0.0f,
            OptixVisibilityMask(0xFF),
            OPTIX_RAY_FLAG_NONE,
            0U,
            1U,
            0U,
            hit, px, py, pz, nx, ny, nz, inst_idx, prim_idx, uvx, uvy);

        const unsigned int is_hit = optixHitObjectIsHit() ? 1U : 0U;
        const unsigned int inst_hint = is_hit ? (optixHitObjectGetInstanceId() & 0x7FU) : 0x7FU;
        const unsigned int coherence_hint = (is_hit << 7U) | inst_hint;
        optixReorder(coherence_hint, 8U);
        optixInvoke(hit, px, py, pz, nx, ny, nz, inst_idx, prim_idx, uvx, uvy);
    } else {
        optixTrace(
            static_cast<OptixTraversableHandle>(params.traversable),
            to_float3(ray_origin),
            to_float3(ray_dir),
            tmin,
            tmax,
            0.0f,
            OptixVisibilityMask(0xFF),
            OPTIX_RAY_FLAG_NONE,
            0U,
            1U,
            0U,
            hit, px, py, pz, nx, ny, nz, inst_idx, prim_idx, uvx, uvy);
    }
}

__device__ __forceinline__ bool trace_shadow_ray(
    const vec3 origin,
    const vec3 dir,
    const float t_max,
    const float rand_u = 0.5f,
    bool independent = false,
    unsigned int shadow_rng = 0U) {
    vec3 cur_o = origin;
    float rem_t = t_max;
    const int limit = independent ? 64 : 8;
    for (int step = 0; step < limit && rem_t > 1.0e-4f; ++step) {
        unsigned int hit = 0U;
        unsigned int px = 0U, py = 0U, pz = 0U;
        unsigned int nx = 0U, ny = 0U, nz = 0U;
        unsigned int inst_idx = 0U, prim_idx = 0U, uvx = 0U, uvy = 0U;
        optixTrace(
            static_cast<OptixTraversableHandle>(params.traversable),
            to_float3(cur_o),
            to_float3(dir),
            1.0e-4f,
            rem_t,
            0.0f,
            OptixVisibilityMask(1),
            OPTIX_RAY_FLAG_NONE,
            0U,
            1U,
            0U,
            hit, px, py, pz, nx, ny, nz, inst_idx, prim_idx, uvx, uvy);
        if (hit == 0U) {
            return false;
        }

        const vec3 hit_pos(__uint_as_float(px), __uint_as_float(py), __uint_as_float(pz));
        const vec3 outward_normal = normalize(vec3(__uint_as_float(nx), __uint_as_float(ny), __uint_as_float(nz)));
        const HitUvContext uv_ctx = make_hit_uv_context(
            inst_idx, prim_idx, __uint_as_float(uvx), __uint_as_float(uvy));
        const ShadowHitInfo sh_info = resolve_shadow_hit_info(uv_ctx, outward_normal);
        if (sh_info.is_transparent_thin_glass) {
            const float dist = length(hit_pos - cur_o);
            cur_o = hit_pos + dir * 1.0e-4f;
            rem_t -= (dist + 1.0e-4f);
            continue;
        }
        const std::uint32_t alpha_mode = sh_info.alpha_mode;
        const float alpha_cutoff = sh_info.alpha_cutoff;
        const std::uint32_t double_sided = sh_info.double_sided;
        const bool is_transmissive = sh_info.is_transmissive;
        const float raw_opacity = sh_info.raw_opacity;
        const float base_tex_alpha = sh_info.base_tex_alpha;

        const bool back_culled = !is_transmissive && double_sided == 0U &&
                                 dot(triangle_geometric_normal(uv_ctx), dir) > 0.0f;
        bool transparent_pass = back_culled;
        if (!transparent_pass && alpha_mode != static_cast<std::uint32_t>(vortex::gpu::GpuAlphaMode::Opaque)) {
            const vec4 vtx_col = compute_hit_vertex_color(uv_ctx);
            const float eff_alpha = clamp(raw_opacity * base_tex_alpha * vtx_col.w, 0.0f, 1.0f);
            if (alpha_mode == static_cast<std::uint32_t>(vortex::gpu::GpuAlphaMode::Mask)) {
                transparent_pass = (eff_alpha < alpha_cutoff);
            } else {
                if (independent) {
                    shadow_rng = pcg_hash(shadow_rng);
                    const float u = static_cast<float>(shadow_rng >> 8U) * 0x1p-24f;
                    transparent_pass = u >= eff_alpha;
                } else {
                    transparent_pass = rand_u > eff_alpha;
                }
            }
        }

        if (!transparent_pass) {
            return true;
        }
        const float dist = length(hit_pos - cur_o);
        cur_o = hit_pos + dir * 1.0e-4f;
        rem_t -= (dist + 1.0e-4f);
    }
    return independent && rem_t > 1.0e-4f;
}

#include <volume.cuh>

// Thin adapter binding Vortex's scene lights and OptiX visibility into the
// renderer-agnostic volume transport module.
struct VolumeRenderBridge {
    __device__ __forceinline__ bool occluded(
        const vec3& origin,
        const vec3& dir,
        const float max_t,
        const float rand_u) const {
        return trace_shadow_ray(origin, dir, max_t, rand_u, false, 0U);
    }

    __device__ __forceinline__ bool sample_volume_light(
        const vec3& position,
        const float rand_t,
        const float u0,
        const float u1,
        const float u2,
        VolumeLightSample& out) const {
        const auto* lights = reinterpret_cast<const vortex::gpu::GpuLight*>(params.scene.lights);
        const std::uint32_t count = params.scene.light_count;
        if (lights == nullptr || count == 0U || params.scene.lights == 0ULL) {
            return false;
        }
        const std::uint32_t li = min(static_cast<std::uint32_t>(u0 * static_cast<float>(count)), count - 1U);
        const auto& light = lights[li];
        if (!(light.intensity > 0.0f)) {
            return false;
        }
        const float pdf = 1.0f / static_cast<float>(count);
        const SampledLightEval ls = sample_scene_light(
            light, position, rand_t, u1, u2, pdf, params.scene.texture_count);
        if (!(ls.weight > 0.0f)) {
            return false;
        }
        vec3 color = ls.color * ls.weight;
        if (ls.use_texture && params.scene.textures != 0ULL && ls.texture_index < params.scene.texture_count) {
            const auto* textures = reinterpret_cast<const vortex::gpu::GpuTextureHandle*>(params.scene.textures);
            const float4 texel = tex2D<float4>(
                static_cast<cudaTextureObject_t>(textures[ls.texture_index].cuda_texture_object),
                ls.tex_u, ls.tex_v);
            color = color * vec3(texel.x, texel.y, texel.z);
        }
        out.direction = ls.direction;
        out.radiance = color;
        out.max_t = ls.shadow_tmax;
        out.cast_shadow = ls.cast_shadow;
        return true;
    }
};

__device__ __forceinline__ float agx_contrast_approx(const float x) {
    const float x2 = x * x;
    const float x4 = x2 * x2;
    return 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 + 0.1191f * x - 0.00232f;
}

__device__ __forceinline__ vec3 aces_tonemap(const vec3 x) {
    // Troy Sobotka AgX view transform (matches Blender 5.x AgX)
    const vec3 c = max(x, vec3(0.0f));
    vec3 v(
        0.84247906f * c.x + 0.07843360f * c.y + 0.07922375f * c.z,
        0.04232824f * c.x + 0.87846864f * c.y + 0.07916613f * c.z,
        0.04237565f * c.x + 0.07843360f * c.y + 0.87914297f * c.z);
    v.x = clamp((log2f(fmaxf(v.x, 1.0e-10f)) + 12.47393f) / 16.5f, 0.0f, 1.0f);
    v.y = clamp((log2f(fmaxf(v.y, 1.0e-10f)) + 12.47393f) / 16.5f, 0.0f, 1.0f);
    v.z = clamp((log2f(fmaxf(v.z, 1.0e-10f)) + 12.47393f) / 16.5f, 0.0f, 1.0f);
    v = vec3(agx_contrast_approx(v.x), agx_contrast_approx(v.y), agx_contrast_approx(v.z));
    vec3 out(
        1.19687901f * v.x - 0.09802088f * v.y - 0.09902974f * v.z,
       -0.05289685f * v.x + 1.15190313f * v.y - 0.09896118f * v.z,
       -0.05297164f * v.x - 0.09804345f * v.y + 1.15107367f * v.z);
    out = clamp(out, 0.0f, 1.0f);
    const float luma_srgb = 0.2126f * out.x + 0.7152f * out.y + 0.0722f * out.z;
    out = clamp(mix(vec3(luma_srgb), out, 1.14f), 0.0f, 1.0f);
    return vec3(powf(out.x, 2.65f), powf(out.y, 2.65f), powf(out.z, 2.65f));
}

__device__ __forceinline__ unsigned int to_byte(const float v) {
    return static_cast<unsigned int>(fminf(fmaxf(v * 255.0f + 0.5f, 0.0f), 255.0f));
}

} // namespace


__device__ __forceinline__ float2 compute_motion_vector(
    const vec3& world_pos,
    const vec3& ray_dir,
    const bool is_hit,
    const float cur_u,
    const float cur_v,
    const uint3& dim) {
    const auto& pcam = params.scene.prev_camera;
    const vec3 pcam_pos(pcam.position[0], pcam.position[1], pcam.position[2]);
    const vec3 pcam_fwd(pcam.forward[0], pcam.forward[1], pcam.forward[2]);
    const vec3 pcam_right(pcam.right[0], pcam.right[1], pcam.right[2]);
    const vec3 pcam_up(pcam.up[0], pcam.up[1], pcam.up[2]);
    const vec3 rel = is_hit ? (world_pos - pcam_pos) : ray_dir;
    const float depth = fmaxf(dot(rel, pcam_fwd), 1.0e-4f);
    const float p_ndc_x = dot(rel, pcam_right) / (depth * fmaxf(pcam.aspect * pcam.tan_half_fov_y, 1.0e-5f));
    const float p_ndc_y = dot(rel, pcam_up) / (depth * fmaxf(pcam.tan_half_fov_y, 1.0e-5f));
    const float prev_u = 0.5f * (p_ndc_x + 1.0f);
    const float prev_v = 0.5f * (1.0f - p_ndc_y);
    const float mv_x = (prev_u - cur_u) * static_cast<float>(dim.x) * params.scene.dlss.motion_vector_scale[0];
    const float mv_y = (prev_v - cur_v) * static_cast<float>(dim.y) * params.scene.dlss.motion_vector_scale[1];
    return make_float2(mv_x, mv_y);
}

__device__ __forceinline__ float2 sample_aperture_point(
    float u1,
    float u2,
    std::uint32_t blades,
    float rot_rad) {
    constexpr float kPi = 3.14159265358979323846f;
    if (blades >= 3U) {
        // Uniform polygonal N-gon aperture sampling
        const float sector_f = u1 * static_cast<float>(blades);
        const std::uint32_t sector = min(static_cast<std::uint32_t>(floorf(sector_f)), blades - 1U);
        const float a = sector_f - static_cast<float>(sector);
        float s1 = a;
        float s2 = u2;
        if (s1 + s2 > 1.0f) {
            s1 = 1.0f - s1;
            s2 = 1.0f - s2;
        }
        const float dtheta = (2.0f * kPi) / static_cast<float>(blades);
        const float th0 = rot_rad + static_cast<float>(sector) * dtheta;
        const float th1 = th0 + dtheta;
        return make_float2(
            s1 * cosf(th0) + s2 * cosf(th1),
            s1 * sinf(th0) + s2 * sinf(th1));
    }
    // Shirley concentric disk sampling
    const float sx = 2.0f * u1 - 1.0f;
    const float sy = 2.0f * u2 - 1.0f;
    if (sx == 0.0f && sy == 0.0f) {
        return make_float2(0.0f, 0.0f);
    }
    float r = 0.0f;
    float theta = 0.0f;
    if (fabsf(sx) > fabsf(sy)) {
        r = sx;
        theta = (kPi * 0.25f) * (sy / sx);
    } else {
        r = sy;
        theta = (kPi * 0.5f) - (kPi * 0.25f) * (sx / sy);
    }
    return make_float2(r * cosf(theta), r * sinf(theta));
}

__device__ __forceinline__ float generate_camera_ray(
    const vortex::gpu::GpuCamera& cam,
    const float u,
    const float v,
    const float rand_t,
    const float rand_lens_u,
    const float rand_lens_v,
    vec3& ray_origin,
    vec3& ray_dir) {
    constexpr float kPi = 3.14159265358979323846f;
    vec3 pos(cam.position[0], cam.position[1], cam.position[2]);
    vec3 fwd(cam.forward[0], cam.forward[1], cam.forward[2]);
    vec3 right(cam.right[0], cam.right[1], cam.right[2]);
    vec3 up(cam.up[0], cam.up[1], cam.up[2]);

    if (cam.motion_enabled != 0U) {
        const float t = clamp(rand_t + (v - 0.5f) * cam.rolling_shutter, 0.0f, 1.0f);
        const vec3 e_pos(cam.end_position[0], cam.end_position[1], cam.end_position[2]);
        const vec3 e_fwd(cam.end_forward[0], cam.end_forward[1], cam.end_forward[2]);
        const vec3 e_up(cam.end_up[0], cam.end_up[1], cam.end_up[2]);
        pos = pos * (1.0f - t) + e_pos * t;
        fwd = normalize(fwd * (1.0f - t) + e_fwd * t);
        const vec3 up_interp = normalize(up * (1.0f - t) + e_up * t);
        right = normalize(cross(fwd, up_interp));
        up = normalize(cross(right, fwd));
    }

    float sx = 2.0f * u - 1.0f;
    float sy = 1.0f - 2.0f * v;
    const float r2_raw = sx * sx + sy * sy;

    if (cam.projection == vortex::gpu::GpuCameraProjection::Perspective && (cam.radial_k1 != 0.0f || cam.radial_k2 != 0.0f)) {
        const float distort = 1.0f + cam.radial_k1 * r2_raw + cam.radial_k2 * r2_raw * r2_raw;
        sx *= distort;
        sy *= distort;
    }
    if (cam.projection == vortex::gpu::GpuCameraProjection::Perspective && fabsf(cam.anamorphic_squeeze - 1.0f) > 1.0e-4f) {
        sx /= cam.anamorphic_squeeze;
    }

    if (cam.projection == vortex::gpu::GpuCameraProjection::Orthographic) {
        // Orthographic
        const float half_h = 0.5f * cam.orthographic_height;
        const float half_w = half_h * cam.aspect;
        ray_origin = pos + right * (sx * half_w) + up * (sy * half_h);
        ray_dir = fwd;
    } else if (cam.projection == vortex::gpu::GpuCameraProjection::Equirectangular) {
        // Equirectangular 360x180
        const float phi = (u - 0.5f) * (2.0f * kPi);
        const float theta = (0.5f - v) * kPi;
        const float cos_t = cosf(theta);
        ray_origin = pos;
        ray_dir = normalize(
            fwd * (cos_t * cosf(phi)) +
            right * (cos_t * sinf(phi)) +
            up * sinf(theta));
    } else if (cam.projection == vortex::gpu::GpuCameraProjection::Fisheye) {
        // Equidistant 180-deg dome Fisheye
        const float fx = sx * cam.aspect;
        const float fy = sy;
        const float r = sqrtf(fx * fx + fy * fy);
        if (r > 1.0f) {
            ray_origin = pos;
            ray_dir = -fwd;
            return 0.0f;
        }
        const float theta = r * (0.5f * kPi);
        const float sin_t = sinf(theta);
        const float inv_r = (r > 1.0e-5f) ? (1.0f / r) : 0.0f;
        ray_origin = pos;
        ray_dir = normalize(
            fwd * cosf(theta) +
            right * (sin_t * fx * inv_r) +
            up * (sin_t * fy * inv_r));
    } else {
        // Perspective
        const float ndc_x = sx * cam.aspect * cam.tan_half_fov_y;
        const float ndc_y = sy * cam.tan_half_fov_y;
        ray_origin = pos;
        ray_dir = normalize(fwd + right * ndc_x + up * ndc_y);
    }

    if (cam.dof_enabled != 0U && cam.aperture_radius > 0.0f &&
        (cam.projection == vortex::gpu::GpuCameraProjection::Perspective ||
         cam.projection == vortex::gpu::GpuCameraProjection::Orthographic)) {
        const float2 lens_pt = sample_aperture_point(
            rand_lens_u, rand_lens_v, cam.aperture_blades, cam.blade_rotation_rad);
        const vec3 lens_offset = right * (lens_pt.x * cam.aperture_radius) + up * (lens_pt.y * cam.aperture_radius);
        const float cos_dir = fmaxf(dot(ray_dir, fwd), 1.0e-4f);
        const vec3 focus_pt = ray_origin + ray_dir * (cam.focus_distance / cos_dir);
        ray_origin = ray_origin + lens_offset;
        ray_dir = normalize(focus_pt - ray_origin);
    }

    const float vig = (cam.vignetting > 0.0f)
        ? clamp(1.0f - cam.vignetting * 0.5f * r2_raw, 0.0f, 1.0f)
        : 1.0f;
    return vig * cam.exposure_scale;
}

extern "C" __global__ void __raygen__rg() {
    const uint3 idx = optixGetLaunchIndex();
    const uint3 dim = optixGetLaunchDimensions();
    const std::uint32_t pixel_idx = idx.y * params.width + idx.x;

    const auto& cam = params.scene.camera;
    const auto& integ = params.scene.integrator;
    const auto& dlss = params.scene.dlss;

    const std::uint32_t spp = params.spp > 0 ? params.spp : 1U;
    const std::uint32_t max_bounces =
        (integ.kind == vortex::gpu::GpuIntegratorKind::DirectLighting) ? 1U : (integ.max_bounces > 0 ? integ.max_bounces : 1U);
    const bool is_debug_mode =
        (integ.kind == vortex::gpu::GpuIntegratorKind::DebugAlbedo ||
         integ.kind == vortex::gpu::GpuIntegratorKind::DebugNormal);
    const std::uint32_t effective_spp = is_debug_mode ? 1U : spp;
    const bool use_ser = integ.enable_ser != 0U;
    const bool use_dlss_jitter = (dlss.enabled != 0U && dlss.enable_subpixel_jitter != 0U);

    const unsigned int frame_seed = (integ.animate_seed != 0U || dlss.enabled != 0U)
        ? (params.frame_index * 9277U)
        : 0U;
    const unsigned int pixel_seed = pcg_hash(pixel_idx ^ integ.random_seed ^ frame_seed ^ 0x9E3779B9U);

    vec3 accum_sample(0.0f);
    vec3 accum_albedo(0.0f);
    vec3 accum_normal(0.0f);
    std::uint32_t guide_samples = 0U;
    vec3 accum_diffuse_albedo(0.0f);
    vec3 accum_specular_albedo(0.0f);
    float accum_roughness = 0.0f;
    float accum_hit_dist = 0.0f;
    float mv_accum_x = 0.0f;
    float mv_accum_y = 0.0f;
    std::uint32_t primary_object_id = 0U;

    float welford_mean = 0.0f;
    float welford_m2 = 0.0f;
    std::uint32_t samples_taken = 0U;
    std::uint32_t rays_traced = 0U;
    const std::uint32_t total_spp_est = params.sample_offset + effective_spp;
    const unsigned int spp_mask = (total_spp_est > 1U)
        ? ((1U << (32U - __clz(total_spp_est - 1U))) - 1U)
        : 0U;

    for (std::uint32_t s_local = 0; s_local < effective_spp; ++s_local) {
        const std::uint32_t s = params.sample_offset + s_local;
        const auto& aa = params.scene.anti_aliasing;
        unsigned int rng_state = pcg_hash(pixel_seed ^ (s * 1973U));
        float u_jit = 0.5f;
        float v_jit = 0.5f;
        if (aa.mode == 2U && aa.enable_blue_noise != 0U) {
            // Spatio-temporal blue-noise Cranley-Patterson rotation on unscrambled 2D Sobol
            // (Georgiev & Fajardo 2016 / Heitz & Belcour 2019)
            const float bn_u = blue_noise_2d(idx.x, idx.y, 0U, params.frame_index);
            const float bn_v = blue_noise_2d(idx.x, idx.y, 1U, params.frame_index);
            u_jit = fmodf(sobol_unscrambled_2d(s, 0U) + bn_u, 1.0f);
            v_jit = fmodf(sobol_unscrambled_2d(s, 1U) + bn_v, 1.0f);
        } else {
            u_jit = sample_1d(integ.sampler, s, 0U, pixel_seed, rng_state, spp_mask);
            v_jit = sample_1d(integ.sampler, s, 1U, pixel_seed, rng_state, spp_mask);
        }

        float jx = 0.5f;
        float jy = 0.5f;
        if (use_dlss_jitter) {
            jx = 0.5f + dlss.jitter_x + (u_jit - 0.5f) * integ.sample_jitter * 0.25f;
            jy = 0.5f + dlss.jitter_y + (v_jit - 0.5f) * integ.sample_jitter * 0.25f;
        } else if (aa.mode != 0U) {
            jx = 0.5f + sample_filter_inv_cdf(u_jit, aa) * integ.sample_jitter;
            jy = 0.5f + sample_filter_inv_cdf(v_jit, aa) * integ.sample_jitter;
        }

        const float u = (static_cast<float>(idx.x) + jx) / static_cast<float>(dim.x);
        const float v = (static_cast<float>(idx.y) + jy) / static_cast<float>(dim.y);
        const float cur_u_mv = (dlss.jitter_motion_vectors != 0U)
            ? u
            : ((static_cast<float>(idx.x) + 0.5f) / static_cast<float>(dim.x));
        const float cur_v_mv = (dlss.jitter_motion_vectors != 0U)
            ? v
            : ((static_cast<float>(idx.y) + 0.5f) / static_cast<float>(dim.y));

        const float rand_t = sample_1d(integ.sampler, s, 2U, pixel_seed, rng_state, spp_mask);
        const float rand_lu = sample_1d(integ.sampler, s, 3U, pixel_seed, rng_state, spp_mask);
        const float rand_lv = sample_1d(integ.sampler, s, 4U, pixel_seed, rng_state, spp_mask);

        vec3 ray_origin(0.0f);
        vec3 ray_dir(0.0f);
        const float cam_weight = generate_camera_ray(
            cam, u, v, rand_t, rand_lu, rand_lv, ray_origin, ray_dir);

        vec3 throughput(cam_weight);
        vec3 radiance(0.0f);
        vec3 indirect_radiance(0.0f);
        vec3 medium_absorption(0.0f);
        std::uint32_t diffuse_depth = 0U;
        std::uint32_t glossy_depth = 0U;
        std::uint32_t transmission_depth = 0U;
        std::uint32_t last_lobe_kind = 1U;
        float env_miss_weight = 1.0f;
        float prev_bsdf_pdf = 0.0f;
        bool prev_was_delta = true;
        bool prev_mesh_nee = false;
        vec3 prev_hit_pos(0.0f);
        vec3 prev_hit_normal(0.0f);
        bool prev_allow_backface = false;
        bool guide_written = false;
        unsigned int env_rng = pcg_hash(pixel_seed ^ (s * 0x9E3779B9U) ^ 0x6af3773dU);
        unsigned int volume_rng = pcg_hash(pixel_seed ^ (s * 0x85EBCA6BU) ^ 0x27D4EB2FU);
        std::uint32_t volume_depth = 0U;
        float cone_width = 0.0f;
        float cone_spread = (cam.projection == vortex::gpu::GpuCameraProjection::Perspective)
            ? ((2.0f * cam.tan_half_fov_y / static_cast<float>(dim.y)) /
               sqrtf(fmaxf(static_cast<float>(effective_spp), 1.0f)))
            : 0.0f;

        if (cam_weight <= 0.0f) {
            ++samples_taken;
            continue;
        }

        constexpr std::uint32_t max_consecutive_null_hits = 64U;
        std::uint32_t null_hits = 0U;
        // Separate stream: stacked layers must not reuse a Sobol/Halton variate.
        unsigned int alpha_state = pcg_hash(pixel_seed ^ (s * 1973U) ^ 0xA511E9B3U);
        constexpr std::uint32_t kMaxGuideRec = 6U;
        std::uint32_t g_cell[kMaxGuideRec]{};
        vec3 g_dir[kMaxGuideRec]{};
        float g_prefix_lum[kMaxGuideRec]{};
        float g_tp_lum[kMaxGuideRec]{};
        std::uint32_t g_rec_count = 0U;
        const bool use_guide_table = (params.path_guide_cells != 0ULL && params.path_guide_size > 0U && !is_debug_mode);
        for (std::uint32_t bounce = 0; bounce < max_bounces;) {
            unsigned int hit = 0U;
            unsigned int px = 0U, py = 0U, pz = 0U;
            unsigned int nx = 0U, ny = 0U, nz = 0U;
            unsigned int inst_idx = 0U;
            unsigned int prim_idx = 0U;
            unsigned int uvx = 0U, uvy = 0U;

            ++rays_traced;
            trace_radiance_ray(
                ray_origin, ray_dir, use_ser,
                (bounce == 0U && null_hits == 0U) ? cam.near_clip : 1.0e-6f,
                (bounce == 0U && null_hits == 0U) ? cam.far_clip : 1.0e16f,
                hit, px, py, pz, nx, ny, nz, inst_idx, prim_idx, uvx, uvy);

            if (hit == 0U) {
                const vec3 bg = eval_environment(ray_dir, bounce == 0U, last_lobe_kind);
                if (integ.kind == vortex::gpu::GpuIntegratorKind::DebugAlbedo) {
                    radiance = bg;
                } else if (integ.kind == vortex::gpu::GpuIntegratorKind::DebugNormal) {
                    radiance = vec3(0.5f, 0.5f, 1.0f);
                } else {
                    const float segment_max_t = (bounce == 0U && null_hits == 0U)
                        ? fmaxf(cam.far_clip, 1.0f)
                        : 1.0e16f;
                    apply_atmosphere(ray_origin, ray_dir, segment_max_t, throughput, radiance);
                    VolumeEvent volume_event{};
                    if (params.scene.volume_instance_count > 0U) {
                        volume_event = volume_integrate_world(
                            VolumeRenderBridge{}, ray_origin, ray_dir, segment_max_t, rand_t,
                            throughput, radiance, volume_rng,
                            static_cast<int>(integ.volume_max_steps),
                            integ.volume_homogeneous_shortcut != 0U);
                    }
                    if (volume_event.kind == VolumeEventKind::Scatter) {
                        const float scatter_dist = length(volume_event.position - ray_origin);
                        if (!guide_written) {
                            accum_albedo += vec3(1.0f);
                            accum_normal += -ray_dir;
                            guide_written = true;
                        }
                        if (bounce == 0U) {
                            accum_diffuse_albedo += vec3(1.0f);
                            accum_roughness += 1.0f;
                            accum_hit_dist += (dlss.depth_inverted != 0U)
                                ? (1.0f / (1.0f + scatter_dist))
                                : scatter_dist;
                            const float2 mv = compute_motion_vector(vec3(0.0f), ray_dir, false, cur_u_mv, cur_v_mv, dim);
                            mv_accum_x += mv.x;
                            mv_accum_y += mv.y;
                        }
                        ray_origin = volume_event.position;
                        ray_dir = volume_event.direction;
                        last_lobe_kind = 0U;
                        env_miss_weight = 1.0f;
                        prev_was_delta = false;
                        prev_mesh_nee = false;
                        ++volume_depth;
                        ++bounce;
                        if (integ.kind == vortex::gpu::GpuIntegratorKind::DirectLighting ||
                            bounce >= max_bounces ||
                            volume_depth >= max(integ.volume_bounces, 1U)) {
                            break;
                        }
                        continue;
                    }
                    if (volume_event.kind == VolumeEventKind::Absorbed) {
                        break;
                    }
                    // Only record distant-background denoiser guides when the ray
                    // actually reaches the environment without a volume vertex.
                    if (!guide_written) {
                        accum_albedo += bg;
                        accum_normal += (bounce == 0U) ? vec3(0.0f, 0.0f, 1.0f) : (-ray_dir);
                        guide_written = true;
                    }
                    if (bounce == 0U) {
                        accum_diffuse_albedo += bg;
                        accum_roughness += 1.0f;
                        accum_hit_dist += (dlss.depth_inverted != 0U) ? 0.0f : 1000.0f;
                        const float2 mv = compute_motion_vector(vec3(0.0f), ray_dir, false, cur_u_mv, cur_v_mv, dim);
                        mv_accum_x += mv.x;
                        mv_accum_y += mv.y;
                    }
                    if (bounce == 0U) {
                        radiance += throughput * bg;
                    } else {
                        indirect_radiance += throughput * bg * env_miss_weight;
                    }
                }
                break;
            }

            const vec3 hit_pos(__uint_as_float(px), __uint_as_float(py), __uint_as_float(pz));
            const float hit_dist = length(hit_pos - ray_origin);
            if (!is_debug_mode && integ.kind != vortex::gpu::GpuIntegratorKind::DebugHeatmap) {
                apply_atmosphere(ray_origin, ray_dir, hit_dist, throughput, radiance);
                VolumeEvent volume_event{};
                if (params.scene.volume_instance_count > 0U) {
                    volume_event = volume_integrate_world(
                        VolumeRenderBridge{}, ray_origin, ray_dir, hit_dist, rand_t,
                        throughput, radiance, volume_rng,
                        static_cast<int>(integ.volume_max_steps),
                        integ.volume_homogeneous_shortcut != 0U);
                }
                if (volume_event.kind == VolumeEventKind::Scatter) {
                    if (!guide_written) {
                        accum_albedo += vec3(1.0f);
                        accum_normal += -ray_dir;
                        guide_written = true;
                    }
                    if (bounce == 0U) {
                        accum_diffuse_albedo += vec3(1.0f);
                        accum_roughness += 1.0f;
                        accum_hit_dist += (dlss.depth_inverted != 0U)
                            ? (1.0f / (1.0f + length(volume_event.position - ray_origin)))
                            : length(volume_event.position - ray_origin);
                    }
                    ray_origin = volume_event.position;
                    ray_dir = volume_event.direction;
                    last_lobe_kind = 0U;
                    env_miss_weight = 1.0f;
                    prev_was_delta = false;
                    prev_mesh_nee = false;
                    ++volume_depth;
                    ++bounce;
                    if (integ.kind == vortex::gpu::GpuIntegratorKind::DirectLighting ||
                        bounce >= max_bounces ||
                        volume_depth >= max(integ.volume_bounces, 1U)) {
                        break;
                    }
                    continue;
                }
                if (volume_event.kind == VolumeEventKind::Absorbed) {
                    break;
                }
            }
            // Surface-medium absorption only applies after the ray actually reaches
            // the surface, not to volume scattering events that occur before it.
            if (medium_absorption.x > 0.0f || medium_absorption.y > 0.0f || medium_absorption.z > 0.0f) {
                throughput *= exp(-medium_absorption * hit_dist);
            }
            const vec3 outward_normal = normalize(vec3(__uint_as_float(nx), __uint_as_float(ny), __uint_as_float(nz)));
            const vec3 view_dir = -ray_dir;
            cone_width += cone_spread * hit_dist;
            const float world_footprint = (params.scene.anti_aliasing.enable_ray_cones != 0U)
                ? (cone_width / fmaxf(fabsf(dot(outward_normal, view_dir)), 0.15f))
                : 0.0f;

            const HitUvContext uv_ctx = make_hit_uv_context(
                inst_idx, prim_idx, __uint_as_float(uvx), __uint_as_float(uvy), world_footprint);

            SurfaceClosure sc{};
            bool skip_surface = false;
            resolve_surface_closure(
                uv_ctx, outward_normal, ray_dir, view_dir, throughput, cone_spread,
                bounce, integ.sampler, s, null_hits, pixel_seed, rng_state, spp_mask,
                sc, skip_surface);
            if (skip_surface) {
                if (++null_hits >= max_consecutive_null_hits) break;
                ray_origin = hit_pos + ray_dir * fmaxf(1.0e-6f, hit_dist * 1.0e-6f);
                continue;
            }
            null_hits = 0U;

            const vec3 hit_normal = sc.hit_normal;
            const vec3 geom_normal = sc.geom_normal;
            const bool is_delta_guide = sc.is_delta_guide;
            if (bounce == 0U) {
                const auto* instances = reinterpret_cast<const vortex::gpu::GpuRenderInstance*>(params.scene.instances);
                const std::uint32_t raw_obj_id = instances[inst_idx].object_id_aov;
                primary_object_id = (raw_obj_id > 0U) ? raw_obj_id : (inst_idx + 1U);
                accum_diffuse_albedo += sc.diffuse_albedo;
                accum_specular_albedo += sc.specular_albedo;
                accum_roughness += sc.specular_roughness;
                accum_hit_dist += (dlss.depth_inverted != 0U) ? (1.0f / (1.0f + hit_dist)) : hit_dist;
                const float2 mv = compute_motion_vector(hit_pos, ray_dir, true, cur_u_mv, cur_v_mv, dim);
                mv_accum_x += mv.x;
                mv_accum_y += mv.y;
            }

            if (integ.kind == vortex::gpu::GpuIntegratorKind::DebugAlbedo) {
                radiance = sc.base_color;
                break;
            }
            if (integ.kind == vortex::gpu::GpuIntegratorKind::DebugNormal) {
                radiance = geom_normal * 0.5f + vec3(0.5f);
                break;
            }
            if (sc.terminate_ray) {
                radiance += throughput * sc.terminate_radiance;
                break;
            }

            const vec3 local_emission = sc.emission;
            if (!guide_written && !is_delta_guide) {
                // Include surface emission in the denoiser albedo guide so OptiX does not
                // demodulate/suppress self-illuminated surfaces with dark base_color.
                accum_albedo += clamp(sc.base_color + local_emission, vec3(0.0f), vec3(1.0f));
                accum_normal += hit_normal;
                ++guide_samples;
                guide_written = true;
            }
            if (bounce == 0U) {
                radiance += throughput * local_emission;
            } else {
                float emissive_mis_w = 1.0f;
                if (sc.supports_mesh_nee && prev_mesh_nee && !prev_was_delta && params.scene.emissive_tri_count > 0U &&
                    params.scene.emissive_total_power > 0.0f && !sc.has_emission_texture &&
                    (local_emission.x > 0.0f || local_emission.y > 0.0f || local_emission.z > 0.0f)) {
                    const float tri_area = triangle_world_area(uv_ctx);
                    const float cos_light = fabsf(dot(geom_normal, view_dir));
                    const float area_eff = fmaxf(tri_area * (sc.double_sided != 0U ? 2.0f : 1.0f), 1.0e-12f);
                    float hit_light_pdf = 0.0f;
                    if (params.scene.light_tree_node_count > 0U) {
                        const std::uint32_t budget = light_tree_budget(params.scene.light_count + params.scene.emissive_tri_count);
                        const float tree_sel_pdf = eval_light_tree_emissive_selection_pdf(
                            prev_hit_pos, prev_hit_normal, prev_allow_backface, hit_pos, budget);
                        hit_light_pdf = (tree_sel_pdf / area_eff) * (hit_dist * hit_dist) / fmaxf(cos_light, 1.0e-12f);
                    } else {
                        const float elum = vortex::device::luminance(local_emission);
                        const float tri_power = area_eff * elum;
                        hit_light_pdf = (tri_power / params.scene.emissive_total_power) *
                            (hit_dist * hit_dist) / fmaxf(tri_area * cos_light, 1.0e-12f);
                    }
                    emissive_mis_w = prev_bsdf_pdf / fmaxf(prev_bsdf_pdf + hit_light_pdf, 1.0e-12f);
                }
                indirect_radiance += throughput * local_emission * emissive_mis_w;
            }

            // A direction proposal cannot infer a sampled closure from BSDF value.
            // Guide only single-class diffuse reflection until joint lobe PDFs exist.
            const bool can_guide_vertex = use_guide_table && sc.supports_path_guiding &&
                diffuse_depth < integ.diffuse_bounces && bounce + 1U < max_bounces;
            const auto* guide_cells = reinterpret_cast<const vortex::gpu::GpuPathGuideCell*>(params.path_guide_cells);
            std::uint32_t cur_guide_cell = 0U;
            float p_guide = 0.0f;
            if (can_guide_vertex) {
                const float gjx = rand_float(env_rng);
                const float gjy = rand_float(env_rng);
                const float gjz = rand_float(env_rng);
                cur_guide_cell = path_guide_cell_index(
                    hit_pos, geom_normal, params.path_guide_cell_size, params.path_guide_size, gjx, gjy, gjz);
                const auto& cell = guide_cells[cur_guide_cell];
                const float tot = cell.sum_w0 + cell.sum_w1;
                if (params.path_guide_pass > 0U && tot > 1.0e-4f && cell.sample_count >= 8U) {
                    const float count = static_cast<float>(cell.sample_count);
                    const float r0 = (cell.sum_w0 > 1.0e-5f)
                        ? length(vec3(cell.sum_dir0[0], cell.sum_dir0[1], cell.sum_dir0[2])) / cell.sum_w0
                        : 0.0f;
                    const float r1 = (cell.sum_w1 > 1.0e-5f)
                        ? length(vec3(cell.sum_dir1[0], cell.sum_dir1[1], cell.sum_dir1[2])) / cell.sum_w1
                        : 0.0f;
                    const float r_max = clamp(fmaxf(r0, r1), 0.0f, 1.0f);
                    p_guide = clamp(0.15f + 0.45f * r_max, 0.15f, 0.55f) * (count / (count + 32.0f));
                }
            }
            const auto continuation_pdf = [&](const vec3 direction, const float bsdf_pdf) {
                return p_guide > 0.0f
                    ? (1.0f - p_guide) * bsdf_pdf + p_guide * eval_path_guide_pdf(guide_cells[cur_guide_cell], direction, hit_normal)
                    : bsdf_pdf;
            };
            // Direct lighting (NEE) uses the same competing density as continuation.
            vec3 direct_radiance(0.0f);
            const auto& hdri = params.scene.environment;
            // Alpha has already selected a null event or an interacting surface.
            // On the interacting branch, both techniques sample the same BSDF.
            const bool env_nee = hdri.hdri_cdf != 0ULL &&
                hdri.visible_to_diffuse && hdri.visible_to_glossy && sc.supports_env_nee &&
                (integ.enable_reflective_caustics != 0U || diffuse_depth == 0U) &&
                diffuse_depth < integ.diffuse_bounces && glossy_depth < integ.glossy_bounces;
            if (env_nee) {
                float light_pdf;
                const float u_hdri1 = sample_1d(integ.sampler, s, 0x30000U + bounce * 16U + 14U, pixel_seed, rng_state, spp_mask);
                const float u_hdri2 = sample_1d(integ.sampler, s, 0x30000U + bounce * 16U + 15U, pixel_seed, rng_state, spp_mask);
                const vec3 L = sample_hdri(hdri, u_hdri1, u_hdri2, light_pdf);
                if (light_pdf > 0.0f && dot(geom_normal, L) > 0.0f) {
                    const vec3 f = surface_eval_bsdf(sc, L);
                    if (dot(f, f) > 0.0f) {
                        ++rays_traced;
                        if (!trace_shadow_ray(hit_pos + geom_normal * 1.0e-4f, L, 1.0e16f, 0.5f, true, env_rng)) {
                            const float bsdf_pdf = bounce + 1U < max_bounces ? continuation_pdf(L, surface_pdf(sc, L)) : 0.0f;
                            // Balance heuristic, with the light PDF canceled against the NEE estimator.
                            direct_radiance += f * eval_environment(L, false, 1U) / (light_pdf + bsdf_pdf);
                        }
                    }
                }
            }
            const bool mesh_nee = sc.supports_mesh_nee && params.scene.emissive_tri_count > 0U &&
                params.scene.emissive_total_power > 0.0f &&
                bounce + 1U < max_bounces &&
                diffuse_depth < integ.diffuse_bounces && glossy_depth < integ.glossy_bounces &&
                (integ.enable_reflective_caustics != 0U || diffuse_depth == 0U);
            const bool use_light_tree = (params.scene.light_tree_node_count > 0U);
            const auto* etris = reinterpret_cast<const vortex::gpu::GpuEmissiveTri*>(params.scene.emissive_tris);

            if (mesh_nee && !use_light_tree) {
                const float* ecdf = reinterpret_cast<const float*>(params.scene.emissive_cdf);
                constexpr int kRisCandidates = 4;
                float ris_w_sum = 0.0f;
                float sel_p_hat = 0.0f;
                float sel_light_pdf = 0.0f;
                float sel_dist = 0.0f;
                vec3 sel_L(0.0f);
                vec3 sel_contrib(0.0f);
                bool has_ris_cand = false;

                #pragma unroll 1
                for (int c_i = 0; c_i < kRisCandidates; ++c_i) {
                    const float u_em = sample_1d(integ.sampler, s, 0x30000U + bounce * 16U + c_i * 4U + 0U, pixel_seed, rng_state, spp_mask);
                    const float u_b1 = sample_1d(integ.sampler, s, 0x30000U + bounce * 16U + c_i * 4U + 1U, pixel_seed, rng_state, spp_mask);
                    const float u_b2 = sample_1d(integ.sampler, s, 0x30000U + bounce * 16U + c_i * 4U + 2U, pixel_seed, rng_state, spp_mask);
                    const float u_ris = sample_1d(integ.sampler, s, 0x30000U + bounce * 16U + c_i * 4U + 3U, pixel_seed, rng_state, spp_mask);
                    std::uint32_t lo = 0U;
                    std::uint32_t hi = params.scene.emissive_tri_count;
                    while (lo + 1U < hi) {
                        const std::uint32_t mid = (lo + hi) >> 1U;
                        if (ecdf[mid] <= u_em) lo = mid;
                        else hi = mid;
                    }
                    const auto& tri = etris[lo];
                    const float su = sqrtf(u_b1);
                    const float b0 = 1.0f - su;
                    const float b1 = su * (1.0f - u_b2);
                    const float b2 = su * u_b2;
                    const vec3 light_pos(
                        tri.v0[0] * b0 + tri.v1[0] * b1 + tri.v2[0] * b2,
                        tri.v0[1] * b0 + tri.v1[1] * b1 + tri.v2[1] * b2,
                        tri.v0[2] * b0 + tri.v1[2] * b1 + tri.v2[2] * b2);
                    vec3 L = light_pos - hit_pos;
                    const float dist2 = dot(L, L);
                    const float dist = sqrtf(fmaxf(dist2, 1.0e-12f));
                    L = L / dist;
                    const vec3 ln(tri.normal[0], tri.normal[1], tri.normal[2]);
                    const float raw_cos = dot(ln, -L);
                    const float cos_light = (tri.double_sided != 0U) ? fabsf(raw_cos) : raw_cos;
                    if (cos_light > 1.0e-5f && dot(geom_normal, L) > 0.0f && dist > 2.0e-3f) {
                        const float area_pdf = tri.pdf_discrete / fmaxf(tri.area * (tri.double_sided != 0U ? 2.0f : 1.0f), 1.0e-12f);
                        const float light_pdf = area_pdf * dist2 / cos_light;
                        const vec3 f = surface_eval_bsdf(sc, L);
                        if (dot(f, f) > 0.0f) {
                            const vec3 erad(tri.radiance[0], tri.radiance[1], tri.radiance[2]);
                            const vec3 unoccluded = erad * f * (cos_light / fmaxf(dist2, 1.0e-12f));
                            const float p_hat = vortex::device::luminance(unoccluded);
                            const float ris_w = (area_pdf > 1.0e-12f) ? (p_hat / area_pdf) : 0.0f;
                            if (ris_w > 0.0f) {
                                ris_w_sum += ris_w;
                                if (u_ris * ris_w_sum <= ris_w) {
                                    has_ris_cand = true;
                                    sel_p_hat = p_hat;
                                    sel_light_pdf = light_pdf;
                                    sel_dist = dist;
                                    sel_L = L;
                                    sel_contrib = unoccluded;
                                }
                            }
                        }
                    }
                }
                if (has_ris_cand && sel_p_hat > 1.0e-12f) {
                    ++rays_traced;
                    if (!trace_shadow_ray(hit_pos + geom_normal * 2.0e-4f, sel_L, sel_dist - 4.0e-4f, 0.5f, false, env_rng)) {
                        const float bsdf_pdf = continuation_pdf(sel_L, surface_pdf(sc, sel_L));
                        const float mis_w = sel_light_pdf / fmaxf(sel_light_pdf + bsdf_pdf, 1.0e-12f);
                        const float ucw = (ris_w_sum / static_cast<float>(kRisCandidates)) / sel_p_hat;
                        direct_radiance += sel_contrib * (ucw * mis_w);
                    }
                }
            }

            const auto* lights = reinterpret_cast<const vortex::gpu::GpuLight*>(params.scene.lights);
            const auto* scene_tex = reinterpret_cast<const vortex::gpu::GpuTextureHandle*>(params.scene.textures);
            LightTreeSample tree_samples[16];
            std::uint32_t light_iters = params.scene.light_count;
            if (use_light_tree) {
                const float u_tree = sample_1d(integ.sampler, s, 7U + bounce, pixel_seed, rng_state, spp_mask);
                const std::uint32_t budget = light_tree_budget(params.scene.light_count + params.scene.emissive_tri_count);
                light_iters = sample_light_tree_adaptive(
                    hit_pos, hit_normal, sc.supports_backface_nee, u_tree, budget, tree_samples);
            }
            for (std::uint32_t iter = 0; iter < light_iters; ++iter) {
                const float tree_pdf = use_light_tree ? tree_samples[iter].pdf : 1.0f;
                const std::uint32_t encoded_idx = use_light_tree ? tree_samples[iter].light_idx : iter;
                if (use_light_tree && (encoded_idx & 0x80000000U) != 0U) {
                    if (!mesh_nee) {
                        continue;
                    }
                    const std::uint32_t ti = encoded_idx & 0x7FFFFFFFU;
                    const auto& tri = etris[ti];
                    const float u_b1 = sample_1d(integ.sampler, s, 0x30000U + bounce * 16U + iter * 2U + 0U, pixel_seed, rng_state, spp_mask);
                    const float u_b2 = sample_1d(integ.sampler, s, 0x30000U + bounce * 16U + iter * 2U + 1U, pixel_seed, rng_state, spp_mask);
                    const float su = sqrtf(u_b1);
                    const float b0 = 1.0f - su;
                    const float b1 = su * (1.0f - u_b2);
                    const float b2 = su * u_b2;
                    const vec3 light_pos(
                        tri.v0[0] * b0 + tri.v1[0] * b1 + tri.v2[0] * b2,
                        tri.v0[1] * b0 + tri.v1[1] * b1 + tri.v2[1] * b2,
                        tri.v0[2] * b0 + tri.v1[2] * b1 + tri.v2[2] * b2);
                    vec3 L = light_pos - hit_pos;
                    const float dist2 = dot(L, L);
                    const float dist = sqrtf(fmaxf(dist2, 1.0e-12f));
                    L = L / dist;
                    const vec3 ln(tri.normal[0], tri.normal[1], tri.normal[2]);
                    const float raw_cos = dot(ln, -L);
                    const float cos_light = (tri.double_sided != 0U) ? fabsf(raw_cos) : raw_cos;
                    if (cos_light > 1.0e-5f && dot(geom_normal, L) > 0.0f && dist > 2.0e-3f) {
                        const vec3 f = surface_eval_bsdf(sc, L);
                        if (dot(f, f) > 0.0f) {
                            ++rays_traced;
                            if (!trace_shadow_ray(hit_pos + geom_normal * 2.0e-4f, L, dist - 4.0e-4f, 0.5f, false, env_rng)) {
                                const float area_eff = fmaxf(tri.area * (tri.double_sided != 0U ? 2.0f : 1.0f), 1.0e-12f);
                                const float area_pdf = tree_pdf / area_eff;
                                const float light_pdf = area_pdf * dist2 / cos_light;
                                const float bsdf_pdf = continuation_pdf(L, surface_pdf(sc, L));
                                const float mis_w = light_pdf / fmaxf(light_pdf + bsdf_pdf, 1.0e-12f);
                                const vec3 erad(tri.radiance[0], tri.radiance[1], tri.radiance[2]);
                                direct_radiance += erad * f * (cos_light / fmaxf(dist2 * area_pdf, 1.0e-12f)) * mis_w;
                            }
                        }
                    }
                    continue;
                }
                const std::uint32_t li = encoded_idx;
                const auto& light = lights[li];
                if (bounce > 0U) {
                    if ((last_lobe_kind == static_cast<std::uint32_t>(vortex::gpu::GpuLobeKind::Diffuse) && light.visible_to_diffuse == 0U) ||
                        (last_lobe_kind != static_cast<std::uint32_t>(vortex::gpu::GpuLobeKind::Diffuse) && light.visible_to_glossy == 0U)) {
                        continue;
                    }
                }

                const float lu1 = sample_1d(integ.sampler, s, 8U + li * 2U, pixel_seed, rng_state, spp_mask);
                const float lu2 = sample_1d(integ.sampler, s, 9U + li * 2U, pixel_seed, rng_state, spp_mask);
                const SampledLightEval ls = sample_scene_light(
                    light, hit_pos, rand_t, lu1, lu2, tree_pdf, params.scene.texture_count);
                const float ndl_geom = dot(geom_normal, ls.direction);
                if (ls.weight > 0.0f && sc.can_accept_direct_dir(ls.direction)) {
                    vec3 light_color = ls.color;
                    if (ls.use_texture) {
                        const float4 texel = tex2D<float4>(
                            static_cast<cudaTextureObject_t>(scene_tex[ls.texture_index].cuda_texture_object),
                            ls.tex_u, ls.tex_v);
                        light_color = light_color * vec3(texel.x, texel.y, texel.z);
                    }
                    if (ls.cast_shadow) ++rays_traced;
                    const bool backface_hit = (sc.supports_backface_nee && ndl_geom < 0.0f);
                    const bool smooth_lit = (dot(hit_normal, ls.direction) > 0.0f);
                    const vec3 shd_n = (smooth_lit && ndl_geom <= 0.0f) ? hit_normal : geom_normal;
                    const vec3 shd_origin = backface_hit ? (hit_pos - geom_normal * 5.0e-4f) : (hit_pos + shd_n * 1.2e-3f);
                    const float shd_u = backface_hit ? lu1 : lu2;
                    const bool occluded = ls.cast_shadow &&
                        ((!backface_hit && !smooth_lit && ndl_geom <= 0.0f) || trace_shadow_ray(shd_origin, ls.direction, ls.shadow_tmax, shd_u));
                    vec3 vol_vis = vec3(1.0f);
                    if (!occluded && params.scene.volume_instance_count > 0U) {
                        vol_vis = volume_transmittance_world(
                            VolumeRenderBridge{}, shd_origin, ls.direction, ls.shadow_tmax,
                            env_rng, static_cast<int>(integ.volume_max_steps),
                            integ.volume_homogeneous_shortcut != 0U);
                    }
                    direct_radiance += surface_eval_direct(sc, uv_ctx, ls.direction, light_color * ls.weight * vol_vis, occluded, false);
                }
            }

            // PhysicalSky Sun NEE
            vec3 sun_L(0.0f);
            vec3 sun_radiance(0.0f);
            if (env_has_sun_nee(params.scene.environment, sun_L, sun_radiance) && sc.can_accept_direct_dir(sun_L)) {
                ++rays_traced;
                const float ndl_sun_geom = dot(geom_normal, sun_L);
                const float u_sun_shd = sample_1d(integ.sampler, s, 70U + bounce, pixel_seed, rng_state, spp_mask);
                const bool sun_occluded = (ndl_sun_geom <= 0.0f) ||
                    trace_shadow_ray(hit_pos + geom_normal * 5.0e-4f, sun_L, 1.0e16f, u_sun_shd);
                const vec3 vol_sun_tr = (!sun_occluded && params.scene.volume_instance_count > 0U)
                    ? volume_transmittance_world(
                          VolumeRenderBridge{}, hit_pos + geom_normal * 5.0e-4f, sun_L, 1.0e16f,
                          env_rng, static_cast<int>(integ.volume_max_steps),
                          integ.volume_homogeneous_shortcut != 0U)
                    : vec3(1.0f);
                direct_radiance += surface_eval_direct(sc, uv_ctx, sun_L, sun_radiance * vol_sun_tr, sun_occluded, true);
            }

            if (integ.clamp_direct > 0.0f) {
                const float dlum = vortex::device::luminance(direct_radiance);
                if (dlum > integ.clamp_direct) {
                    direct_radiance *= (integ.clamp_direct / dlum);
                }
            }
            if (bounce == 0U) {
                radiance += throughput * direct_radiance;
            } else {
                indirect_radiance += throughput * direct_radiance;
            }

            if (integ.enable_nrc != 0U && params.nrc_hash_table != 0ULL && params.nrc_hash_size > 0U && bounce >= 1U) {
                auto* nrc_table = reinterpret_cast<float4*>(params.nrc_hash_table);
                const std::uint32_t slot = nrc_hash_cell(hit_pos, geom_normal, params.nrc_hash_size);
                const float4 cached = nrc_table[slot];
                if (bounce >= 2U && cached.w >= 8.0f) {
                    const vec3 cached_rad(cached.x / cached.w, cached.y / cached.w, cached.z / cached.w);
                    radiance += throughput * cached_rad * 0.5f;
                    break;
                }
                const vec3 total_local = direct_radiance + local_emission;
                atomicAdd(&nrc_table[slot].x, total_local.x);
                atomicAdd(&nrc_table[slot].y, total_local.y);
                atomicAdd(&nrc_table[slot].z, total_local.z);
                atomicAdd(&nrc_table[slot].w, 1.0f);
            }

            if (integ.kind == vortex::gpu::GpuIntegratorKind::DirectLighting || bounce + 1U >= max_bounces) {
                break;
            }

            // Sample next bounce
            const std::uint32_t dim_base = 0x10000U + bounce * 4U;
            const vec3 rand3(
                clamp(sample_1d(integ.sampler, s, dim_base + 0U, pixel_seed, rng_state, spp_mask), 0.0f, 0.9999999f),
                clamp(sample_1d(integ.sampler, s, dim_base + 1U, pixel_seed, rng_state, spp_mask), 0.0f, 0.9999999f),
                clamp(sample_1d(integ.sampler, s, dim_base + 2U, pixel_seed, rng_state, spp_mask), 0.0f, 0.9999999f));

            vec3 next_dir(0.0f);
            vec3 weight(0.0f);
            float pdf = 0.0f;
            std::uint32_t lobe_kind = 0U;
            bool sampled_transmission = false;
            bool sampled_delta = false;
            bool handled_primary_thin_glass = false;

            if (bounce == 0U && integ.kind == vortex::gpu::GpuIntegratorKind::PathTracing &&
                sc.is_primary_thin_glass() && transmission_depth < integ.transmission_bounces) {
                const vec3 refl_dir = normalize(reflect(ray_dir, hit_normal));
                unsigned int r_hit = 0U, r_px = 0U, r_py = 0U, r_pz = 0U;
                unsigned int r_nx = 0U, r_ny = 0U, r_nz = 0U, r_inst = 0U, r_prim = 0U, r_uvx = 0U, r_uvy = 0U;
                ++rays_traced;
                trace_radiance_ray(
                    hit_pos + geom_normal * 1.0e-4f, refl_dir, use_ser, 1.0e-4f, 1.0e16f,
                    r_hit, r_px, r_py, r_pz, r_nx, r_ny, r_nz, r_inst, r_prim, r_uvx, r_uvy);
                if (r_hit == 0U) {
                    const float cos_v = clamp(dot(hit_normal, view_dir), 0.0f, 1.0f);
                    const float ior_r = fmaxf(sc.specular_ior, 1.0f);
                    const float f0_sqrt = (ior_r - 1.0f) / (ior_r + 1.0f);
                    const float f0 = f0_sqrt * f0_sqrt;
                    const float f1 = f0 + (1.0f - f0) * powf(1.0f - cos_v, 5.0f);
                    const float f_slab = (2.0f * f1) / fmaxf(1.0f + f1, 1.0e-4f);
                    const float r_w = f_slab * sc.specular_weight;
                    const vec3 env_r = eval_environment(refl_dir, false, 1U);
                    radiance += throughput * r_w * env_r;
                    next_dir = ray_dir;
                    weight = sc.transmission_color * fmaxf(1.0f - r_w, 0.0f);
                    pdf = 1.0f;
                    lobe_kind = 1U;
                    sampled_transmission = true;
                    sampled_delta = true;
                    handled_primary_thin_glass = true;
                }
            }

            if (!handled_primary_thin_glass) {
                if (p_guide > 0.0f && sample_1d(integ.sampler, s, 0x30000U + bounce * 8U + 5U, pixel_seed, rng_state, spp_mask) < p_guide) {
                    const auto& cell = guide_cells[cur_guide_cell];
                    const float bin_u = sample_1d(integ.sampler, s, 0x30000U + bounce * 8U + 6U, pixel_seed, rng_state, spp_mask);
                    const float dir_u = sample_1d(integ.sampler, s, 0x30000U + bounce * 8U + 7U, pixel_seed, rng_state, spp_mask);
                    const float dir_v = sample_1d(integ.sampler, s, 0x30000U + bounce * 8U + 8U, pixel_seed, rng_state, spp_mask);
                    next_dir = sample_path_guide_dir(cell, hit_normal, bin_u, dir_u, dir_v);
                    if (dot(next_dir, geom_normal) <= 0.0f) {
                        break;
                    }
                    const vec3 f = surface_eval_bsdf(sc, next_dir);
                    const float pdf_bsdf = surface_pdf(sc, next_dir);
                    const float pdf_mix = continuation_pdf(next_dir, pdf_bsdf);
                    if (pdf_mix <= 1.0e-6f || (f.x <= 0.0f && f.y <= 0.0f && f.z <= 0.0f)) {
                        break;
                    }
                    weight = f / pdf_mix;
                    pdf = pdf_mix;
                    lobe_kind = 0U;
                    sampled_transmission = false;
                    sampled_delta = false;
                } else {
                    if (!surface_sample_bsdf(
                            sc, rand3, next_dir, weight, pdf, lobe_kind,
                            sampled_transmission, sampled_delta)) {
                        break;
                    }
                    if (p_guide > 0.0f) {
                        if (sampled_delta) {
                            weight /= (1.0f - p_guide);
                        } else {
                            const float pdf_mix = continuation_pdf(next_dir, pdf);
                            weight *= pdf / pdf_mix;
                            pdf = pdf_mix;
                        }
                    }
                }
            }
            last_lobe_kind = lobe_kind;
            prev_bsdf_pdf = pdf;
            prev_was_delta = sampled_delta;
            prev_mesh_nee = mesh_nee && !sampled_transmission;
            prev_hit_pos = hit_pos;
            prev_hit_normal = hit_normal;
            prev_allow_backface = sc.supports_backface_nee;
            if (can_guide_vertex && !sampled_transmission && g_rec_count < kMaxGuideRec) {
                g_cell[g_rec_count] = cur_guide_cell;
                g_dir[g_rec_count] = next_dir;
                g_prefix_lum[g_rec_count] = vortex::device::luminance(radiance + indirect_radiance);
                g_tp_lum[g_rec_count] = fmaxf(vortex::device::luminance(throughput), 1.0e-4f);
                ++g_rec_count;
            }
            env_miss_weight = env_nee && !sampled_delta
                ? pdf / (pdf + hdri_direction_pdf(next_dir, hdri))
                : 1.0f;
            cone_spread += (lobe_kind == static_cast<std::uint32_t>(vortex::gpu::GpuLobeKind::Diffuse)) ? 0.25f : (sc.specular_roughness * 0.5f);

            const float outgoing_side = dot(next_dir, geom_normal);
            // The sampled lobe decides the event type; the actual triangle decides
            // whether the resulting direction is on the valid side of the boundary.
            if (sc.enforce_hemisphere_side && (sampled_transmission ? outgoing_side >= 0.0f : outgoing_side <= 0.0f)) break;

            if (lobe_kind == static_cast<std::uint32_t>(vortex::gpu::GpuLobeKind::Diffuse)) {
                if (diffuse_depth >= integ.diffuse_bounces) break;
                ++diffuse_depth;
            } else if (sampled_transmission) {
                if (transmission_depth >= integ.transmission_bounces) break;
                ++transmission_depth;
            } else {
                if (glossy_depth >= integ.glossy_bounces) break;
                if (integ.enable_reflective_caustics == 0U && diffuse_depth > 0U) break;
                ++glossy_depth;
            }

            throughput *= weight;

            if (bounce >= integ.rr_start_bounce) {
                const float p_survive = clamp(
                    fmaxf(throughput.x, fmaxf(throughput.y, throughput.z)),
                    integ.rr_min_survival,
                    0.95f);
                const float u_rr = sample_1d(integ.sampler, s, dim_base + 3U, pixel_seed, rng_state, spp_mask);
                if (u_rr > p_survive) {
                    break;
                }
                throughput /= p_survive;
            }

            surface_update_medium(sc, sampled_transmission, throughput, medium_absorption);
            ray_origin = hit_pos + geom_normal * (dot(next_dir, geom_normal) >= 0.0f ? 1.0e-4f : -1.0e-4f);
            ray_dir = next_dir;
            ++bounce;
        }

        if (integ.clamp_indirect > 0.0f && !is_debug_mode) {
            const float ilum = vortex::device::luminance(indirect_radiance);
            if (ilum > integ.clamp_indirect) {
                indirect_radiance *= (integ.clamp_indirect / ilum);
            }
        }
        radiance += indirect_radiance;
        if (use_guide_table && g_rec_count > 0U && params.path_guide_pass < 3U &&
            params.path_guide_train_cells != 0ULL) {
            const float total_lum = vortex::device::luminance(radiance);
            auto* guide_cells = reinterpret_cast<vortex::gpu::GpuPathGuideCell*>(params.path_guide_train_cells);
            for (std::uint32_t k = 0U; k < g_rec_count; ++k) {
                auto& gc = guide_cells[g_cell[k]];
                atomicAdd(&gc.sample_count, 1U);
                const float contrib = fminf(
                    fmaxf(total_lum - g_prefix_lum[k], 0.0f) / g_tp_lum[k],
                    150.0f);
                if (contrib > 1.0e-5f) {
                    const vec3 d = g_dir[k];
                    const float w0 = gc.sum_w0;
                    const vec3 v0(gc.sum_dir0[0], gc.sum_dir0[1], gc.sum_dir0[2]);
                    const float len0 = length(v0);
                    const bool use_lobe0 = (w0 <= 1.0e-5f || len0 <= 1.0e-5f || dot(d, v0 / len0) >= 0.25f);
                    if (use_lobe0) {
                        atomicAdd(&gc.sum_dir0[0], d.x * contrib);
                        atomicAdd(&gc.sum_dir0[1], d.y * contrib);
                        atomicAdd(&gc.sum_dir0[2], d.z * contrib);
                        atomicAdd(&gc.sum_w0, contrib);
                    } else {
                        atomicAdd(&gc.sum_dir1[0], d.x * contrib);
                        atomicAdd(&gc.sum_dir1[1], d.y * contrib);
                        atomicAdd(&gc.sum_dir1[2], d.z * contrib);
                        atomicAdd(&gc.sum_w1, contrib);
                    }
                }
            }
        }
        accum_sample += radiance;
        ++samples_taken;

        if (integ.adaptive_sampling != 0U && !is_debug_mode) {
            const float lum = vortex::device::luminance(radiance);
            const float delta = lum - welford_mean;
            welford_mean += delta / static_cast<float>(samples_taken);
            welford_m2 += delta * (lum - welford_mean);
            if (samples_taken >= integ.adaptive_min_samples && (samples_taken & 7U) == 0U) {
                const float variance = welford_m2 / static_cast<float>(samples_taken - 1U);
                const float std_err = sqrtf(variance / static_cast<float>(samples_taken));
                if (std_err <= integ.adaptive_threshold * fmaxf(welford_mean, 0.05f)) {
                    break;
                }
            }
        }
    }

    const bool is_first_pass = (params.sample_offset == 0U);
    const bool is_final_pass = (params.path_guide_final_pass != 0U);
    float total_w = static_cast<float>(samples_taken > 0U ? samples_taken : 1U);
    float total_guide_w = static_cast<float>(guide_samples);
    vec3 sum_sample = accum_sample;
    vec3 sum_albedo = accum_albedo;
    vec3 sum_normal = accum_normal;
    if (!is_first_pass && params.accum_buffer != 0ULL) {
        const float4 prev_c = reinterpret_cast<const float4*>(params.accum_buffer)[pixel_idx];
        sum_sample += vec3(prev_c.x, prev_c.y, prev_c.z);
        total_w += prev_c.w;
        if (params.albedo_buffer != 0ULL) {
            const float4 prev_a = reinterpret_cast<const float4*>(params.albedo_buffer)[pixel_idx];
            sum_albedo += vec3(prev_a.x, prev_a.y, prev_a.z);
            total_guide_w += prev_a.w;
        }
        if (params.normal_buffer != 0ULL) {
            const float4 prev_n = reinterpret_cast<const float4*>(params.normal_buffer)[pixel_idx];
            sum_normal += vec3(prev_n.x, prev_n.y, prev_n.z);
        }
    }

    const float inv_total_w = 1.0f / fmaxf(total_w, 1.0f);
    const float inv_guide_w = 1.0f / fmaxf(total_guide_w, 1.0f);
    const float inv_samples = 1.0f / static_cast<float>(samples_taken > 0U ? samples_taken : 1U);
    const float max_expected_rays = static_cast<float>(effective_spp) * static_cast<float>(max_bounces * 2U);
    vec3 color = (integ.kind == vortex::gpu::GpuIntegratorKind::DebugHeatmap)
        ? heatmap_color(static_cast<float>(rays_traced) / fmaxf(max_expected_rays, 1.0f))
        : (is_final_pass ? (sum_sample * inv_total_w) : sum_sample);

    if (params.albedo_buffer != 0ULL) {
        const vec3 alb = is_final_pass ? (sum_albedo * inv_guide_w) : sum_albedo;
        reinterpret_cast<float4*>(params.albedo_buffer)[pixel_idx] = make_float4(alb.x, alb.y, alb.z, is_final_pass ? 1.0f : total_guide_w);
    }
    if (params.normal_buffer != 0ULL) {
        const vec3 nrm = is_final_pass
            ? ((total_guide_w > 0.0f) ? normalize(sum_normal * inv_guide_w) : vec3(0.0f))
            : sum_normal;
        reinterpret_cast<float4*>(params.normal_buffer)[pixel_idx] = make_float4(nrm.x, nrm.y, nrm.z, 0.0f);
    }
    if (params.diffuse_albedo_buffer != 0ULL) {
        const vec3 diff_alb = accum_diffuse_albedo * inv_samples;
        reinterpret_cast<float4*>(params.diffuse_albedo_buffer)[pixel_idx] = make_float4(diff_alb.x, diff_alb.y, diff_alb.z, 1.0f);
    }
    if (params.specular_albedo_buffer != 0ULL) {
        const vec3 spec_alb = accum_specular_albedo * inv_samples;
        reinterpret_cast<float4*>(params.specular_albedo_buffer)[pixel_idx] = make_float4(spec_alb.x, spec_alb.y, spec_alb.z, 1.0f);
    }
    if (params.normal_roughness_buffer != 0ULL) {
        const vec3 nrm = normalize(accum_normal * inv_samples);
        const float rough = accum_roughness * inv_samples;
        reinterpret_cast<float4*>(params.normal_roughness_buffer)[pixel_idx] = make_float4(nrm.x, nrm.y, nrm.z, rough);
    }
    if (params.specular_hit_dist_buffer != 0ULL) {
        reinterpret_cast<float*>(params.specular_hit_dist_buffer)[pixel_idx] = accum_hit_dist * inv_samples;
    }
    if (params.motion_vector_buffer != 0ULL) {
        reinterpret_cast<float2*>(params.motion_vector_buffer)[pixel_idx] =
            make_float2(mv_accum_x * inv_samples, mv_accum_y * inv_samples);
    }
    if (params.object_id_buffer != 0ULL) {
        reinterpret_cast<std::uint32_t*>(params.object_id_buffer)[pixel_idx] = primary_object_id;
    }
    if (params.accum_buffer != 0ULL) {
        reinterpret_cast<float4*>(params.accum_buffer)[pixel_idx] =
            make_float4(color.x, color.y, color.z, is_final_pass ? 1.0f : total_w);
    }

    if (params.output_rgba8 != 0ULL) {
        const vec3 mapped = is_debug_mode || (integ.kind == vortex::gpu::GpuIntegratorKind::DebugHeatmap)
            ? clamp(color, 0.0f, 1.0f)
            : aces_tonemap(color);
        const vec3 srgb = (integ.kind == vortex::gpu::GpuIntegratorKind::DebugNormal ||
                           integ.kind == vortex::gpu::GpuIntegratorKind::DebugHeatmap)
            ? mapped
            : pow(mapped, 1.0f / 2.2f);
        const unsigned int packed =
            to_byte(srgb.x) |
            (to_byte(srgb.y) << 8U) |
            (to_byte(srgb.z) << 16U) |
            (255U << 24U);
        reinterpret_cast<unsigned int*>(params.output_rgba8)[pixel_idx] = packed;
    }
}

extern "C" __global__ void __miss__ms() {
    optixSetPayload_0(0U);
}

extern "C" __global__ void __miss__shadow() {
    optixSetPayload_0(0U);
}

extern "C" __global__ void __closesthit__ch() {
    using namespace vortex::gpu;
    const std::uint32_t inst_idx = optixGetInstanceId();
    const std::uint32_t prim_idx = optixGetPrimitiveIndex();

    const auto* instances = reinterpret_cast<const GpuRenderInstance*>(params.scene.instances);
    const auto* meshes = reinterpret_cast<const GpuGeometryMesh*>(params.scene.meshes);
    const GpuRenderInstance& inst = instances[inst_idx];
    const GpuGeometryMesh& mesh = meshes[inst.mesh_index];

    const auto* indices = reinterpret_cast<const std::uint32_t*>(mesh.indices_ptr);
    const std::uint32_t i0 = indices[prim_idx * 3U + 0U];
    const std::uint32_t i1 = indices[prim_idx * 3U + 1U];
    const std::uint32_t i2 = indices[prim_idx * 3U + 2U];

    const vec3 p0 = load_vec3(mesh.positions_ptr, i0);
    const vec3 p1 = load_vec3(mesh.positions_ptr, i1);
    const vec3 p2 = load_vec3(mesh.positions_ptr, i2);

    const float2 bary = optixGetTriangleBarycentrics();
    const float w = 1.0f - bary.x - bary.y;

    const vec3 local_pos = p0 * w + p1 * bary.x + p2 * bary.y;
    vec3 local_normal(0.0f, 1.0f, 0.0f);
    if (mesh.normals_ptr != 0ULL && mesh.normal_count == mesh.vertex_count) {
        const vec3 n0 = load_vec3(mesh.normals_ptr, i0);
        const vec3 n1 = load_vec3(mesh.normals_ptr, i1);
        const vec3 n2 = load_vec3(mesh.normals_ptr, i2);
        local_normal = normalize(n0 * w + n1 * bary.x + n2 * bary.y);
    } else {
        local_normal = normalize(cross(p1 - p0, p2 - p0));
    }

    const float3 world_pos_f3 = optixTransformPointFromObjectToWorldSpace(to_float3(local_pos));
    const vec3 world_normal = normalize(from_float3(optixTransformNormalFromObjectToWorldSpace(to_float3(local_normal))));

    optixSetPayload_0(1U);
    optixSetPayload_1(__float_as_uint(world_pos_f3.x));
    optixSetPayload_2(__float_as_uint(world_pos_f3.y));
    optixSetPayload_3(__float_as_uint(world_pos_f3.z));
    optixSetPayload_4(__float_as_uint(world_normal.x));
    optixSetPayload_5(__float_as_uint(world_normal.y));
    optixSetPayload_6(__float_as_uint(world_normal.z));
    optixSetPayload_7(inst_idx);
    optixSetPayload_8(prim_idx);
    optixSetPayload_9(__float_as_uint(bary.x));
    optixSetPayload_10(__float_as_uint(bary.y));
}
