#include <vortex/postprocess.hpp>

#include <cmath>

namespace vortex::device {
namespace {

__device__ __forceinline__ float clampf(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

__device__ __forceinline__ float agx_contrast_approx(float x) {
    const float x2 = x * x;
    const float x4 = x2 * x2;
    return 15.5f * x4 * x2 - 40.14f * x4 * x + 31.96f * x4 - 6.868f * x2 * x + 0.4298f * x2 + 0.1191f * x - 0.00232f;
}

__device__ __forceinline__ float3 aces_tonemap(float3 x) {
    const float cx = fmaxf(x.x, 0.0f);
    const float cy = fmaxf(x.y, 0.0f);
    const float cz = fmaxf(x.z, 0.0f);
    float vx = 0.84247906f * cx + 0.07843360f * cy + 0.07922375f * cz;
    float vy = 0.04232824f * cx + 0.87846864f * cy + 0.07916613f * cz;
    float vz = 0.04237565f * cx + 0.07843360f * cy + 0.87914297f * cz;
    vx = clampf((log2f(fmaxf(vx, 1.0e-10f)) + 12.47393f) / 16.5f, 0.0f, 1.0f);
    vy = clampf((log2f(fmaxf(vy, 1.0e-10f)) + 12.47393f) / 16.5f, 0.0f, 1.0f);
    vz = clampf((log2f(fmaxf(vz, 1.0e-10f)) + 12.47393f) / 16.5f, 0.0f, 1.0f);
    vx = agx_contrast_approx(vx);
    vy = agx_contrast_approx(vy);
    vz = agx_contrast_approx(vz);
    const float ox = clampf( 1.19687901f * vx - 0.09802088f * vy - 0.09902974f * vz, 0.0f, 1.0f);
    const float oy = clampf(-0.05289685f * vx + 1.15190313f * vy - 0.09896118f * vz, 0.0f, 1.0f);
    const float oz = clampf(-0.05297164f * vx - 0.09804345f * vy + 1.15107367f * vz, 0.0f, 1.0f);
    const float luma_srgb = 0.2126f * ox + 0.7152f * oy + 0.0722f * oz;
    const float sx = clampf(luma_srgb + (ox - luma_srgb) * 1.14f, 0.0f, 1.0f);
    const float sy = clampf(luma_srgb + (oy - luma_srgb) * 1.14f, 0.0f, 1.0f);
    const float sz = clampf(luma_srgb + (oz - luma_srgb) * 1.14f, 0.0f, 1.0f);
    return make_float3(powf(sx, 2.65f), powf(sy, 2.65f), powf(sz, 2.65f));
}

__device__ __forceinline__ std::uint32_t to_byte(float v) {
    return static_cast<std::uint32_t>(fminf(fmaxf(v * 255.0f + 0.5f, 0.0f), 255.0f));
}

__device__ __forceinline__ float catmull_rom_weight(float x) {
    const float ax = fabsf(x);
    if (ax < 1.0f) {
        return (1.5f * ax - 2.5f) * ax * ax + 1.0f;
    }
    if (ax < 2.0f) {
        return ((-0.5f * ax + 2.5f) * ax - 4.0f) * ax + 2.0f;
    }
    return 0.0f;
}

__device__ __forceinline__ float quantize_scalar(float v, std::uint32_t precision) {
    if (precision == 0U || v == 0.0f) {
        return v;
    }
    if (precision == 1U) {
        std::uint32_t bits = __float_as_uint(v);
        bits = (bits + 0x00008000U) & 0xFFFF0000U;
        return __uint_as_float(bits);
    }
    if (precision == 2U) {
        std::uint32_t bits = __float_as_uint(v);
        bits = (bits + 0x00080000U) & 0xFFF00000U;
        return __uint_as_float(bits);
    }
    if (precision == 4U) {
        // NVFP4-style micro-block E2M1 quantization simulation
        std::uint32_t bits = __float_as_uint(v);
        bits = (bits + 0x00200000U) & 0xFFC00000U;
        return __uint_as_float(bits);
    }
    return floorf(clampf(v, 0.0f, 16.0f) * 16.0f + 0.5f) / 16.0f;
}

__device__ __forceinline__ float3 sample_bilinear_float4_rgb(
    const float4* buf,
    float fx,
    float fy,
    std::uint32_t w,
    std::uint32_t h) {
    const float cx = clampf(fx, 0.0f, static_cast<float>(w - 1U));
    const float cy = clampf(fy, 0.0f, static_cast<float>(h - 1U));
    const int x0 = static_cast<int>(floorf(cx));
    const int y0 = static_cast<int>(floorf(cy));
    const int x1 = min(x0 + 1, static_cast<int>(w) - 1);
    const int y1 = min(y0 + 1, static_cast<int>(h) - 1);
    const float tx = cx - static_cast<float>(x0);
    const float ty = cy - static_cast<float>(y0);

    const float4 c00 = buf[y0 * static_cast<int>(w) + x0];
    const float4 c10 = buf[y0 * static_cast<int>(w) + x1];
    const float4 c01 = buf[y1 * static_cast<int>(w) + x0];
    const float4 c11 = buf[y1 * static_cast<int>(w) + x1];

    const float3 top = make_float3(
        c00.x + (c10.x - c00.x) * tx,
        c00.y + (c10.y - c00.y) * tx,
        c00.z + (c10.z - c00.z) * tx);
    const float3 bot = make_float3(
        c01.x + (c11.x - c01.x) * tx,
        c01.y + (c11.y - c01.y) * tx,
        c01.z + (c11.z - c01.z) * tx);
    return make_float3(
        top.x + (bot.x - top.x) * ty,
        top.y + (bot.y - top.y) * ty,
        top.z + (bot.z - top.z) * ty);
}

__device__ __forceinline__ float preset_sharpness(std::uint32_t preset) {
    switch (preset) {
    case 1U: return 0.15f; // A
    case 2U: return 0.25f; // B
    case 3U: return 0.35f; // C
    case 4U: return 0.20f; // D
    case 5U: return 0.30f; // E
    case 6U: return 0.40f; // F
    case 7U: return 0.45f; // J
    case 8U: return 0.50f; // K
    case 9U: return 0.55f; // L
    case 10U: return 0.60f; // M
    case 11U: return 0.65f; // TransformerGen2
    default: return 0.25f;
    }
}

__device__ __forceinline__ std::uint32_t hash_u32(std::uint32_t x) {
    x ^= x >> 16U;
    x *= 0x7FEB352DU;
    x ^= x >> 15U;
    x *= 0x846CA68BU;
    x ^= x >> 16U;
    return x;
}

__device__ __forceinline__ float3 sample_gaussian_noise_3ch(
    std::uint32_t x,
    std::uint32_t y,
    std::uint32_t frame) {
    const std::uint32_t seed = hash_u32(x * 1973U ^ y * 9277U ^ frame * 26699U ^ 0x9E3779B9U);
    auto u01 = [](std::uint32_t h) {
        return fmaxf(static_cast<float>(h & 0x00FFFFFFU) / static_cast<float>(0x01000000U), 1.0e-5f);
    };
    const float u1 = u01(hash_u32(seed ^ 0xA511E9B3U));
    const float u2 = u01(hash_u32(seed ^ 0x63D83595U));
    const float u3 = u01(hash_u32(seed ^ 0x1B873593U));
    const float u4 = u01(hash_u32(seed ^ 0x85EBCA6BU));
    const float r1 = sqrtf(-2.0f * logf(u1));
    const float r2 = sqrtf(-2.0f * logf(u3));
    constexpr float kTwoPi = 6.2831853f;
    return make_float3(
        clampf(r1 * cosf(kTwoPi * u2), -2.5f, 2.5f),
        clampf(r1 * sinf(kTwoPi * u2), -2.5f, 2.5f),
        clampf(r2 * cosf(kTwoPi * u4), -2.5f, 2.5f));
}

__device__ __forceinline__ float3 compute_dlss5_tone_residual(
    const float3& base,
    const std::uint32_t style,
    const float tone_intensity) {
    if (tone_intensity <= 1.0e-5f) {
        return make_float3(0.0f, 0.0f, 0.0f);
    }
    const float lum = 0.2126f * base.x + 0.7152f * base.y + 0.0722f * base.z;
    float3 target = base;
    if (style == 1U) {
        // Cinema: warm highlights, cool deep shadows, gentle S-curve contrast
        const float hi_w = clampf(lum * 0.8f, 0.0f, 1.0f);
        const float lo_w = 1.0f - hi_w;
        target = make_float3(
            base.x * (0.94f * lo_w + 1.10f * hi_w),
            base.y * (0.97f * lo_w + 1.02f * hi_w),
            base.z * (1.08f * lo_w + 0.92f * hi_w));
    } else if (style == 2U) {
        // Natural: subtle saturation & vibrancy boost preserving luminance
        target = make_float3(
            lum + (base.x - lum) * 1.22f,
            lum + (base.y - lum) * 1.22f,
            lum + (base.z - lum) * 1.22f);
    } else {
        // Default: faithful subtle contrast lift
        const float contrast = 1.0f + 0.08f * clampf(lum, 0.0f, 1.0f);
        target = make_float3(base.x * contrast, base.y * contrast, base.z * contrast);
    }
    return make_float3(
        (target.x - base.x) * tone_intensity,
        (target.y - base.y) * tone_intensity,
        (target.z - base.z) * tone_intensity);
}

__global__ void dlss_reconstruct_hdr_kernel(
    const float4* __restrict__ curr_hdr,
    const float4* __restrict__ prev_history_hdr,
    const float4* __restrict__ diffuse_albedo,
    const float4* __restrict__ specular_albedo,
    const float4* __restrict__ normal_roughness,
    const float* __restrict__ specular_hit_dist,
    const float2* __restrict__ motion_vectors,
    const std::uint32_t* __restrict__ object_ids,
    float4* __restrict__ display_hdr_output,
    const DlssPostParams p) {
    const std::uint32_t dx = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= p.display_width || dy >= p.display_height) {
        return;
    }

    const float scale_x = static_cast<float>(p.render_width) / static_cast<float>(p.display_width);
    const float scale_y = static_cast<float>(p.render_height) / static_cast<float>(p.display_height);

    const float rx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f - p.jitter_x;
    const float ry = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f - p.jitter_y;

    const int ix = static_cast<int>(floorf(rx));
    const int iy = static_cast<int>(floorf(ry));
    const float fx = rx - static_cast<float>(ix);
    const float fy = ry - static_cast<float>(iy);

    const int cx = min(max(static_cast<int>(lroundf(rx)), 0), static_cast<int>(p.render_width) - 1);
    const int cy = min(max(static_cast<int>(lroundf(ry)), 0), static_cast<int>(p.render_height) - 1);
    const int center_idx = cy * static_cast<int>(p.render_width) + cx;

    const float4 center_nrm_rough = (normal_roughness != nullptr)
        ? normal_roughness[center_idx]
        : make_float4(0.0f, 0.0f, 1.0f, 0.5f);
    const float center_hit = (specular_hit_dist != nullptr) ? specular_hit_dist[center_idx] : 0.0f;
    const std::uint32_t center_obj = (object_ids != nullptr) ? object_ids[center_idx] : 0U;

    float3 sum_rgb = make_float3(0.0f, 0.0f, 0.0f);
    float sum_w = 0.0f;
    float3 nmin = make_float3(1e9f, 1e9f, 1e9f);
    float3 nmax = make_float3(-1e9f, -1e9f, -1e9f);

    for (int oy = -1; oy <= 2; ++oy) {
        const float wy = catmull_rom_weight(static_cast<float>(oy) - fy);
        const int sy = min(max(iy + oy, 0), static_cast<int>(p.render_height) - 1);
        for (int ox = -1; ox <= 2; ++ox) {
            const float wx = catmull_rom_weight(static_cast<float>(ox) - fx);
            const int sx = min(max(ix + ox, 0), static_cast<int>(p.render_width) - 1);
            const int sidx = sy * static_cast<int>(p.render_width) + sx;
            const float4 c4 = curr_hdr[sidx];
            const float3 c3 = make_float3(fmaxf(c4.x, 0.0f), fmaxf(c4.y, 0.0f), fmaxf(c4.z, 0.0f));

            if (ox >= 0 && ox <= 1 && oy >= 0 && oy <= 1) {
                nmin = make_float3(fminf(nmin.x, c3.x), fminf(nmin.y, c3.y), fminf(nmin.z, c3.z));
                nmax = make_float3(fmaxf(nmax.x, c3.x), fmaxf(nmax.y, c3.y), fmaxf(nmax.z, c3.z));
            }

            float w = wx * wy;
            if (p.lock_geometry_edges != 0U && normal_roughness != nullptr) {
                const float4 snr = normal_roughness[sidx];
                const float ndot = fmaxf(
                    snr.x * center_nrm_rough.x + snr.y * center_nrm_rough.y + snr.z * center_nrm_rough.z,
                    0.0f);
                const float edge_w = powf(ndot, 4.0f);
                float depth_w = 1.0f;
                if (specular_hit_dist != nullptr) {
                    const float dh = fabsf(specular_hit_dist[sidx] - center_hit);
                    depth_w = expf(-dh * 0.5f);
                }
                float sem_w = 1.0f;
                if (p.use_object_id_semantics != 0U && object_ids != nullptr && object_ids[sidx] != center_obj) {
                    sem_w = 1.0f - clampf(p.semantic_preservation, 0.0f, 0.98f);
                }
                w *= (0.25f + 0.75f * edge_w * depth_w) * sem_w;
            }

            sum_rgb.x += c3.x * w;
            sum_rgb.y += c3.y * w;
            sum_rgb.z += c3.z * w;
            sum_w += w;
        }
    }

    float3 upscaled = (fabsf(sum_w) > 1.0e-5f)
        ? make_float3(sum_rgb.x / sum_w, sum_rgb.y / sum_w, sum_rgb.z / sum_w)
        : make_float3(curr_hdr[center_idx].x, curr_hdr[center_idx].y, curr_hdr[center_idx].z);
    upscaled = make_float3(
        clampf(upscaled.x, nmin.x * 0.85f, nmax.x * 1.15f + 1e-4f),
        clampf(upscaled.y, nmin.y * 0.85f, nmax.y * 1.15f + 1e-4f),
        clampf(upscaled.z, nmin.z * 0.85f, nmax.z * 1.15f + 1e-4f));

    // Material-guided detail sharpening + DLSS 5 3D-Guided Neural micro-detail & contact shadow synthesis
    const float sharp = preset_sharpness(p.model_preset) * clampf(p.neural_strength, 0.0f, 2.0f);
    if (p.mode >= 2U && (sharp > 0.0f || p.mode == 4U)) {
        const float3 c_left = make_float3(
            curr_hdr[cy * static_cast<int>(p.render_width) + max(cx - 1, 0)].x,
            curr_hdr[cy * static_cast<int>(p.render_width) + max(cx - 1, 0)].y,
            curr_hdr[cy * static_cast<int>(p.render_width) + max(cx - 1, 0)].z);
        const float3 c_right = make_float3(
            curr_hdr[cy * static_cast<int>(p.render_width) + min(cx + 1, static_cast<int>(p.render_width) - 1)].x,
            curr_hdr[cy * static_cast<int>(p.render_width) + min(cx + 1, static_cast<int>(p.render_width) - 1)].y,
            curr_hdr[cy * static_cast<int>(p.render_width) + min(cx + 1, static_cast<int>(p.render_width) - 1)].z);
        const float3 c_up = make_float3(
            curr_hdr[max(cy - 1, 0) * static_cast<int>(p.render_width) + cx].x,
            curr_hdr[max(cy - 1, 0) * static_cast<int>(p.render_width) + cx].y,
            curr_hdr[max(cy - 1, 0) * static_cast<int>(p.render_width) + cx].z);
        const float3 c_down = make_float3(
            curr_hdr[min(cy + 1, static_cast<int>(p.render_height) - 1) * static_cast<int>(p.render_width) + cx].x,
            curr_hdr[min(cy + 1, static_cast<int>(p.render_height) - 1) * static_cast<int>(p.render_width) + cx].y,
            curr_hdr[min(cy + 1, static_cast<int>(p.render_height) - 1) * static_cast<int>(p.render_width) + cx].z);
        const float3 avg4 = make_float3(
            0.25f * (c_left.x + c_right.x + c_up.x + c_down.x),
            0.25f * (c_left.y + c_right.y + c_up.y + c_down.y),
            0.25f * (c_left.z + c_right.z + c_up.z + c_down.z));
        float3 detail = make_float3(upscaled.x - avg4.x, upscaled.y - avg4.y, upscaled.z - avg4.z);
        if (p.feed_material_buffers != 0U && diffuse_albedo != nullptr && specular_albedo != nullptr) {
            const float4 da = diffuse_albedo[center_idx];
            const float4 sa = specular_albedo[center_idx];
            const float mat_lum = clampf(
                0.2126f * (da.x + sa.x) + 0.7152f * (da.y + sa.y) + 0.0722f * (da.z + sa.z),
                0.25f, 1.5f);
            detail = make_float3(detail.x * mat_lum, detail.y * mat_lum, detail.z * mat_lum);
        }

        float gain = sharp;
        if (p.mode == 4U) {
            // DLSS 5: 3D-Guided Photorealistic Residual + Two-Level Masking
            // 1. Compute Engine-Level + Semantic AI Spatial Mask in [0, 1]
            float ai_mask = 1.0f;
            if (p.bypass_object_ids != nullptr && p.bypass_object_count > 0U && object_ids != nullptr) {
                for (std::uint32_t bi = 0; bi < p.bypass_object_count; ++bi) {
                    if (p.bypass_object_ids[bi] == center_obj) {
                        ai_mask = 0.0f;
                        break;
                    }
                }
            }
            if (ai_mask > 0.0f && p.engine_mask_tex != 0ULL) {
                const float mu = (static_cast<float>(dx) + 0.5f) / static_cast<float>(p.display_width);
                const float mv = (static_cast<float>(dy) + 0.5f) / static_cast<float>(p.display_height);
                const float4 mval = tex2D<float4>(static_cast<cudaTextureObject_t>(p.engine_mask_tex), mu, mv);
                ai_mask *= clampf(mval.x, 0.0f, 1.0f);
            }
            if (ai_mask > 0.0f && p.enable_semantic_ai_mask != 0U) {
                // Protect razor-sharp 1px UI/text-like high-contrast features
                const float l_up = 0.2126f * upscaled.x + 0.7152f * upscaled.y + 0.0722f * upscaled.z;
                const float l_avg = 0.2126f * avg4.x + 0.7152f * avg4.y + 0.0722f * avg4.z;
                const float edge_spike = clampf(fabsf(l_up - l_avg) * 2.5f, 0.0f, 1.0f);
                ai_mask *= (1.0f - edge_spike * 0.75f * clampf(p.automask_weight, 0.0f, 1.0f));
            }

            if (ai_mask > 1.0e-4f) {
                const float freedom = 1.0f - 0.80f * clampf(p.artistic_intent_lock, 0.0f, 1.0f);
                const float struct_w = clampf(p.structure_intensity, 0.0f, 2.0f);

                // Skin-tone heuristic protection (skin conditioning scalar)
                const float is_skin_like = (upscaled.x > upscaled.y && upscaled.y > upscaled.z &&
                    (upscaled.x - upscaled.z) > 0.05f && center_nrm_rough.w > 0.25f) ? 1.0f : 0.0f;
                const float skin_mod = 1.0f - is_skin_like * (1.0f - clampf(p.skin_intensity, 0.0f, 1.0f)) * 0.7f;

                // 2. High-Frequency Structure Residual: micro-detail + albedo-normal texture beautification + surface-gated 3-ch Gaussian noise + contact shadow AO
                const float is_surface = (center_hit < 500.0f && center_nrm_rough.w < 0.98f) ? 1.0f : 0.0f;
                const float3 gnoise = sample_gaussian_noise_3ch(dx, dy, p.frame_index);
                const float noise_amp = p.noise_injection_strength * 0.018f * struct_w * skin_mod * freedom * is_surface;

                float3 tex_beauty_res = make_float3(0.0f, 0.0f, 0.0f);
                if (p.feed_material_buffers != 0U && diffuse_albedo != nullptr && is_surface > 0.5f) {
                    const float4 alb_c = diffuse_albedo[center_idx];
                    const float4 alb_l = diffuse_albedo[cy * static_cast<int>(p.render_width) + max(cx - 1, 0)];
                    const float4 alb_r = diffuse_albedo[cy * static_cast<int>(p.render_width) + min(cx + 1, static_cast<int>(p.render_width) - 1)];
                    const float4 alb_u = diffuse_albedo[max(cy - 1, 0) * static_cast<int>(p.render_width) + cx];
                    const float4 alb_d = diffuse_albedo[min(cy + 1, static_cast<int>(p.render_height) - 1) * static_cast<int>(p.render_width) + cx];
                    const float3 alb_avg = make_float3(
                        0.25f * (alb_l.x + alb_r.x + alb_u.x + alb_d.x),
                        0.25f * (alb_l.y + alb_r.y + alb_u.y + alb_d.y),
                        0.25f * (alb_l.z + alb_r.z + alb_u.z + alb_d.z));
                    // Local albedo micro-detail + chroma richness lift when AI has creative freedom
                    const float beauty_gain = p.micro_detail_synthesis * struct_w * freedom * 0.65f * skin_mod;
                    const float3 alb_hi = make_float3(alb_c.x - alb_avg.x, alb_c.y - alb_avg.y, alb_c.z - alb_avg.z);
                    const float upscaled_lum = 0.2126f * upscaled.x + 0.7152f * upscaled.y + 0.0722f * upscaled.z;
                    tex_beauty_res = make_float3(
                        alb_hi.x * (0.35f + upscaled_lum) * beauty_gain,
                        alb_hi.y * (0.35f + upscaled_lum) * beauty_gain,
                        alb_hi.z * (0.35f + upscaled_lum) * beauty_gain);
                }

                const float3 micro_res = make_float3(
                    detail.x * (gain + p.micro_detail_synthesis * struct_w * skin_mod * freedom) + tex_beauty_res.x + gnoise.x * noise_amp,
                    detail.y * (gain + p.micro_detail_synthesis * struct_w * skin_mod * freedom) + tex_beauty_res.y + gnoise.y * noise_amp,
                    detail.z * (gain + p.micro_detail_synthesis * struct_w * skin_mod * freedom) + tex_beauty_res.z + gnoise.z * noise_amp);

                float3 shadow_res = make_float3(0.0f, 0.0f, 0.0f);
                if (p.contact_shadow_boost > 0.0f && specular_hit_dist != nullptr) {
                    const float h_l = specular_hit_dist[cy * static_cast<int>(p.render_width) + max(cx - 1, 0)];
                    const float h_r = specular_hit_dist[cy * static_cast<int>(p.render_width) + min(cx + 1, static_cast<int>(p.render_width) - 1)];
                    const float h_u = specular_hit_dist[max(cy - 1, 0) * static_cast<int>(p.render_width) + cx];
                    const float h_d = specular_hit_dist[min(cy + 1, static_cast<int>(p.render_height) - 1) * static_cast<int>(p.render_width) + cx];
                    const float max_neighbor = fmaxf(fmaxf(h_l, h_r), fmaxf(h_u, h_d));
                    const float min_neighbor = fminf(fminf(h_l, h_r), fminf(h_u, h_d));
                    const float gap = clampf((max_neighbor - min_neighbor) * 0.25f, 0.0f, 1.0f);
                    const float atten = -p.contact_shadow_boost * struct_w * 0.25f * gap * freedom;
                    shadow_res = make_float3(upscaled.x * atten, upscaled.y * atten, upscaled.z * atten);
                }

                // 3. Low-Frequency Tone Residual (strictly 0 when tone_intensity == 0)
                const float3 tone_res = compute_dlss5_tone_residual(upscaled, p.dlss5_style, p.tone_intensity);

                const float3 total_residual = make_float3(
                    (micro_res.x + shadow_res.x + tone_res.x) * ai_mask,
                    (micro_res.y + shadow_res.y + tone_res.y) * ai_mask,
                    (micro_res.z + shadow_res.z + tone_res.z) * ai_mask);

                upscaled = make_float3(
                    fmaxf(upscaled.x + total_residual.x, 0.0f),
                    fmaxf(upscaled.y + total_residual.y, 0.0f),
                    fmaxf(upscaled.z + total_residual.z, 0.0f));
            }
        } else {
            upscaled = make_float3(
                fmaxf(upscaled.x + detail.x * gain, 0.0f),
                fmaxf(upscaled.y + detail.y * gain, 0.0f),
                fmaxf(upscaled.z + detail.z * gain, 0.0f));
        }
    }

    // Temporal accumulation with motion-vector reprojection and AABB clamping
    float3 result = upscaled;
    if (p.temporal_consistency != 0U && p.has_history != 0U && prev_history_hdr != nullptr) {
        float mv_x = 0.0f;
        float mv_y = 0.0f;
        if (motion_vectors != nullptr) {
            const float2 mv = motion_vectors[center_idx];
            mv_x = mv.x / fmaxf(scale_x, 1.0e-4f);
            mv_y = mv.y / fmaxf(scale_y, 1.0e-4f);
        }
        const float prev_x = static_cast<float>(dx) + mv_x;
        const float prev_y = static_cast<float>(dy) + mv_y;
        if (prev_x >= 0.0f && prev_x < static_cast<float>(p.display_width) &&
            prev_y >= 0.0f && prev_y < static_cast<float>(p.display_height)) {
            float3 hist = sample_bilinear_float4_rgb(
                prev_history_hdr, prev_x, prev_y, p.display_width, p.display_height);
            const float color_diff =
                fabsf(hist.x - upscaled.x) + fabsf(hist.y - upscaled.y) + fabsf(hist.z - upscaled.z);
            hist = make_float3(
                clampf(hist.x, nmin.x, nmax.x),
                clampf(hist.y, nmin.y, nmax.y),
                clampf(hist.z, nmin.z, nmax.z));
            const float mv_mag = sqrtf(mv_x * mv_x + mv_y * mv_y);
            const float hist_weight = clampf(0.85f * expf(-mv_mag * 0.03f) * expf(-color_diff * 0.8f), 0.0f, 0.88f);
            result = make_float3(
                hist.x * hist_weight + upscaled.x * (1.0f - hist_weight),
                hist.y * hist_weight + upscaled.y * (1.0f - hist_weight),
                hist.z * hist_weight + upscaled.z * (1.0f - hist_weight));
        }
    }

    // Exposure + precision simulation
    float exposure = p.pre_exposure;
    if (p.auto_exposure != 0U && p.avg_luminance > 1.0e-4f) {
        exposure *= clampf(0.18f / p.avg_luminance, 0.5f, 2.0f);
    }
    result = make_float3(
        quantize_scalar(result.x * exposure, p.precision),
        quantize_scalar(result.y * exposure, p.precision),
        quantize_scalar(result.z * exposure, p.precision));

    display_hdr_output[dy * p.display_width + dx] = make_float4(result.x, result.y, result.z, 1.0f);
}

__global__ void dlss_mfg_interpolate_hdr_kernel(
    const float4* __restrict__ prev_display_hdr,
    const float4* __restrict__ curr_display_hdr,
    const float2* __restrict__ motion_vectors,
    const std::uint32_t render_w,
    const std::uint32_t render_h,
    const std::uint32_t display_w,
    const std::uint32_t display_h,
    const float interp_t,
    const bool enable_optical_flow,
    float4* __restrict__ output_hdr) {
    const std::uint32_t dx = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= display_w || dy >= display_h) {
        return;
    }

    const float scale_x = static_cast<float>(render_w) / static_cast<float>(display_w);
    const float scale_y = static_cast<float>(render_h) / static_cast<float>(display_h);
    const int rx = min(max(static_cast<int>(lroundf(static_cast<float>(dx) * scale_x)), 0), static_cast<int>(render_w) - 1);
    const int ry = min(max(static_cast<int>(lroundf(static_cast<float>(dy) * scale_y)), 0), static_cast<int>(render_h) - 1);

    float mv_x = 0.0f;
    float mv_y = 0.0f;
    if (enable_optical_flow && motion_vectors != nullptr) {
        const float2 mv = motion_vectors[ry * static_cast<int>(render_w) + rx];
        mv_x = mv.x / fmaxf(scale_x, 1.0e-4f);
        mv_y = mv.y / fmaxf(scale_y, 1.0e-4f);
    }

    // Bidirectional motion-compensated frame synthesis at phase t in [0, 1]
    // mv = prev_pixel - curr_pixel, so a point at dx at time t was at dx + mv*t in prev and dx - mv*(1-t) in curr
    const float prev_x = static_cast<float>(dx) + mv_x * interp_t;
    const float prev_y = static_cast<float>(dy) + mv_y * interp_t;
    const float curr_x = static_cast<float>(dx) - mv_x * (1.0f - interp_t);
    const float curr_y = static_cast<float>(dy) - mv_y * (1.0f - interp_t);

    const float3 p_rgb = sample_bilinear_float4_rgb(prev_display_hdr, prev_x, prev_y, display_w, display_h);
    const float3 c_rgb = sample_bilinear_float4_rgb(curr_display_hdr, curr_x, curr_y, display_w, display_h);

    // Disocclusion guard: if prev and curr diverge strongly at silhouette boundaries, favor curr
    const float diff = fabsf(p_rgb.x - c_rgb.x) + fabsf(p_rgb.y - c_rgb.y) + fabsf(p_rgb.z - c_rgb.z);
    const float disocc = expf(-diff * 2.5f);
    const float w_prev = (1.0f - interp_t) * disocc;
    const float w_curr = 1.0f - w_prev;

    const float3 blended = make_float3(
        p_rgb.x * w_prev + c_rgb.x * w_curr,
        p_rgb.y * w_prev + c_rgb.y * w_curr,
        p_rgb.z * w_prev + c_rgb.z * w_curr);
    output_hdr[dy * display_w + dx] = make_float4(blended.x, blended.y, blended.z, 1.0f);
}

__global__ void ai_gen_postprocess_hdr_kernel(
    const float4* __restrict__ display_hdr_in,
    const float4* __restrict__ diffuse_albedo,
    const float4* __restrict__ normal_roughness,
    const float* __restrict__ specular_hit_dist,
    float4* __restrict__ display_hdr_out,
    const AiGenPostParams p) {
    const std::uint32_t dx = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t dy = blockIdx.y * blockDim.y + threadIdx.y;
    if (dx >= p.display_width || dy >= p.display_height) {
        return;
    }

    const float scale_x = static_cast<float>(p.render_width) / static_cast<float>(p.display_width);
    const float scale_y = static_cast<float>(p.render_height) / static_cast<float>(p.display_height);
    const int rx = min(max(static_cast<int>(lroundf(static_cast<float>(dx) * scale_x)), 0), static_cast<int>(p.render_width) - 1);
    const int ry = min(max(static_cast<int>(lroundf(static_cast<float>(dy) * scale_y)), 0), static_cast<int>(p.render_height) - 1);
    const int ridx = ry * static_cast<int>(p.render_width) + rx;

    const float4 base4 = display_hdr_in[dy * p.display_width + dx];
    float3 col = make_float3(fmaxf(base4.x, 0.0f), fmaxf(base4.y, 0.0f), fmaxf(base4.z, 0.0f));

    // Edge-preserving bilateral filter conditioned on 3D Normal + Depth (ControlNet3D / StyleTransfer)
    const float4 center_nr = (normal_roughness != nullptr) ? normal_roughness[ridx] : make_float4(0, 0, 1, 0.5f);
    const float center_d = (specular_hit_dist != nullptr) ? specular_hit_dist[ridx] : 1.0f;

    float3 smooth = make_float3(0.0f, 0.0f, 0.0f);
    float sw = 0.0f;
    for (int oy = -1; oy <= 1; ++oy) {
        const int ny = min(max(static_cast<int>(dy) + oy, 0), static_cast<int>(p.display_height) - 1);
        const int nry = min(max(static_cast<int>(lroundf(static_cast<float>(ny) * scale_y)), 0), static_cast<int>(p.render_height) - 1);
        for (int ox = -1; ox <= 1; ++ox) {
            const int nx = min(max(static_cast<int>(dx) + ox, 0), static_cast<int>(p.display_width) - 1);
            const int nrx = min(max(static_cast<int>(lroundf(static_cast<float>(nx) * scale_x)), 0), static_cast<int>(p.render_width) - 1);
            const int nridx = nry * static_cast<int>(p.render_width) + nrx;

            float w = 1.0f;
            if (normal_roughness != nullptr) {
                const float4 snr = normal_roughness[nridx];
                const float nd = fmaxf(snr.x * center_nr.x + snr.y * center_nr.y + snr.z * center_nr.z, 0.0f);
                w *= powf(nd, 1.0f + 6.0f * p.normal_control_weight);
            }
            if (specular_hit_dist != nullptr) {
                const float dd = fabsf(specular_hit_dist[nridx] - center_d);
                w *= expf(-dd * (0.2f + 2.0f * p.depth_control_weight));
            }
            const float4 nc = display_hdr_in[ny * p.display_width + nx];
            smooth.x += fmaxf(nc.x, 0.0f) * w;
            smooth.y += fmaxf(nc.y, 0.0f) * w;
            smooth.z += fmaxf(nc.z, 0.0f) * w;
            sw += w;
        }
    }
    if (sw > 1.0e-5f) {
        smooth = make_float3(smooth.x / sw, smooth.y / sw, smooth.z / sw);
    } else {
        smooth = col;
    }

    const float strength = clampf(p.denoise_strength, 0.0f, 1.0f);
    if (p.mode == 2U) {
        // StyleTransfer: stylized painterly smoothing + tint + contrast + cel-stepped luminance
        const float lum = 0.2126f * smooth.x + 0.7152f * smooth.y + 0.0722f * smooth.z;
        const float quantized_lum = floorf(lum * 8.0f + 0.5f) / 8.0f;
        const float lum_scale = (lum > 1.0e-4f) ? (quantized_lum / lum) : 1.0f;
        float3 styled = make_float3(
            powf(fmaxf(smooth.x * lum_scale * p.style_tint_r, 0.0f), p.style_contrast),
            powf(fmaxf(smooth.y * lum_scale * p.style_tint_g, 0.0f), p.style_contrast),
            powf(fmaxf(smooth.z * lum_scale * p.style_tint_b, 0.0f), p.style_contrast));
        col = make_float3(
            col.x * (1.0f - strength) + styled.x * strength,
            col.y * (1.0f - strength) + styled.y * strength,
            col.z * (1.0f - strength) + styled.z * strength);
    } else {
        // ControlNet3D (1) / NeuralUpscaleRepaint (3): structure-guided contrast & albedo-locked detail boost
        const float3 detail = make_float3(col.x - smooth.x, col.y - smooth.y, col.z - smooth.z);
        const float cfg_boost = clampf(p.guidance_scale * 0.12f, 0.0f, 1.5f) * strength;
        float3 repainted = make_float3(
            fmaxf((smooth.x + detail.x * (1.0f + cfg_boost)) * p.style_tint_r, 0.0f),
            fmaxf((smooth.y + detail.y * (1.0f + cfg_boost)) * p.style_tint_g, 0.0f),
            fmaxf((smooth.z + detail.z * (1.0f + cfg_boost)) * p.style_tint_b, 0.0f));
        if (diffuse_albedo != nullptr && p.albedo_control_weight > 0.0f) {
            const float4 alb = diffuse_albedo[ridx];
            const float alb_mix = 0.15f * p.albedo_control_weight * strength;
            repainted = make_float3(
                repainted.x * (1.0f - alb_mix) + repainted.x * clampf(alb.x + 0.5f, 0.5f, 1.5f) * alb_mix,
                repainted.y * (1.0f - alb_mix) + repainted.y * clampf(alb.y + 0.5f, 0.5f, 1.5f) * alb_mix,
                repainted.z * (1.0f - alb_mix) + repainted.z * clampf(alb.z + 0.5f, 0.5f, 1.5f) * alb_mix);
        }
        col = make_float3(
            powf(fmaxf(repainted.x, 0.0f), p.style_contrast),
            powf(fmaxf(repainted.y, 0.0f), p.style_contrast),
            powf(fmaxf(repainted.z, 0.0f), p.style_contrast));
    }

    display_hdr_out[dy * p.display_width + dx] = make_float4(col.x, col.y, col.z, 1.0f);
}

__device__ __forceinline__ bool draw_dlss_badge(
    std::uint32_t x,
    std::uint32_t y,
    std::uint32_t width,
    std::uint32_t height,
    std::uint32_t dlss_mode,
    float3& out_color) {
    if (width < 120U || height < 40U) {
        return false;
    }
    const std::uint32_t bx0 = 12U;
    const std::uint32_t by0 = height - 32U;
    const std::uint32_t bx1 = bx0 + 112U;
    const std::uint32_t by1 = by0 + 20U;
    if (x < bx0 || x >= bx1 || y < by0 || y >= by1) {
        return false;
    }
    if (x == bx0 || x == bx1 - 1U || y == by0 || y == by1 - 1U) {
        out_color = make_float3(0.46f, 0.72f, 0.0f);
        return true;
    }
    const std::uint32_t lx = x - bx0 - 6U;
    const std::uint32_t ly = y - by0 - 6U;
    if (ly < 7U && lx < 28U) {
        static constexpr std::uint8_t kGlyphs[4][7] = {
            {0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E}, // D
            {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F}, // L
            {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E}, // S
            {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E}, // S
        };
        const std::uint32_t ch = lx / 7U;
        const std::uint32_t cx = lx % 7U;
        if (ch < 4U && cx < 5U) {
            if ((kGlyphs[ch][ly] & (1U << (4U - cx))) != 0U) {
                out_color = make_float3(0.46f, 0.72f, 0.0f);
                return true;
            }
        }
    }
    if (ly >= 2U && ly <= 5U && x >= bx0 + 40U && x <= bx0 + 104U) {
        const std::uint32_t dot_idx = (x - (bx0 + 40U)) / 10U;
        const std::uint32_t dot_x = (x - (bx0 + 40U)) % 10U;
        if (dot_x < 5U && dot_idx < dlss_mode) {
            out_color = make_float3(0.92f, 0.96f, 0.92f);
            return true;
        }
    }
    out_color = make_float3(0.06f, 0.08f, 0.06f);
    return true;
}

__global__ void tonemap_rgba8_kernel(
    const float4* __restrict__ hdr_input,
    std::uint32_t* __restrict__ rgba8_output,
    const std::uint32_t width,
    const std::uint32_t height,
    const bool show_debug_watermark,
    const std::uint32_t dlss_mode) {
    const std::uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const std::uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }

    const std::uint32_t idx = y * width + x;
    const float4 hdr = hdr_input[idx];
    const float3 mapped = aces_tonemap(make_float3(fmaxf(hdr.x, 0.0f), fmaxf(hdr.y, 0.0f), fmaxf(hdr.z, 0.0f)));
    float3 srgb = make_float3(
        powf(mapped.x, 1.0f / 2.2f),
        powf(mapped.y, 1.0f / 2.2f),
        powf(mapped.z, 1.0f / 2.2f));

    if (show_debug_watermark) {
        float3 badge_col{};
        if (draw_dlss_badge(x, y, width, height, dlss_mode, badge_col)) {
            srgb = badge_col;
        }
    }

    rgba8_output[idx] =
        to_byte(srgb.x) |
        (to_byte(srgb.y) << 8U) |
        (to_byte(srgb.z) << 16U) |
        (255U << 24U);
}

} // namespace

void launch_dlss_reconstruct_hdr(
    const float4* curr_hdr,
    const float4* prev_history_hdr,
    const float4* diffuse_albedo,
    const float4* specular_albedo,
    const float4* normal_roughness,
    const float* specular_hit_dist,
    const float2* motion_vectors,
    const std::uint32_t* object_ids,
    float4* display_hdr_output,
    const DlssPostParams& params,
    cudaStream_t stream) {
    const dim3 block(16U, 16U, 1U);
    const dim3 grid(
        (params.display_width + block.x - 1U) / block.x,
        (params.display_height + block.y - 1U) / block.y,
        1U);
    dlss_reconstruct_hdr_kernel<<<grid, block, 0, stream>>>(
        curr_hdr,
        prev_history_hdr,
        diffuse_albedo,
        specular_albedo,
        normal_roughness,
        specular_hit_dist,
        motion_vectors,
        object_ids,
        display_hdr_output,
        params);
}

void launch_dlss_mfg_interpolate_hdr(
    const float4* prev_display_hdr,
    const float4* curr_display_hdr,
    const float2* motion_vectors,
    const std::uint32_t render_width,
    const std::uint32_t render_height,
    const std::uint32_t display_width,
    const std::uint32_t display_height,
    const float interp_t,
    const bool enable_optical_flow,
    float4* output_hdr,
    cudaStream_t stream) {
    const dim3 block(16U, 16U, 1U);
    const dim3 grid((display_width + block.x - 1U) / block.x, (display_height + block.y - 1U) / block.y, 1U);
    dlss_mfg_interpolate_hdr_kernel<<<grid, block, 0, stream>>>(
        prev_display_hdr,
        curr_display_hdr,
        motion_vectors,
        render_width,
        render_height,
        display_width,
        display_height,
        interp_t,
        enable_optical_flow,
        output_hdr);
}

void launch_ai_gen_postprocess_hdr(
    const float4* display_hdr_in,
    const float4* diffuse_albedo,
    const float4* normal_roughness,
    const float* specular_hit_dist,
    float4* display_hdr_out,
    const AiGenPostParams& params,
    cudaStream_t stream) {
    const dim3 block(16U, 16U, 1U);
    const dim3 grid(
        (params.display_width + block.x - 1U) / block.x,
        (params.display_height + block.y - 1U) / block.y,
        1U);
    ai_gen_postprocess_hdr_kernel<<<grid, block, 0, stream>>>(
        display_hdr_in,
        diffuse_albedo,
        normal_roughness,
        specular_hit_dist,
        display_hdr_out,
        params);
}

void launch_tonemap_rgba8(
    const float4* hdr_input,
    std::uint32_t* rgba8_output,
    const std::uint32_t width,
    const std::uint32_t height,
    cudaStream_t stream,
    const bool show_debug_watermark,
    const std::uint32_t dlss_mode,
    const std::uint32_t,
    const std::uint32_t) {
    const dim3 block(16U, 16U, 1U);
    const dim3 grid((width + block.x - 1U) / block.x, (height + block.y - 1U) / block.y, 1U);
    tonemap_rgba8_kernel<<<grid, block, 0, stream>>>(
        hdr_input, rgba8_output, width, height, show_debug_watermark, dlss_mode);
}

} // namespace vortex::device
