// Pure volume field sampling and phase functions.
// This module has no dependency on the path tracer, global render params, or light/shadow helpers.
#pragma once

struct VolumeLightSample {
    vec3 direction{0.0f};
    vec3 radiance{0.0f};
    float max_t{1.0e16f};
    bool cast_shadow{true};
};

__device__ __forceinline__ float volume_hg_phase(const float cos_theta, const float g) {
    const float g2 = g * g;
    const float c = clamp(cos_theta, -1.0f, 1.0f);
    const float denom = fmaxf(1.0f + g2 - 2.0f * g * c, 1.0e-4f);
    return (1.0f - g2) / (4.0f * 3.14159265358979323846f * denom * sqrtf(denom));
}

__device__ __forceinline__ vec3 volume_sample_hg(
    const vec3& forward,
    const float g,
    const float u1,
    const float u2) {
    float cos_theta = 1.0f;
    if (fabsf(g) < 1.0e-3f) {
        cos_theta = 1.0f - 2.0f * clamp(u1, 0.0f, 1.0f);
    } else {
        const float g2 = g * g;
        const float s = (1.0f - g2) / fmaxf(1.0f - g + 2.0f * g * clamp(u1, 1.0e-6f, 1.0f - 1.0e-6f), 1.0e-6f);
        cos_theta = clamp((1.0f + g2 - s * s) / (2.0f * g), -1.0f, 1.0f);
    }
    const float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
    const float phi = 6.28318530717958647692f * u2;
    const vec3 up_ref = (fabsf(forward.y) < 0.99f) ? vec3(0.0f, 1.0f, 0.0f) : vec3(1.0f, 0.0f, 0.0f);
    const vec3 t1 = normalize(cross(up_ref, forward));
    const vec3 t2 = cross(forward, t1);
    return normalize(
        t1 * (sin_theta * cosf(phi)) +
        t2 * (sin_theta * sinf(phi)) +
        forward * cos_theta);
}

__device__ __forceinline__ float volume_hash31(const int x, const int y, const int z) {
    unsigned int h = static_cast<unsigned int>(x) * 374761393U +
                     static_cast<unsigned int>(y) * 668265263U +
                     static_cast<unsigned int>(z) * 2147483647U;
    h = (h ^ (h >> 13U)) * 1274126177U;
    return static_cast<float>((h ^ (h >> 16U)) & 0x00FFFFFFU) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float volume_value_noise(const vec3& p) {
    const int ix = static_cast<int>(floorf(p.x));
    const int iy = static_cast<int>(floorf(p.y));
    const int iz = static_cast<int>(floorf(p.z));
    const float fx = p.x - static_cast<float>(ix);
    const float fy = p.y - static_cast<float>(iy);
    const float fz = p.z - static_cast<float>(iz);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float uz = fz * fz * (3.0f - 2.0f * fz);

    const float c000 = volume_hash31(ix, iy, iz);
    const float c100 = volume_hash31(ix + 1, iy, iz);
    const float c010 = volume_hash31(ix, iy + 1, iz);
    const float c110 = volume_hash31(ix + 1, iy + 1, iz);
    const float c001 = volume_hash31(ix, iy, iz + 1);
    const float c101 = volume_hash31(ix + 1, iy, iz + 1);
    const float c011 = volume_hash31(ix, iy + 1, iz + 1);
    const float c111 = volume_hash31(ix + 1, iy + 1, iz + 1);

    const float x00 = c000 + (c100 - c000) * ux;
    const float x10 = c010 + (c110 - c010) * ux;
    const float x01 = c001 + (c101 - c001) * ux;
    const float x11 = c011 + (c111 - c011) * ux;
    const float y0 = x00 + (x10 - x00) * uy;
    const float y1 = x01 + (x11 - x01) * uy;
    return y0 + (y1 - y0) * uz;
}

__device__ __forceinline__ float sample_fbm_3d(const vec3& p, const std::uint32_t octaves) {
    float sum = 0.0f;
    float amp = 0.5f;
    vec3 q = p;
    for (std::uint32_t o = 0; o < octaves; ++o) {
        sum += amp * volume_value_noise(q);
        q = q * 2.03f + vec3(13.1f, 7.7f, 5.3f);
        amp *= 0.5f;
    }
    return sum;
}

__device__ __forceinline__ vec3 kelvin_to_blackbody_device(const float kelvin) {
    const float t = clamp(kelvin, 1000.0f, 12000.0f) * 0.01f;
    float r = 1.0f, g = 1.0f, b = 1.0f;
    if (t <= 66.0f) {
        g = clamp((99.4708f * logf(t) - 161.1196f) / 255.0f, 0.0f, 1.0f);
        b = (t <= 19.0f) ? 0.0f : clamp((138.5177f * logf(t - 10.0f) - 305.0448f) / 255.0f, 0.0f, 1.0f);
    } else {
        r = clamp((329.6987f * powf(t - 60.0f, -0.1332f)) / 255.0f, 0.0f, 1.0f);
        g = clamp((288.1222f * powf(t - 60.0f, -0.0755f)) / 255.0f, 0.0f, 1.0f);
    }
    return vec3(powf(r, 2.2f), powf(g, 2.2f), powf(b, 2.2f));
}

__device__ __forceinline__ float volume_rayleigh_phase(const float cos_theta) {
    const float c = clamp(cos_theta, -1.0f, 1.0f);
    return (3.0f / (16.0f * 3.14159265358979323846f)) * (1.0f + c * c);
}

// Exact inverse CDF for the Rayleigh cosine density p(c) = (3/8)(1 + c^2), c in [-1,1].
__device__ __forceinline__ float volume_sample_rayleigh_cos(const float u) {
    const float h = 4.0f * clamp(u, 0.0f, 0.9999999f) - 2.0f;
    const float root = sqrtf(h * h + 1.0f);
    return clamp(cbrtf(h + root) + cbrtf(h - root), -1.0f, 1.0f);
}

__device__ __forceinline__ float volume_phase(
    const float cos_theta,
    const float g,
    const float rayleigh_weight) {
    const float w = clamp(rayleigh_weight, 0.0f, 1.0f);
    return w * volume_rayleigh_phase(cos_theta) + (1.0f - w) * volume_hg_phase(cos_theta, g);
}

__device__ __forceinline__ float volume_sample_hg_cos(const float g, const float u) {
    if (fabsf(g) < 1.0e-3f) {
        return 1.0f - 2.0f * clamp(u, 0.0f, 1.0f);
    }
    const float g2 = g * g;
    const float denom = fmaxf(1.0f - g + 2.0f * g * clamp(u, 1.0e-6f, 1.0f - 1.0e-6f), 1.0e-6f);
    const float s = (1.0f - g2) / denom;
    return clamp((1.0f + g2 - s * s) / (2.0f * g), -1.0f, 1.0f);
}

__device__ __forceinline__ vec3 volume_sample_phase(
    const vec3& forward,
    const float g,
    const float rayleigh_weight,
    const float u1,
    const float u2,
    const float u3) {
    const float w = clamp(rayleigh_weight, 0.0f, 1.0f);
    const float cos_theta = (u3 < w)
        ? volume_sample_rayleigh_cos(u1)
        : volume_sample_hg_cos(g, u1);
    const float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
    const float phi = 6.28318530717958647692f * u2;
    const vec3 up_ref = (fabsf(forward.y) < 0.99f) ? vec3(0.0f, 1.0f, 0.0f) : vec3(1.0f, 0.0f, 0.0f);
    const vec3 t1 = normalize(cross(up_ref, forward));
    const vec3 t2 = cross(forward, t1);
    return normalize(
        t1 * (sin_theta * cosf(phi)) +
        t2 * (sin_theta * sinf(phi)) +
        forward * cos_theta);
}

__device__ __forceinline__ float volume_noise_mod_max(const vortex::gpu::GpuVolumeArt& va) {
    const float s = clamp(va.noise_strength, 0.0f, 1.0f);
    if (s <= 0.0f) {
        return 1.0f;
    }
    const std::uint32_t octaves = max(1U, min(va.noise_octaves, 5U));
    const float amp_sum = 1.0f - ldexpf(1.0f, -static_cast<int>(octaves));
    // value_noise is in [0,1]; the material applies clamp(1 - s + s * n * 1.85, 0, 2).
    return fminf(2.0f, fmaxf(0.0f, 1.0f - s + s * (1.85f * amp_sum)));
}

__device__ __forceinline__ float volume_base_density(
    const vortex::gpu::GpuVolumeArt& va,
    const vec3& local_p) {
    if (va.kind == vortex::gpu::GpuVolumeKind::Homogeneous) {
        return 1.0f;
    }
    float value = 0.0f;
    if (va.format == 1U && va.device_ptr != 0ULL) {
        const float u = (local_p.x - va.bounds_min[0]) / fmaxf(va.bounds_max[0] - va.bounds_min[0], 1.0e-5f);
        const float v = (local_p.y - va.bounds_min[1]) / fmaxf(va.bounds_max[1] - va.bounds_min[1], 1.0e-5f);
        const float w = (local_p.z - va.bounds_min[2]) / fmaxf(va.bounds_max[2] - va.bounds_min[2], 1.0e-5f);
        if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f || w < 0.0f || w > 1.0f) {
            return 0.0f;
        }
        value = tex3D<float>(static_cast<cudaTextureObject_t>(va.device_ptr), u, v, w);
    } else {
#ifdef VORTEX_HAS_NANOVDB
        if (va.format == 0U && va.device_ptr != 0ULL) {
            const auto* grid = reinterpret_cast<const nanovdb::FloatGrid*>(va.device_ptr);
            const nanovdb::Vec3f idx_p = grid->worldToIndexF(nanovdb::Vec3f(local_p.x, local_p.y, local_p.z));
            const auto sampler = nanovdb::math::createSampler<1, nanovdb::FloatGrid::TreeType, false>(grid->tree());
            value = sampler(idx_p);
        }
#endif
    }
    if (!isfinite(value)) {
        value = 0.0f;
    }
    return fminf(fmaxf(value, 0.0f), fmaxf(va.max_density, 0.0f));
}

__device__ __forceinline__ float volume_local_density(
    const vortex::gpu::GpuVolumeArt& va,
    const vec3& local_p,
    float* out_unscaled = nullptr) {
    float base = volume_base_density(va, local_p);
    if (base > 1.0e-6f && va.height_falloff > 0.0f) {
        const float h = fmaxf(local_p.y - va.base_height, 0.0f);
        base *= expf(-h * va.height_falloff);
    }
    if (base > 1.0e-6f && va.noise_strength > 0.0f) {
        const float n = sample_fbm_3d(local_p * va.noise_scale, va.noise_octaves);
        const float mod = clamp(1.0f - va.noise_strength + va.noise_strength * (n * 1.85f), 0.0f, 2.0f);
        base *= mod;
    }
    if (out_unscaled != nullptr) {
        *out_unscaled = base;
    }
    return base * va.density;
}

__device__ __forceinline__ float volume_temperature(
    const vortex::gpu::GpuVolumeArt& va,
    const vec3& local_p,
    const float fallback_value) {
    if (va.temperature_device_ptr == 0ULL) {
        return fallback_value;
    }
    float value = 0.0f;
    if (va.temperature_format == 1U) {
        const float u = (local_p.x - va.temperature_bounds_min[0]) /
                        fmaxf(va.temperature_bounds_max[0] - va.temperature_bounds_min[0], 1.0e-5f);
        const float v = (local_p.y - va.temperature_bounds_min[1]) /
                        fmaxf(va.temperature_bounds_max[1] - va.temperature_bounds_min[1], 1.0e-5f);
        const float w = (local_p.z - va.temperature_bounds_min[2]) /
                        fmaxf(va.temperature_bounds_max[2] - va.temperature_bounds_min[2], 1.0e-5f);
        if (u >= 0.0f && u <= 1.0f && v >= 0.0f && v <= 1.0f && w >= 0.0f && w <= 1.0f) {
            value = tex3D<float>(static_cast<cudaTextureObject_t>(va.temperature_device_ptr), u, v, w);
        }
    } else {
#ifdef VORTEX_HAS_NANOVDB
        const auto* grid = reinterpret_cast<const nanovdb::FloatGrid*>(va.temperature_device_ptr);
        const nanovdb::Vec3f idx_p = grid->worldToIndexF(nanovdb::Vec3f(local_p.x, local_p.y, local_p.z));
        const auto sampler = nanovdb::math::createSampler<1, nanovdb::FloatGrid::TreeType, false>(grid->tree());
        value = sampler(idx_p);
#endif
    }
    return isfinite(value) ? fmaxf(value, 0.0f) : 0.0f;
}

__device__ __forceinline__ vec3 volume_emission(
    const vortex::gpu::GpuVolumeArt& va,
    const vec3& local_p,
    const float local_density,
    const float unscaled_density,
    const float path_scale) {
    if (va.emission_intensity <= 0.0f || local_density <= 0.0f) {
        return vec3(0.0f);
    }
    const float temp = volume_temperature(va, local_p, unscaled_density);
    if (temp <= 1.0e-5f) {
        return vec3(0.0f);
    }
    vec3 emit_col(va.emission_color[0], va.emission_color[1], va.emission_color[2]);
    float strength = temp * va.emission_intensity;
    if (va.use_blackbody_temperature != 0U) {
        const float kelvin = va.temperature_offset + temp * va.temperature_scale;
        emit_col = kelvin_to_blackbody_device(kelvin);
        const float t_norm = fmaxf(kelvin / 3000.0f, 0.1f);
        strength = va.emission_intensity * t_norm * t_norm * t_norm * clamp(temp * 1.5f, 0.0f, 2.0f);
    }
    return emit_col * (local_density * strength * path_scale);
}

__device__ __forceinline__ void volume_sample_coefficients(
    const vortex::gpu::GpuVolumeArt& va,
    const vec3& local_p,
    const float path_scale,
    vec3& out_sigma_s,
    vec3& out_sigma_t,
    vec3& out_emission) {
    float unscaled = 0.0f;
    const float d = volume_local_density(va, local_p, &unscaled);
    const vec3 scatter(va.scatter_color[0], va.scatter_color[1], va.scatter_color[2]);
    const vec3 absorb(va.absorption_color[0], va.absorption_color[1], va.absorption_color[2]);
    const float s = d * path_scale;
    out_sigma_s = scatter * s;
    out_sigma_t = (scatter + absorb) * s;
    out_emission = volume_emission(va, local_p, d, unscaled, path_scale);
}

__device__ __forceinline__ float volume_k_unit(const vortex::gpu::GpuVolumeArt& va) {
    const float sx = va.scatter_color[0] + va.absorption_color[0];
    const float sy = va.scatter_color[1] + va.absorption_color[1];
    const float sz = va.scatter_color[2] + va.absorption_color[2];
    const float k = fmaxf(fmaxf(sx, sy), fmaxf(sz, 0.0f));
    return fmaxf(k, 1.0e-5f);
}

// Majorant density in normalized grid units (before material density). Brick bounds
// are pre-padded by the uploader; global bounds apply the configured padding here.
__device__ __forceinline__ float volume_global_majorant_density(const vortex::gpu::GpuVolumeArt& va) {
    const float base = (va.kind == vortex::gpu::GpuVolumeKind::Homogeneous || va.device_ptr == 0ULL)
        ? 1.0f
        : fmaxf(va.max_density, 1.0e-6f);
    const float pad = fmaxf(va.majorant_padding, 1.0001f);
    return base * pad * fmaxf(va.density, 0.0f) * volume_noise_mod_max(va);
}

__device__ __forceinline__ float volume_brick_majorant_density(
    const vortex::gpu::GpuVolumeArt& va,
    const std::uint32_t bx,
    const std::uint32_t by,
    const std::uint32_t bz) {
    if (va.majorant_ptr == 0ULL || va.majorant_dim_x == 0U || va.majorant_dim_y == 0U ||
        va.majorant_dim_z == 0U) {
        return volume_global_majorant_density(va);
    }
    const auto* table = reinterpret_cast<const float*>(va.majorant_ptr);
    const std::uint32_t ix = min(bx, va.majorant_dim_x - 1U);
    const std::uint32_t iy = min(by, va.majorant_dim_y - 1U);
    const std::uint32_t iz = min(bz, va.majorant_dim_z - 1U);
    const float bound = __ldg(table + (static_cast<std::size_t>(iz) * va.majorant_dim_y + iy) * va.majorant_dim_x + ix);
    return fmaxf(bound, 0.0f) * fmaxf(va.density, 0.0f) * volume_noise_mod_max(va);
}
