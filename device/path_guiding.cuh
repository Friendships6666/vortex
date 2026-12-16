// World-space 2-lobe vMF mixture Path Guiding and NRC spatial hash.
#pragma once

__device__ __forceinline__ std::uint32_t path_guide_cell_index(
    const vec3 pos,
    const vec3 n,
    const float cell_size,
    const std::uint32_t table_size,
    const float jx,
    const float jy,
    const float jz) {
    // Stochastic spatial jittering eliminates grid blockiness (continuous spatial filtering)
    const vec3 jp = pos + vec3(jx - 0.5f, jy - 0.5f, jz - 0.5f) * (cell_size * 0.75f);
    const int ix = static_cast<int>(floorf(jp.x / cell_size));
    const int iy = static_cast<int>(floorf(jp.y / cell_size));
    const int iz = static_cast<int>(floorf(jp.z / cell_size));
    const float ax = fabsf(n.x);
    const float ay = fabsf(n.y);
    const float az = fabsf(n.z);
    const std::uint32_t nq = (ax >= ay && ax >= az)
        ? (n.x >= 0.0f ? 0U : 1U)
        : ((ay >= az) ? (n.y >= 0.0f ? 2U : 3U) : (n.z >= 0.0f ? 4U : 5U));
    const std::uint32_t h =
        (static_cast<std::uint32_t>(ix) * 73856093U) ^
        (static_cast<std::uint32_t>(iy) * 19349663U) ^
        (static_cast<std::uint32_t>(iz) * 83492791U) ^
        (nq * 2654435761U);
    return h & (table_size - 1U);
}

__device__ __forceinline__ void vmf_params_from_stats(
    const float sum_dir[3],
    const float sum_w,
    const vec3 fallback_n,
    vec3& out_mu,
    float& out_kappa,
    float& out_r) {
    const vec3 v(sum_dir[0], sum_dir[1], sum_dir[2]);
    const float len = length(v);
    if (sum_w <= 1.0e-6f || len <= 1.0e-6f) {
        out_mu = fallback_n;
        out_kappa = 0.5f;
        out_r = 0.0f;
        return;
    }
    out_mu = v / len;
    out_r = clamp(len / sum_w, 0.0f, 0.992f);
    // Banerjee et al. (2005) closed-form MLE concentration for 3D vMF
    out_kappa = clamp(out_r * (3.0f - out_r * out_r) / fmaxf(1.0f - out_r * out_r, 1.0e-3f), 0.5f, 48.0f);
}

__device__ __forceinline__ float eval_vmf_pdf(const vec3 dir, const vec3 mu, const float kappa) {
    const float cos_t = clamp(dot(dir, mu), -1.0f, 1.0f);
    const float denom = 6.28318530718f * fmaxf(1.0f - expf(-2.0f * kappa), 1.0e-5f);
    return (kappa / denom) * expf(kappa * (cos_t - 1.0f));
}

__device__ __forceinline__ vec3 sample_vmf_dir(const vec3 mu, const float kappa, const float u1, const float u2) {
    const float exp_neg2k = expf(-2.0f * kappa);
    const float w = 1.0f + logf(fmaxf(u1 + (1.0f - u1) * exp_neg2k, 1.0e-7f)) / kappa;
    const float sin_t = sqrtf(fmaxf(0.0f, 1.0f - w * w));
    const float phi = 6.28318530718f * u2;
    const vec3 up = (fabsf(mu.y) < 0.99f) ? vec3(0.0f, 1.0f, 0.0f) : vec3(0.0f, 0.0f, 1.0f);
    const vec3 t1 = normalize(cross(up, mu));
    const vec3 t2 = cross(mu, t1);
    return normalize(t1 * (sin_t * cosf(phi)) + t2 * (sin_t * sinf(phi)) + mu * w);
}

__device__ __forceinline__ float eval_path_guide_pdf(
    const vortex::gpu::GpuPathGuideCell& cell,
    const vec3 dir,
    const vec3 n) {
    if (dot(dir, n) <= 0.0f) {
        return 0.0f;
    }
    constexpr float kInv4Pi = 0.07957747154594766788f;
    constexpr float kInv2Pi = 0.15915494309189533577f;
    const float tot = cell.sum_w0 + cell.sum_w1;
    if (tot <= 1.0e-5f) {
        return kInv2Pi;
    }
    vec3 mu0, mu1;
    float k0, k1, r0, r1;
    vmf_params_from_stats(cell.sum_dir0, cell.sum_w0, n, mu0, k0, r0);
    float vmf_mix = eval_vmf_pdf(dir, mu0, k0);
    if (cell.sum_w1 > 1.0e-5f) {
        vmf_params_from_stats(cell.sum_dir1, cell.sum_w1, n, mu1, k1, r1);
        const float w0 = cell.sum_w0 / tot;
        const float w1 = cell.sum_w1 / tot;
        vmf_mix = w0 * vmf_mix + w1 * eval_vmf_pdf(dir, mu1, k1);
    }
    return 0.10f * kInv4Pi + 0.90f * vmf_mix;
}

__device__ __forceinline__ vec3 sample_path_guide_dir(
    const vortex::gpu::GpuPathGuideCell& cell,
    const vec3 n,
    float u_lobe,
    const float u1,
    const float u2) {
    if (u_lobe < 0.10f) {
        const float z = 1.0f - 2.0f * u1;
        const float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
        const float phi = 6.28318530718f * u2;
        return vec3(r * cosf(phi), r * sinf(phi), z);
    }
    const float u_vmf = (u_lobe - 0.10f) * (1.0f / 0.90f);
    const float tot = cell.sum_w0 + cell.sum_w1;
    vec3 mu0, mu1;
    float k0, k1, r0, r1;
    vmf_params_from_stats(cell.sum_dir0, cell.sum_w0, n, mu0, k0, r0);
    if (cell.sum_w1 > 1.0e-5f && tot > 1.0e-5f && u_vmf > (cell.sum_w0 / tot)) {
        vmf_params_from_stats(cell.sum_dir1, cell.sum_w1, n, mu1, k1, r1);
        return sample_vmf_dir(mu1, k1, u1, u2);
    }
    return sample_vmf_dir(mu0, k0, u1, u2);
}


__device__ __forceinline__ std::uint32_t nrc_hash_cell(const vec3& p, const vec3& n, std::uint32_t table_size) {
    const int gx = static_cast<int>(floorf(p.x * 10.0f));
    const int gy = static_cast<int>(floorf(p.y * 10.0f));
    const int gz = static_cast<int>(floorf(p.z * 10.0f));
    const std::uint32_t n_oct =
        ((n.x >= 0.0f) ? 1U : 0U) |
        ((n.y >= 0.0f) ? 2U : 0U) |
        ((n.z >= 0.0f) ? 4U : 0U);
    std::uint32_t h = static_cast<std::uint32_t>(gx) * 73856093U ^
                      static_cast<std::uint32_t>(gy) * 19349663U ^
                      static_cast<std::uint32_t>(gz) * 83492791U ^
                      (n_oct * 2654435761U);
    h ^= h >> 16U;
    h *= 0x85EBCA6BU;
    h ^= h >> 13U;
    return h % table_size;
}

