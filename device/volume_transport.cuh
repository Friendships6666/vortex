// Low-coupling volume transport: conservative majorant tracking, spectral null weights,
// true volumetric scattering vertices, and shared transmission for camera/shadow rays.
#pragma once

#include <volume_field.cuh>

__device__ __forceinline__ bool volume_intersect_aabb(
    const vec3& o,
    const vec3& d,
    const vec3& bmin,
    const vec3& bmax,
    float& t_near,
    float& t_far) {
    float t0 = 0.0f;
    float t1 = 1.0e16f;
    const float oa[3] = {o.x, o.y, o.z};
    const float da[3] = {d.x, d.y, d.z};
    const float mn[3] = {bmin.x, bmin.y, bmin.z};
    const float mx[3] = {bmax.x, bmax.y, bmax.z};
    for (int a = 0; a < 3; ++a) {
        if (fabsf(da[a]) < 1.0e-8f) {
            if (oa[a] < mn[a] || oa[a] > mx[a]) {
                return false;
            }
            continue;
        }
        const float inv_d = 1.0f / da[a];
        float ta = (mn[a] - oa[a]) * inv_d;
        float tb = (mx[a] - oa[a]) * inv_d;
        if (ta > tb) {
            const float tmp = ta;
            ta = tb;
            tb = tmp;
        }
        t0 = fmaxf(t0, ta);
        t1 = fminf(t1, tb);
        if (t0 > t1) {
            return false;
        }
    }
    t_near = t0;
    t_far = t1;
    return t_far > t_near;
}

__device__ __forceinline__ vec3 volume_xform_point(const float m[12], const vec3& p) {
    return vec3(
        m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3],
        m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7],
        m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11]);
}

__device__ __forceinline__ vec3 volume_xform_dir(const float m[12], const vec3& d) {
    return vec3(
        m[0] * d.x + m[1] * d.y + m[2] * d.z,
        m[4] * d.x + m[5] * d.y + m[6] * d.z,
        m[8] * d.x + m[9] * d.y + m[10] * d.z);
}

struct VolumeRayInstance {
    const vortex::gpu::GpuVolumeArt* art{nullptr};
    vec3 lo{0.0f};
    vec3 ld{0.0f};
    float scale{1.0f};
    float t0{0.0f};
    float t1{0.0f};
    bool valid{false};
};

__device__ __forceinline__ VolumeRayInstance volume_prepare_instance(
    const vortex::gpu::GpuVolumeArt& art,
    const vortex::gpu::GpuVolumeInstance& inst,
    const vec3& origin,
    const vec3& dir,
    const float max_t) {
    VolumeRayInstance out{};
    out.art = &art;
    out.lo = volume_xform_point(inst.inv_transform_row_major, origin);
    out.ld = volume_xform_dir(inst.inv_transform_row_major, dir);
    out.scale = length(out.ld);
    if (!(out.scale > 1.0e-8f)) {
        return out;
    }
    const vec3 bmin(inst.bounds_min[0], inst.bounds_min[1], inst.bounds_min[2]);
    const vec3 bmax(inst.bounds_max[0], inst.bounds_max[1], inst.bounds_max[2]);
    float t0 = 0.0f;
    float t1 = 0.0f;
    if (!volume_intersect_aabb(out.lo, out.ld, bmin, bmax, t0, t1)) {
        return out;
    }
    out.t0 = fmaxf(t0, 0.0f);
    out.t1 = fminf(t1, max_t);
    out.valid = out.t1 > out.t0;
    return out;
}

struct VolumeBrickDDA {
    int dim[3]{0, 0, 0};
    int cell[3]{0, 0, 0};
    int step[3]{1, 1, 1};
    float q0[3]{0.0f, 0.0f, 0.0f};
    float qd[3]{0.0f, 0.0f, 0.0f};
    float t_max[3]{1.0e30f, 1.0e30f, 1.0e30f};
    float t_delta[3]{1.0e30f, 1.0e30f, 1.0e30f};

    __device__ __forceinline__ void init(
        const vortex::gpu::GpuVolumeInstance& inst,
        const vec3& lo,
        const vec3& ld,
        const float t0,
        const int bx,
        const int by,
        const int bz) {
        dim[0] = bx;
        dim[1] = by;
        dim[2] = bz;
        const float pos[3] = {lo.x, lo.y, lo.z};
        const float dir[3] = {ld.x, ld.y, ld.z};
        const float mn[3] = {inst.bounds_min[0], inst.bounds_min[1], inst.bounds_min[2]};
        const float mx[3] = {inst.bounds_max[0], inst.bounds_max[1], inst.bounds_max[2]};
        for (int a = 0; a < 3; ++a) {
            const float extent = fmaxf(mx[a] - mn[a], 1.0e-5f);
            const float u0 = (pos[a] - mn[a]) / extent;
            const float ud = dir[a] / extent;
            q0[a] = u0 * static_cast<float>(dim[a]);
            qd[a] = ud * static_cast<float>(dim[a]);
            const float qt = q0[a] + qd[a] * t0;
            step[a] = (qd[a] >= 0.0f) ? 1 : -1;
            const float raw_cell = (qd[a] >= 0.0f) ? floorf(qt) : (ceilf(qt) - 1.0f);
            cell[a] = max(0, min(static_cast<int>(raw_cell), dim[a] - 1));
            if (fabsf(qd[a]) < 1.0e-8f) {
                t_max[a] = 1.0e30f;
                t_delta[a] = 1.0e30f;
            } else {
                const float boundary = static_cast<float>(cell[a] + (step[a] > 0 ? 1 : 0));
                t_max[a] = (boundary - q0[a]) / qd[a];
                t_delta[a] = 1.0f / fabsf(qd[a]);
            }
        }
    }

    __device__ __forceinline__ bool in_grid() const {
        return cell[0] >= 0 && cell[0] < dim[0] &&
               cell[1] >= 0 && cell[1] < dim[1] &&
               cell[2] >= 0 && cell[2] < dim[2];
    }

    __device__ __forceinline__ float next_boundary(const float limit) const {
        return fminf(limit, fminf(t_max[0], fminf(t_max[1], t_max[2])));
    }

    __device__ __forceinline__ void advance(const float t_exit) {
        const float eps = 1.0e-5f * fmaxf(1.0f, fabsf(t_exit));
        for (int pass = 0; pass < 4; ++pass) {
            bool moved = false;
            for (int a = 0; a < 3; ++a) {
                if (t_max[a] <= t_exit + eps) {
                    cell[a] += step[a];
                    t_max[a] += t_delta[a];
                    moved = true;
                }
            }
            if (!moved) {
                break;
            }
        }
    }
};

struct SingleVolumeProvider {
    VolumeRayInstance ray{};
    VolumeBrickDDA dda{};
    bool use_bricks{false};
    float k_unit{1.0f};
    float global_mu{0.0f};
    float seg_start{0.0f};
    float seg_end{0.0f};
    vec3 ray_dir{0.0f};

    __device__ __forceinline__ void init(
        const vortex::gpu::GpuVolumeInstance& inst,
        const VolumeRayInstance& r) {
        ray = r;
        seg_start = r.t0;
        seg_end = r.t1;
        k_unit = volume_k_unit(*r.art);
        global_mu = volume_global_majorant_density(*r.art) * k_unit * r.scale;
        use_bricks = r.art->majorant_ptr != 0ULL &&
                     r.art->majorant_dim_x > 0U && r.art->majorant_dim_y > 0U && r.art->majorant_dim_z > 0U;
        if (use_bricks) {
            dda.init(
                inst, r.lo, r.ld, r.t0,
                static_cast<int>(r.art->majorant_dim_x),
                static_cast<int>(r.art->majorant_dim_y),
                static_cast<int>(r.art->majorant_dim_z));
        }
    }

    __device__ __forceinline__ float majorant(const float t_cur, const float limit, float& t_exit) {
        if (!use_bricks) {
            t_exit = limit;
            return global_mu;
        }
        if (!dda.in_grid()) {
            t_exit = limit;
            return 0.0f;
        }
        const float t_boundary = dda.next_boundary(limit);
        if (t_boundary <= t_cur + 1.0e-7f) {
            // Landed on a brick boundary: report zero rate and let the caller
            // advance the DDA before evaluating the next cell.
            t_exit = fminf(limit, fmaxf(t_boundary, t_cur));
            return 0.0f;
        }
        t_exit = t_boundary;
        const float d_bound = volume_brick_majorant_density(
            *ray.art,
            static_cast<std::uint32_t>(max(0, dda.cell[0])),
            static_cast<std::uint32_t>(max(0, dda.cell[1])),
            static_cast<std::uint32_t>(max(0, dda.cell[2])));
        return d_bound * k_unit * ray.scale;
    }

    __device__ __forceinline__ void advance(const float t_exit) {
        if (use_bricks) {
            dda.advance(t_exit);
        }
    }

    __device__ __forceinline__ void eval(
        const float t,
        vec3& sigma_s,
        vec3& sigma_t,
        vec3& emission) const {
        const vec3 local_p = ray.lo + ray.ld * t;
        volume_sample_coefficients(*ray.art, local_p, ray.scale, sigma_s, sigma_t, emission);
    }

    __device__ __forceinline__ void phase_params(const float, float& g, float& rayleigh_weight) const {
        g = ray.art->anisotropy_g;
        rayleigh_weight = ray.art->phase_rayleigh_weight;
    }

    __device__ __forceinline__ void eval_extinction(const float t, vec3& sigma_t) const {
        vec3 sigma_s, emission;
        volume_sample_coefficients(*ray.art, ray.lo + ray.ld * t, ray.scale, sigma_s, sigma_t, emission);
    }
    __device__ __forceinline__ float max_rate_bound() const { return global_mu; }
};

struct MultiVolumeProvider {
    static constexpr int kMaxActive = 16;
    VolumeRayInstance rays[kMaxActive]{};
    int count{0};
    float total_mu{0.0f};
    float seg_start{0.0f};
    float seg_end{0.0f};

    __device__ __forceinline__ void init(
        const VolumeRayInstance* active,
        const int active_count,
        const float start,
        const float end) {
        count = min(active_count, kMaxActive);
        total_mu = 0.0f;
        seg_start = start;
        seg_end = end;
        for (int i = 0; i < count; ++i) {
            rays[i] = active[i];
            total_mu += volume_global_majorant_density(*rays[i].art) *
                        volume_k_unit(*rays[i].art) * rays[i].scale;
        }
    }

    __device__ __forceinline__ float majorant(const float, const float limit, float& t_exit) {
        t_exit = limit;
        return total_mu;
    }

    __device__ __forceinline__ void advance(const float) {}

    __device__ __forceinline__ void eval(
        const float t,
        vec3& sigma_s,
        vec3& sigma_t,
        vec3& emission) const {
        sigma_s = vec3(0.0f);
        sigma_t = vec3(0.0f);
        emission = vec3(0.0f);
        for (int i = 0; i < count; ++i) {
            const VolumeRayInstance& r = rays[i];
            if (t < r.t0 || t > r.t1) {
                continue;
            }
            vec3 ss, st, em;
            const vec3 local_p = r.lo + r.ld * t;
            volume_sample_coefficients(*r.art, local_p, r.scale, ss, st, em);
            sigma_s += ss;
            sigma_t += st;
            emission += em;
        }
    }

    __device__ __forceinline__ void phase_params(const float t, float& g, float& rayleigh_weight) const {
        float wsum = 0.0f;
        float gsum = 0.0f;
        float rsum = 0.0f;
        for (int i = 0; i < count; ++i) {
            const VolumeRayInstance& r = rays[i];
            if (t < r.t0 || t > r.t1) {
                continue;
            }
            vec3 ss, st, em;
            volume_sample_coefficients(*r.art, r.lo + r.ld * t, r.scale, ss, st, em);
            const float w = fmaxf(ss.x, fmaxf(ss.y, ss.z));
            if (w > 1.0e-12f) {
                wsum += w;
                gsum += w * r.art->anisotropy_g;
                rsum += w * r.art->phase_rayleigh_weight;
            }
        }
        if (wsum > 1.0e-12f) {
            g = gsum / wsum;
            rayleigh_weight = rsum / wsum;
        } else {
            g = 0.0f;
            rayleigh_weight = 0.0f;
        }
    }

    __device__ __forceinline__ void eval_extinction(const float t, vec3& sigma_t) const {
        vec3 sigma_s, emission;
        eval(t, sigma_s, sigma_t, emission);
    }
    __device__ __forceinline__ float max_rate_bound() const { return total_mu; }
};

// Correctness fallback for scenes with more than kMaxActive overlapping/active
// volumes. It stores no per-instance array on the stack and evaluates the
// complete instance table at each tentative point.
struct OverflowVolumeProvider {
    const vortex::gpu::GpuVolumeInstance* instances{nullptr};
    const vortex::gpu::GpuVolumeArt* arts{nullptr};
    std::uint32_t instance_count{0U};
    std::uint32_t art_count{0U};
    vec3 ray_origin{0.0f};
    vec3 ray_dir{0.0f};
    float max_t{0.0f};
    float total_mu{0.0f};
    float seg_start{0.0f};
    float seg_end{0.0f};

    __device__ __forceinline__ void init(
        const vortex::gpu::GpuVolumeInstance* insts,
        const vortex::gpu::GpuVolumeArt* volume_arts,
        const std::uint32_t count,
        const std::uint32_t volume_art_count,
        const vec3& origin,
        const vec3& dir,
        const float t_limit,
        const float start,
        const float end) {
        instances = insts;
        arts = volume_arts;
        instance_count = count;
        art_count = volume_art_count;
        ray_origin = origin;
        ray_dir = dir;
        max_t = t_limit;
        seg_start = start;
        seg_end = end;
        total_mu = 0.0f;
        for (std::uint32_t vi = 0U; vi < count; ++vi) {
            const auto& inst = insts[vi];
            if (inst.visible_to_volume == 0U || inst.volume_art_idx >= art_count) {
                continue;
            }
            const auto& va = arts[inst.volume_art_idx];
            if (va.density <= 0.0f && va.emission_intensity <= 0.0f) {
                continue;
            }
            const VolumeRayInstance r = volume_prepare_instance(va, inst, origin, dir, t_limit);
            if (r.valid) {
                total_mu += volume_global_majorant_density(va) * volume_k_unit(va) * r.scale;
            }
        }
    }

    __device__ __forceinline__ float majorant(const float, const float limit, float& t_exit) {
        t_exit = limit;
        return total_mu;
    }
    __device__ __forceinline__ void advance(const float) {}

    __device__ __forceinline__ void eval(
        const float t,
        vec3& sigma_s,
        vec3& sigma_t,
        vec3& emission) {
        sigma_s = vec3(0.0f);
        sigma_t = vec3(0.0f);
        emission = vec3(0.0f);
        for (std::uint32_t vi = 0U; vi < instance_count; ++vi) {
            const auto& inst = instances[vi];
            if (inst.visible_to_volume == 0U || inst.volume_art_idx >= art_count) {
                continue;
            }
            const auto& va = arts[inst.volume_art_idx];
            if (va.density <= 0.0f && va.emission_intensity <= 0.0f) {
                continue;
            }
            const VolumeRayInstance r = volume_prepare_instance(va, inst, ray_origin, ray_dir, max_t);
            if (!r.valid || t < r.t0 || t > r.t1) {
                continue;
            }
            vec3 ss, st, em;
            volume_sample_coefficients(va, r.lo + r.ld * t, r.scale, ss, st, em);
            sigma_s += ss;
            sigma_t += st;
            emission += em;
        }
    }

    __device__ __forceinline__ void phase_params(const float t, float& g, float& rayleigh_weight) {
        float wsum = 0.0f;
        float gsum = 0.0f;
        float rsum = 0.0f;
        for (std::uint32_t vi = 0U; vi < instance_count; ++vi) {
            const auto& inst = instances[vi];
            if (inst.visible_to_volume == 0U || inst.volume_art_idx >= art_count) {
                continue;
            }
            const auto& va = arts[inst.volume_art_idx];
            if (va.density <= 0.0f && va.emission_intensity <= 0.0f) {
                continue;
            }
            const VolumeRayInstance r = volume_prepare_instance(va, inst, ray_origin, ray_dir, max_t);
            if (!r.valid || t < r.t0 || t > r.t1) {
                continue;
            }
            vec3 ss, st, em;
            volume_sample_coefficients(va, r.lo + r.ld * t, r.scale, ss, st, em);
            const float w = fmaxf(ss.x, fmaxf(ss.y, ss.z));
            if (w > 1.0e-12f) {
                wsum += w;
                gsum += w * va.anisotropy_g;
                rsum += w * va.phase_rayleigh_weight;
            }
        }
        if (wsum > 1.0e-12f) {
            g = gsum / wsum;
            rayleigh_weight = rsum / wsum;
        } else {
            g = 0.0f;
            rayleigh_weight = 0.0f;
        }
    }

    __device__ __forceinline__ void eval_extinction(const float t, vec3& sigma_t) {
        vec3 sigma_s, emission;
        eval(t, sigma_s, sigma_t, emission);
    }
    __device__ __forceinline__ float max_rate_bound() const { return total_mu; }
};

__device__ __forceinline__ float volume_next_u(unsigned int& rng) {
    rng = pcg_hash(rng);
    return static_cast<float>(rng >> 8U) * 0x1p-24f;
}

__device__ __forceinline__ float volume_exp_sample(unsigned int& rng) {
    const float u = fmaxf(volume_next_u(rng), 1.0e-6f);
    return -logf(u);
}

template <typename Provider>
__device__ __forceinline__ vec3 volume_tracking_transmittance(
    Provider& provider,
    unsigned int& rng,
    const int max_steps) {
    vec3 w(1.0f);
    if (!(provider.seg_end > provider.seg_start)) {
        return w;
    }
    const int cap = max(max_steps * 4, 256);
    float t = provider.seg_start;
    float tau = volume_exp_sample(rng);
    int iter = 0;
    while (t < provider.seg_end - 1.0e-7f) {
        if (++iter > cap) {
            return vec3(0.0f);
        }
        float t_exit = provider.seg_end;
        const float mu = provider.majorant(t, provider.seg_end, t_exit);
        if (!(t_exit > t + 1.0e-7f)) {
            provider.advance(t_exit);
            continue;
        }
        if (!(mu > 1.0e-8f)) {
            t = t_exit;
            provider.advance(t);
            continue;
        }
        const float cell_tau = mu * (t_exit - t);
        if (tau >= cell_tau) {
            tau -= cell_tau;
            t = t_exit;
            provider.advance(t);
            continue;
        }
        t += tau / mu;
        vec3 ss, st, em;
        provider.eval(t, ss, st, em);
        w.x *= fmaxf(0.0f, 1.0f - st.x / mu);
        w.y *= fmaxf(0.0f, 1.0f - st.y / mu);
        w.z *= fmaxf(0.0f, 1.0f - st.z / mu);
        const float wmax = fmaxf(w.x, fmaxf(w.y, w.z));
        if (wmax < 0.02f) {
            const float p = clamp(wmax / 0.02f, 0.01f, 1.0f);
            if (volume_next_u(rng) > p) {
                return vec3(0.0f);
            }
            w /= p;
        }
        if (!(wmax > 1.0e-7f)) {
            return vec3(0.0f);
        }
        tau = volume_exp_sample(rng);
    }
    return w;
}

// Unbiased-and-consistent transmittance estimator (Misso et al. 2022), used for
// heterogeneous shadow/background rays. Unlike plain ratio tracking it uses
// stratified deterministic samples plus a geometric-order debiasing term, giving
// bounded variance and a controlled sample count.
template <typename Provider>
__device__ __forceinline__ vec3 volume_uc_transmittance(
    Provider& provider,
    unsigned int& rng,
    const int max_steps) {
    const float length = provider.seg_end - provider.seg_start;
    if (!(length > 1.0e-7f)) {
        return vec3(1.0f);
    }
    constexpr float r = 0.9f;
    constexpr int cut_off = 4;
    // The UC scheme is unbiased for any deterministic k; use the provider's
    // conservative rate bound as the efficiency heuristic without a per-ray DDA
    // pre-pass (the latter dominates cost on thin atmospheric shells).
    const float sigma_c = fmaxf(provider.max_rate_bound(), 0.0f);
    if (!(sigma_c > 1.0e-8f)) {
        return vec3(1.0f);
    }
    // The UC scheme uses the conservative optical-depth estimate as its quadrature
    // target; reducing this too aggressively raises debiasing variance on optically
    // thick segments (validated by the GPU step-medium regression test).
    const int k = max(1, min(static_cast<int>(roundf(sigma_c * length)), max(max_steps, 1)));
    const float u_order = fmaxf(volume_next_u(rng), 1.0e-6f);
    const int geom = min(
        static_cast<int>(floorf(logf(u_order) / logf(1.0f - r))),
        cut_off);
    const float pmf = (geom == cut_off)
        ? powf(1.0f - r, static_cast<float>(cut_off))
        : (r * powf(1.0f - r, static_cast<float>(geom)));
    const int N = 1 << geom;
    const int samples = N * k;
    const float step_size = length / static_cast<float>(samples);
    const float shade_offset = volume_next_u(rng);

    const float start = provider.seg_start;
    const float end = provider.seg_end;
    if (N == 1) {
        vec3 tau_k(0.0f);
        for (int i = 0; i < k; ++i) {
            const float t = fminf(end, start + (shade_offset + static_cast<float>(i)) * step_size);
            vec3 st;
            provider.eval_extinction(t, st);
            tau_k += st * step_size;
        }
        const vec3 tr = exp(-tau_k);
        return vec3(clamp(tr.x, 0.0f, 1.0f), clamp(tr.y, 0.0f, 1.0f), clamp(tr.z, 0.0f, 1.0f));
    }

    vec3 tau_j0(0.0f);
    vec3 tau_j1(0.0f);
    vec3 tau_j_1(0.0f);
    vec3 T_k(0.0f);
    for (int n = 0; n < N; ++n) {
        vec3 tau_k(0.0f);
        for (int i = 0; i < k; ++i) {
            const int step = i * N + n;
            const float t = fminf(end, start + (shade_offset + static_cast<float>(step)) * step_size);
            vec3 st;
            provider.eval_extinction(t, st);
            const vec3 tau = st * step_size;
            tau_k += tau * static_cast<float>(N);
            if ((step & 1) == 0) {
                tau_j0 += tau * 2.0f;
            } else {
                tau_j1 += tau * 2.0f;
            }
            tau_j_1 += tau;
        }
        T_k += exp(-tau_k);
    }
    T_k = T_k / static_cast<float>(N);
    const vec3 T_j_1 = exp(-tau_j_1);
    const vec3 T_j = (exp(-tau_j0) + exp(-tau_j1)) * 0.5f;
    const vec3 est = T_k + (T_j_1 - T_j) / pmf;
    return vec3(clamp(est.x, 0.0f, 1.0f), clamp(est.y, 0.0f, 1.0f), clamp(est.z, 0.0f, 1.0f));
}

__device__ __forceinline__ bool volume_is_pure_homogeneous(const vortex::gpu::GpuVolumeArt& va) {
    return va.kind == vortex::gpu::GpuVolumeKind::Homogeneous &&
           va.noise_strength <= 0.0f && va.height_falloff <= 0.0f;
}

template <typename Bridge>
__device__ __forceinline__ vec3 volume_transmittance_world(
    const Bridge& bridge,
    const vec3& ray_o,
    const vec3& ray_d,
    const float max_t,
    unsigned int& rng,
    const int max_steps,
    const bool homogeneous_shortcut) {
    (void)bridge;
    vec3 tr(1.0f);
    if (params.scene.volume_instance_count == 0U || !(max_t > 1.0e-5f)) {
        return tr;
    }
    const auto* vinsts = reinterpret_cast<const vortex::gpu::GpuVolumeInstance*>(params.scene.volume_instances);
    const auto* varts = reinterpret_cast<const vortex::gpu::GpuVolumeArt*>(params.scene.volume_arts);
    for (std::uint32_t vi = 0U; vi < params.scene.volume_instance_count; ++vi) {
        const auto& inst = vinsts[vi];
        if (inst.visible_to_volume == 0U || inst.volume_art_idx >= params.scene.volume_art_count) {
            continue;
        }
        const auto& va = varts[inst.volume_art_idx];
        if (va.density <= 0.0f && va.emission_intensity <= 0.0f) {
            continue;
        }
        const VolumeRayInstance r = volume_prepare_instance(va, inst, ray_o, ray_d, max_t);
        if (!r.valid) {
            continue;
        }
        vec3 ti;
        if (homogeneous_shortcut && volume_is_pure_homogeneous(va)) {
            const vec3 sigma_t =
                (vec3(va.scatter_color[0], va.scatter_color[1], va.scatter_color[2]) +
                 vec3(va.absorption_color[0], va.absorption_color[1], va.absorption_color[2])) *
                (va.density * r.scale * (r.t1 - r.t0));
            ti = exp(-sigma_t);
        } else {
            SingleVolumeProvider provider{};
            provider.init(inst, r);
            const float estimated_tau = provider.max_rate_bound() * (r.t1 - r.t0);
            // Both estimators are unbiased. UC gives lower shadow variance for
            // optically thin/moderate segments; for thick segments its deterministic
            // quadrature budget grows with optical depth while brick DDA ratio
            // tracking visits far fewer local cells, so choose by estimated cost.
            if (estimated_tau <= 1.5f) {
                ti = volume_uc_transmittance(provider, rng, max_steps);
            } else {
                ti = volume_tracking_transmittance(provider, rng, max_steps);
            }
        }
        tr = tr * ti;
        if (fmaxf(tr.x, fmaxf(tr.y, tr.z)) < 1.0e-5f) {
            return tr;
        }
    }
    return tr;
}

template <typename Bridge>
__device__ __forceinline__ vec3 volume_direct_light(
    const Bridge& bridge,
    const vec3& ray_origin,
    const vec3& ray_dir,
    const vec3& position,
    const float anisotropy_g,
    const float rayleigh_weight,
    const float rand_t,
    unsigned int& rng,
    const int max_steps,
    const bool homogeneous_shortcut) {
    (void)ray_origin;
    VolumeLightSample ls{};
    const float u0 = volume_next_u(rng);
    const float u1 = volume_next_u(rng);
    const float u2 = volume_next_u(rng);
    if (!bridge.sample_volume_light(position, rand_t, u0, u1, u2, ls)) {
        return vec3(0.0f);
    }
    if (!(ls.radiance.x > 0.0f || ls.radiance.y > 0.0f || ls.radiance.z > 0.0f)) {
        return vec3(0.0f);
    }
    const vec3 sh_origin = position + ls.direction * 1.0e-3f;
    const float sh_max = ls.max_t - 2.0e-3f;
    if (!(sh_max > 1.0e-5f)) {
        return vec3(0.0f);
    }
    if (ls.cast_shadow && bridge.occluded(sh_origin, ls.direction, sh_max, volume_next_u(rng))) {
        return vec3(0.0f);
    }
    const vec3 tr = volume_transmittance_world(
        bridge, sh_origin, ls.direction, sh_max, rng, max_steps, homogeneous_shortcut);
    const float phase = volume_phase(dot(ray_dir, ls.direction), anisotropy_g, rayleigh_weight);
    return ls.radiance * tr * phase;
}

enum class VolumeEventKind : std::uint32_t {
    None = 0U,
    Scatter = 1U,
    Absorbed = 2U,
};

struct VolumeEvent {
    VolumeEventKind kind{VolumeEventKind::None};
    vec3 position{0.0f};
    vec3 direction{0.0f};
};

template <typename Bridge, typename Provider>
__device__ __forceinline__ VolumeEvent volume_integrate_provider(
    const Bridge& bridge,
    Provider& provider,
    const vec3& ray_origin,
    const vec3& ray_dir,
    const float rand_t,
    vec3& throughput,
    vec3& radiance,
    unsigned int& rng,
    const int max_steps,
    const bool homogeneous_shortcut) {
    VolumeEvent result{};
    if (!(provider.seg_end > provider.seg_start)) {
        return result;
    }
    const int cap = max(max_steps * 4, 256);
    vec3 w(1.0f);
    float t = provider.seg_start;
    float tau = volume_exp_sample(rng);
    int iter = 0;

    // Reservoir over ratio-tracking tentative points. The candidate weight is
    // w * sigma_s / M, whose expectation sums to the single-scattering operator.
    float reservoir_total = 0.0f;
    bool has_candidate = false;
    vec3 candidate_vec(0.0f);
    float candidate_scalar = 0.0f;
    float candidate_t = provider.seg_start;

    while (t < provider.seg_end - 1.0e-7f) {
        if (++iter > cap) {
            throughput = vec3(0.0f);
            result.kind = VolumeEventKind::Absorbed;
            return result;
        }
        float t_exit = provider.seg_end;
        const float mu = provider.majorant(t, provider.seg_end, t_exit);
        if (!(t_exit > t + 1.0e-7f)) {
            provider.advance(t_exit);
            continue;
        }
        if (!(mu > 1.0e-8f)) {
            t = t_exit;
            provider.advance(t);
            continue;
        }
        const float cell_tau = mu * (t_exit - t);
        if (tau >= cell_tau) {
            tau -= cell_tau;
            t = t_exit;
            provider.advance(t);
            continue;
        }

        const float t_ev = t + tau / mu;
        vec3 sigma_s, sigma_t, emission;
        provider.eval(t_ev, sigma_s, sigma_t, emission);

        // Intrinsic emission is additive over the segment and uses w before the
        // current ratio-tracking update.
        radiance += throughput * w * (emission / mu);

        const vec3 cand = w * (sigma_s / mu);
        const float cw = fmaxf(cand.x, fmaxf(cand.y, cand.z));
        if (cw > 1.0e-12f) {
            reservoir_total += cw;
            if (volume_next_u(rng) * reservoir_total < cw) {
                has_candidate = true;
                candidate_vec = cand;
                candidate_scalar = cw;
                candidate_t = t_ev;
            }
        }

        // Unbiased ratio-tracking transmittance, bounded to [0,1] per channel.
        w.x *= fmaxf(0.0f, 1.0f - sigma_t.x / mu);
        w.y *= fmaxf(0.0f, 1.0f - sigma_t.y / mu);
        w.z *= fmaxf(0.0f, 1.0f - sigma_t.z / mu);
        t = t_ev;
        tau = volume_exp_sample(rng);
    }

    if (!has_candidate) {
        throughput *= w;
        return result;
    }

    // One-sample next-flight / reservoir estimator of the scattering operator.
    // Using the same sampled vertex for NEE and for the continuation path is valid:
    // both are linear estimators of distinct terms and each is individually unbiased.
    const vec3 estimator_weight = candidate_vec * (reservoir_total / candidate_scalar);
    const vec3 pos = ray_origin + ray_dir * candidate_t;
    float local_g = 0.0f;
    float local_rayleigh = 0.0f;
    provider.phase_params(candidate_t, local_g, local_rayleigh);
    const vec3 direct = volume_direct_light(
        bridge, ray_origin, ray_dir, pos, local_g, local_rayleigh, rand_t, rng,
        max_steps, homogeneous_shortcut);
    radiance += throughput * estimator_weight * direct;

    // Path splitting keeps the estimator unbiased without exponential branching:
    //   straight branch: transmittance * background/surface (weight 1/q)
    //   scatter branch:  continuation radiance (weight 1/(1-q))
    // Direct single scattering above is evaluated on every sample, independent of
    // the branch, so it is neither lost nor double counted.
    // Adaptive splitting: thin media mostly transmit, so spend fewer samples on
    // the continuation branch while keeping the estimator unbiased.
    const float p_scatter = clamp(reservoir_total, 0.1f, 0.5f);
    if (volume_next_u(rng) >= p_scatter) {
        throughput *= w * (1.0f / (1.0f - p_scatter));
        return result;
    }

    throughput *= estimator_weight * (1.0f / p_scatter);
    const vec3 next_dir = volume_sample_phase(
        ray_dir, local_g, local_rayleigh,
        volume_next_u(rng), volume_next_u(rng), volume_next_u(rng));
    result.kind = VolumeEventKind::Scatter;
    result.position = pos + next_dir * 1.0e-4f;
    result.direction = next_dir;
    return result;
}

template <typename Bridge>
__device__ __forceinline__ VolumeEvent volume_integrate_homogeneous(
    const Bridge& bridge,
    const vortex::gpu::GpuVolumeArt& va,
    const VolumeRayInstance& ray,
    const vec3& ray_origin,
    const vec3& ray_dir,
    const float rand_t,
    vec3& throughput,
    vec3& radiance,
    unsigned int& rng,
    const int max_steps) {
    VolumeEvent result{};
    const float length_t = ray.t1 - ray.t0;
    const vec3 sigma_s = vec3(va.scatter_color[0], va.scatter_color[1], va.scatter_color[2]) *
                         (va.density * ray.scale);
    const vec3 sigma_a = vec3(va.absorption_color[0], va.absorption_color[1], va.absorption_color[2]) *
                         (va.density * ray.scale);
    const vec3 sigma_t = sigma_s + sigma_a;
    const float smax = fmaxf(sigma_t.x, fmaxf(sigma_t.y, sigma_t.z));
    const vec3 emit = (va.emission_intensity > 0.0f)
        ? volume_emission(va, vec3(0.0f), va.density, 1.0f, ray.scale)
        : vec3(0.0f);
    if (va.emission_intensity > 0.0f) {
        // Source-term integral along the complete geometric ray segment. It is
        // independent of the stochastic first-interaction sample below.
        const float ix = (sigma_t.x > 1.0e-6f) ? ((1.0f - expf(-sigma_t.x * length_t)) / sigma_t.x) : length_t;
        const float iy = (sigma_t.y > 1.0e-6f) ? ((1.0f - expf(-sigma_t.y * length_t)) / sigma_t.y) : length_t;
        const float iz = (sigma_t.z > 1.0e-6f) ? ((1.0f - expf(-sigma_t.z * length_t)) / sigma_t.z) : length_t;
        radiance += throughput * vec3(emit.x * ix, emit.y * iy, emit.z * iz);
    }
    if (!(smax > 1.0e-9f)) {
        return result;
    }
    const float u = fmaxf(volume_next_u(rng), 1.0e-6f);
    const float t_rel = -logf(u) / smax;
    if (t_rel >= length_t) {
        // No real interaction along the segment. The probability of this event is
        // exp(-smax * length); the spectral correction converts it to exp(-sigma_t * length).
        const vec3 spectral_background(
            expf(fmaxf(smax - sigma_t.x, 0.0f) * length_t),
            expf(fmaxf(smax - sigma_t.y, 0.0f) * length_t),
            expf(fmaxf(smax - sigma_t.z, 0.0f) * length_t));
        throughput *= spectral_background;
        return result;
    }

    const float ssmax = fmaxf(sigma_s.x, fmaxf(sigma_s.y, sigma_s.z));
    if (!(ssmax > 1.0e-12f) || volume_next_u(rng) >= fminf(ssmax / smax, 1.0f)) {
        throughput = vec3(0.0f);
        result.kind = VolumeEventKind::Absorbed;
        return result;
    }

    // Exact spectral correction for tracking the max-extinction channel:
    // the sampled real-event density is smax * exp(-smax t), so multiplying
    // by exp((smax - sigma_t_c) t) * sigma_s_c / ssmax gives sigma_s_c * exp(-sigma_t_c t).
    const vec3 spectral_correction(
        expf(fmaxf(smax - sigma_t.x, 0.0f) * t_rel),
        expf(fmaxf(smax - sigma_t.y, 0.0f) * t_rel),
        expf(fmaxf(smax - sigma_t.z, 0.0f) * t_rel));
    throughput *= spectral_correction * (sigma_s / ssmax);

    const vec3 pos = ray_origin + ray_dir * (ray.t0 + t_rel);
    const vec3 direct = volume_direct_light(
        bridge, ray_origin, ray_dir, pos, va.anisotropy_g, va.phase_rayleigh_weight,
        rand_t, rng, max_steps, true);
    radiance += throughput * direct;
    const vec3 next_dir = volume_sample_phase(
        ray_dir, va.anisotropy_g, va.phase_rayleigh_weight,
        volume_next_u(rng), volume_next_u(rng), volume_next_u(rng));
    result.kind = VolumeEventKind::Scatter;
    result.position = pos + next_dir * 1.0e-4f;
    result.direction = next_dir;
    return result;
}

// Analog spectral tracking path for low-color-contrast single volumes (smoke,
// fog, fire). It stops at the first real interaction instead of traversing the
// whole segment with ratio tracking + reservoir, while retaining unbiased
// spectral weights for the remaining channels. High-contrast colored media use
// the reservoir estimator to avoid large null-collision weight variance.
template <typename Bridge, typename Provider>
__device__ __forceinline__ VolumeEvent volume_integrate_analog_provider(
    const Bridge& bridge,
    Provider& provider,
    const vec3& ray_origin,
    const vec3& ray_dir,
    const float rand_t,
    vec3& throughput,
    vec3& radiance,
    unsigned int& rng,
    const int max_steps,
    const bool homogeneous_shortcut) {
    VolumeEvent result{};
    if (!(provider.seg_end > provider.seg_start)) {
        return result;
    }
    const int cap = max(max_steps * 4, 256);
    vec3 w(1.0f);
    float t = provider.seg_start;
    float tau = volume_exp_sample(rng);
    int iter = 0;
    while (t < provider.seg_end - 1.0e-7f) {
        if (++iter > cap) {
            throughput = vec3(0.0f);
            result.kind = VolumeEventKind::Absorbed;
            return result;
        }
        float t_exit = provider.seg_end;
        const float mu = provider.majorant(t, provider.seg_end, t_exit);
        if (!(t_exit > t + 1.0e-7f)) {
            provider.advance(t_exit);
            continue;
        }
        if (!(mu > 1.0e-8f)) {
            t = t_exit;
            provider.advance(t);
            continue;
        }
        const float cell_tau = mu * (t_exit - t);
        if (tau >= cell_tau) {
            tau -= cell_tau;
            t = t_exit;
            provider.advance(t);
            continue;
        }

        const float t_ev = t + tau / mu;
        vec3 sigma_s, sigma_t, emission;
        provider.eval(t_ev, sigma_s, sigma_t, emission);
        radiance += throughput * w * (emission / mu);

        const float smax = fmaxf(sigma_t.x, fmaxf(sigma_t.y, sigma_t.z));
        if (smax > 1.0e-9f && volume_next_u(rng) < fminf(smax / mu, 1.0f)) {
            const float ssmax = fmaxf(sigma_s.x, fmaxf(sigma_s.y, sigma_s.z));
            if (!(ssmax > 1.0e-12f) || volume_next_u(rng) >= fminf(ssmax / smax, 1.0f)) {
                throughput = vec3(0.0f);
                result.kind = VolumeEventKind::Absorbed;
                return result;
            }
            throughput *= w * (sigma_s / ssmax);
            const vec3 pos = ray_origin + ray_dir * t_ev;
            float local_g = 0.0f;
            float local_rayleigh = 0.0f;
            provider.phase_params(t_ev, local_g, local_rayleigh);
            const vec3 direct = volume_direct_light(
                bridge, ray_origin, ray_dir, pos, local_g, local_rayleigh, rand_t, rng,
                max_steps, homogeneous_shortcut);
            radiance += throughput * direct;
            const vec3 next_dir = volume_sample_phase(
                ray_dir, local_g, local_rayleigh,
                volume_next_u(rng), volume_next_u(rng), volume_next_u(rng));
            result.kind = VolumeEventKind::Scatter;
            result.position = pos + next_dir * 1.0e-4f;
            result.direction = next_dir;
            return result;
        }

        // Null collision: accumulate the spectral transmittance correction.
        const float denom = fmaxf(mu - smax, 1.0e-6f * mu);
        w.x *= fmaxf(0.0f, (mu - sigma_t.x) / denom);
        w.y *= fmaxf(0.0f, (mu - sigma_t.y) / denom);
        w.z *= fmaxf(0.0f, (mu - sigma_t.z) / denom);
        const float wmax = fmaxf(w.x, fmaxf(w.y, w.z));
        if (wmax > 16.0f) {
            const float p = 16.0f / wmax;
            if (volume_next_u(rng) > p) {
                throughput = vec3(0.0f);
                result.kind = VolumeEventKind::Absorbed;
                return result;
            }
            w /= p;
        }
        t = t_ev;
        tau = volume_exp_sample(rng);
    }
    throughput *= w;
    return result;
}

template <typename Bridge>
__device__ __noinline__ VolumeEvent volume_integrate_multiple(
    const Bridge& bridge,
    const vortex::gpu::GpuVolumeInstance* vinsts,
    const vortex::gpu::GpuVolumeArt* varts,
    const std::uint32_t instance_count,
    const std::uint32_t art_count,
    const vec3& ray_origin,
    const vec3& ray_dir,
    const float max_t,
    const float rand_t,
    vec3& throughput,
    vec3& radiance,
    unsigned int& rng,
    const int max_steps,
    const bool homogeneous_shortcut) {
    VolumeEvent result{};
    VolumeRayInstance active[MultiVolumeProvider::kMaxActive];
    int active_count = 0;
    float seg_start = 1.0e30f;
    float seg_end = 0.0f;
    for (std::uint32_t vi = 0U; vi < instance_count; ++vi) {
        const auto& inst = vinsts[vi];
        if (inst.visible_to_volume == 0U || inst.volume_art_idx >= art_count) {
            continue;
        }
        const auto& va = varts[inst.volume_art_idx];
        if (va.density <= 0.0f && va.emission_intensity <= 0.0f) {
            continue;
        }
        const VolumeRayInstance r = volume_prepare_instance(va, inst, ray_origin, ray_dir, max_t);
        if (!r.valid) {
            continue;
        }
        if (active_count == 0) {
            seg_start = r.t0;
            seg_end = r.t1;
        } else {
            seg_start = fminf(seg_start, r.t0);
            seg_end = fmaxf(seg_end, r.t1);
        }
        if (active_count < MultiVolumeProvider::kMaxActive) {
            active[active_count] = r;
        }
        ++active_count;
    }
    if (active_count == 0) {
        return result;
    }
    if (active_count > MultiVolumeProvider::kMaxActive) {
        OverflowVolumeProvider provider{};
        provider.init(
            vinsts, varts, instance_count, art_count, ray_origin, ray_dir, max_t,
            seg_start, seg_end);
        return volume_integrate_provider(
            bridge, provider, ray_origin, ray_dir,
            rand_t, throughput, radiance, rng, max_steps, homogeneous_shortcut);
    }
    MultiVolumeProvider provider{};
    provider.init(active, active_count, seg_start, seg_end);
    return volume_integrate_provider(
        bridge, provider, ray_origin, ray_dir,
        rand_t, throughput, radiance, rng, max_steps, homogeneous_shortcut);
}

template <typename Bridge>
__device__ __forceinline__ VolumeEvent volume_integrate_world(
    const Bridge& bridge,
    const vec3& ray_origin,
    const vec3& ray_dir,
    const float max_t,
    const float rand_t,
    vec3& throughput,
    vec3& radiance,
    unsigned int& rng,
    const int max_steps,
    const bool homogeneous_shortcut) {
    VolumeEvent result{};
    if (params.scene.volume_instance_count == 0U || !(max_t > 1.0e-5f)) {
        return result;
    }
    const auto* vinsts = reinterpret_cast<const vortex::gpu::GpuVolumeInstance*>(params.scene.volume_instances);
    const auto* varts = reinterpret_cast<const vortex::gpu::GpuVolumeArt*>(params.scene.volume_arts);

    // Fast path keeps the common single-volume case free of the multi-volume
    // per-thread instance array; complex overlap goes through a separate call.
    int active_count = 0;
    int first_vi = -1;
    VolumeRayInstance first_ray{};
    for (std::uint32_t vi = 0U; vi < params.scene.volume_instance_count; ++vi) {
        const auto& inst = vinsts[vi];
        if (inst.visible_to_volume == 0U || inst.volume_art_idx >= params.scene.volume_art_count) {
            continue;
        }
        const auto& va = varts[inst.volume_art_idx];
        if (va.density <= 0.0f && va.emission_intensity <= 0.0f) {
            continue;
        }
        const VolumeRayInstance r = volume_prepare_instance(va, inst, ray_origin, ray_dir, max_t);
        if (!r.valid) {
            continue;
        }
        if (active_count == 0) {
            first_vi = static_cast<int>(vi);
            first_ray = r;
        }
        ++active_count;
    }
    if (active_count == 0) {
        return result;
    }
    if (active_count == 1) {
        const auto& va = *first_ray.art;
        if (homogeneous_shortcut && volume_is_pure_homogeneous(va) &&
            va.temperature_device_ptr == 0ULL) {
            return volume_integrate_homogeneous(
                bridge, va, first_ray, ray_origin, ray_dir, rand_t,
                throughput, radiance, rng, max_steps);
        }
        SingleVolumeProvider provider{};
        provider.init(vinsts[first_vi], first_ray);
        float kmin = 1.0e30f;
        float kmax = 0.0f;
        for (int c = 0; c < 3; ++c) {
            const float k = va.scatter_color[c] + va.absorption_color[c];
            if (k > 0.0f) {
                kmin = fminf(kmin, k);
                kmax = fmaxf(kmax, k);
            }
        }
        const bool low_contrast = kmax > 1.0e-6f && kmin >= 0.5f * kmax;
        if (low_contrast) {
            return volume_integrate_analog_provider(
                bridge, provider, ray_origin, ray_dir,
                rand_t, throughput, radiance, rng, max_steps, homogeneous_shortcut);
        }
        return volume_integrate_provider(
            bridge, provider, ray_origin, ray_dir,
            rand_t, throughput, radiance, rng, max_steps, homogeneous_shortcut);
    }
    return volume_integrate_multiple(
        bridge, vinsts, varts, params.scene.volume_instance_count, params.scene.volume_art_count,
        ray_origin, ray_dir, max_t, rand_t, throughput, radiance, rng, max_steps,
        homogeneous_shortcut);
}
