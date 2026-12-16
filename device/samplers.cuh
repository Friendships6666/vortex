// Stratified QMC (4D Joe-Kuo Sobol-Burley, Halton, Blue-Noise, FIS) and PRNG primitives.
#pragma once

__device__ __forceinline__ unsigned int pcg_hash(unsigned int v) {
    unsigned int state = v * 747796405U + 2891336453U;
    unsigned int word = ((state >> ((state >> 28U) + 4U)) ^ state) * 277803737U;
    return (word >> 22U) ^ word;
}

__device__ __forceinline__ float rand_float(unsigned int& seed) {
    seed = pcg_hash(seed);
    return static_cast<float>(seed) * (1.0f / 4294967296.0f);
}

__device__ __forceinline__ unsigned int laine_karras_perm(unsigned int x, unsigned int seed) {
    x += seed;
    x ^= x * 0x6C50B47CU;
    x ^= x * 0xB82F1E52U;
    x ^= x * 0xC7AFE638U;
    x ^= x * 0x8D22F6E6U;
    return x;
}

__device__ __forceinline__ float sobol_unscrambled_2d(unsigned int index, unsigned int dim) {
    unsigned int x = 0U;
    if ((dim & 1U) == 0U) {
        x = __brev(index);
    } else {
        unsigned int idx = index;
        unsigned int v = 0x80000000U;
        while (idx != 0U) {
            if ((idx & 1U) != 0U) x ^= v;
            idx >>= 1U;
            v ^= (v >> 1U);
        }
    }
    return static_cast<float>(x >> 8U) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float sobol_sample(
    unsigned int index,
    unsigned int dim,
    unsigned int pixel_seed,
    const unsigned int spp_mask = 0xFFFFFFFFU) {
    // Burley (2020) padded 4D Joe-Kuo Owen-scrambled Sobol sequence:
    // Every 4D tuple (dim >> 2) forms a joint (t, 4)-Sobol net (e.g. BSDF rand3 + RR),
    // with per-tuple index shuffling within spp_mask to decorrelate bounces.
    const unsigned int tuple = dim >> 2U;
    const unsigned int sub = dim & 3U;
    unsigned int shuffled = index;
    if (tuple != 0U && spp_mask != 0U && spp_mask != 0xFFFFFFFFU) {
        shuffled = __brev(laine_karras_perm(__brev(index), pixel_seed ^ (tuple * 0x517CC1B7U))) & spp_mask;
    }
    unsigned int x = 0U;
    if (sub == 0U) {
        x = __brev(shuffled);
    } else if (sub == 1U) {
        unsigned int idx = shuffled;
        unsigned int v = 0x80000000U;
        while (idx != 0U) {
            if ((idx & 1U) != 0U) x ^= v;
            idx >>= 1U;
            v ^= (v >> 1U);
        }
    } else if (sub == 2U) {
        unsigned int idx = shuffled;
        unsigned int v2 = 0x80000000U;
        unsigned int v1 = 0xC0000000U;
        if ((idx & 1U) != 0U) x ^= v2;
        idx >>= 1U;
        if ((idx & 1U) != 0U) x ^= v1;
        idx >>= 1U;
        while (idx != 0U) {
            const unsigned int v0 = v1 ^ v2 ^ (v2 >> 2U);
            if ((idx & 1U) != 0U) x ^= v0;
            v2 = v1;
            v1 = v0;
            idx >>= 1U;
        }
    } else {
        unsigned int idx = shuffled;
        unsigned int v3 = 0x80000000U;
        unsigned int v2 = 0xC0000000U;
        unsigned int v1 = 0xA0000000U; // 5 << 29 (Joe-Kuo s=3, a=1, m={1,3,5})
        if ((idx & 1U) != 0U) x ^= v3;
        idx >>= 1U;
        if ((idx & 1U) != 0U) x ^= v2;
        idx >>= 1U;
        if ((idx & 1U) != 0U) x ^= v1;
        idx >>= 1U;
        while (idx != 0U) {
            const unsigned int v0 = v2 ^ v3 ^ (v3 >> 3U);
            if ((idx & 1U) != 0U) x ^= v0;
            v3 = v2;
            v2 = v1;
            v1 = v0;
            idx >>= 1U;
        }
    }
    // Burley (2020) Owen-scrambling in bit-reversed order preserves Sobol (t, m, s)-net stratification
    x = __brev(x);
    x = laine_karras_perm(x, pixel_seed ^ (dim * 0x9E3779B9U));
    x = laine_karras_perm(x, pixel_seed + dim * 0x85EBCA6BU);
    x = __brev(x);
    return static_cast<float>(x >> 8U) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float radical_inverse(unsigned int n, unsigned int base) {
    float inv_base = 1.0f / static_cast<float>(base);
    float inv_bi = inv_base;
    float result = 0.0f;
    while (n > 0U) {
        const unsigned int d = n % base;
        result += static_cast<float>(d) * inv_bi;
        n /= base;
        inv_bi *= inv_base;
    }
    return result;
}

__device__ __forceinline__ float halton_sample(unsigned int index, unsigned int dim, unsigned int pixel_seed) {
    constexpr unsigned int kBases[4] = {2U, 3U, 5U, 7U};
    const unsigned int base = kBases[dim & 3U];
    const float shift = static_cast<float>(pcg_hash(pixel_seed ^ (dim * 0xC2B2AE35U)) >> 8U) * (1.0f / 16777216.0f);
    float val = radical_inverse(index + 1U, base) + shift;
    if (val >= 1.0f) val -= 1.0f;
    return val;
}

__device__ __forceinline__ float blue_noise_2d(
    const std::uint32_t px,
    const std::uint32_t py,
    const std::uint32_t dim,
    const std::uint32_t frame_idx) {
    // Jimenez Interleaved Gradient Noise + R2 golden-ratio spatio-temporal blue-noise offset
    const float fx = static_cast<float>(px) + static_cast<float>((frame_idx * 7U + dim * 13U) & 63U) * 1.61803398875f;
    const float fy = static_cast<float>(py) + static_cast<float>((frame_idx * 11U + dim * 29U) & 63U) * 1.32471795724f;
    const float ign = fmodf(52.9829189f * fmodf(0.06711056f * fx + 0.00583715f * fy, 1.0f), 1.0f);
    return (ign < 0.0f) ? (ign + 1.0f) : ign;
}

__device__ __forceinline__ float sample_filter_inv_cdf(
    const float u,
    const vortex::gpu::GpuAntiAliasing& aa) {
    const float t = clamp(u, 0.0f, 1.0f) * 127.0f;
    const int idx0 = min(static_cast<int>(t), 126);
    const float frac = t - static_cast<float>(idx0);
    const float offset_norm = aa.filter_inv_cdf[idx0] * (1.0f - frac) + aa.filter_inv_cdf[idx0 + 1] * frac;
    return offset_norm * aa.filter_width;
}

__device__ __forceinline__ float sample_1d(
    const vortex::gpu::GpuSamplerKind sampler_kind,
    const std::uint32_t sample_idx,
    const std::uint32_t dim,
    const unsigned int pixel_seed,
    unsigned int& rng_state,
    const unsigned int spp_mask = 0xFFFFFFFFU) {
    if (sampler_kind == vortex::gpu::GpuSamplerKind::Sobol) {
        return sobol_sample(sample_idx, dim, pixel_seed, spp_mask);
    }
    if (sampler_kind == vortex::gpu::GpuSamplerKind::Halton) {
        return halton_sample(sample_idx, dim, pixel_seed);
    }
    return rand_float(rng_state);
}

