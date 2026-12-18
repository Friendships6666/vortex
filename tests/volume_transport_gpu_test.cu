// GPU-only mathematical regression test for the renderer-independent volume
// transport module. It runs a tiny CUDA kernel against an analytic two-channel
// homogeneous medium, without OptiX or scene assets.
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

// Minimal math/type stubs so the device transport headers can be tested in isolation.
struct vec3 {
    float x{0.0f}, y{0.0f}, z{0.0f};
    vec3() = default;
    __host__ __device__ explicit vec3(float v) : x(v), y(v), z(v) {}
    __host__ __device__ vec3(float a, float b, float c) : x(a), y(b), z(c) {}
};
__host__ __device__ inline vec3 operator+(const vec3& a, const vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__host__ __device__ inline vec3 operator-(const vec3& a, const vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__host__ __device__ inline vec3 operator-(const vec3& a) { return {-a.x, -a.y, -a.z}; }
__host__ __device__ inline vec3 operator*(const vec3& a, const vec3& b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
__host__ __device__ inline vec3 operator*(const vec3& a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__host__ __device__ inline vec3 operator*(float s, const vec3& a) { return a * s; }
__host__ __device__ inline vec3 operator/(const vec3& a, float s) { return {a.x / s, a.y / s, a.z / s}; }
__host__ __device__ inline vec3 operator/(const vec3& a, const vec3& b) { return {a.x / b.x, a.y / b.y, a.z / b.z}; }
__host__ __device__ inline vec3& operator+=(vec3& a, const vec3& b) { a = a + b; return a; }
__host__ __device__ inline vec3& operator*=(vec3& a, const vec3& b) { a = a * b; return a; }
__host__ __device__ inline vec3& operator*=(vec3& a, float s) { a = a * s; return a; }
__host__ __device__ inline vec3& operator/=(vec3& a, float s) { a = a / s; return a; }
__host__ __device__ inline float dot(const vec3& a, const vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ inline vec3 cross(const vec3& a, const vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
__host__ __device__ inline float length(const vec3& a) { return sqrtf(dot(a, a)); }
__host__ __device__ inline vec3 normalize(const vec3& a) { return a / fmaxf(length(a), 1.0e-12f); }
__host__ __device__ inline vec3 exp(const vec3& a) { return {expf(a.x), expf(a.y), expf(a.z)}; }
template <typename T>
__host__ __device__ inline T clamp(T v, T lo, T hi) { return v < lo ? lo : (v > hi ? hi : v); }

#include <vortex/gpu_scene.hpp>
#include "samplers.cuh"

struct StubScene {
    std::uint64_t volume_instances{0};
    std::uint32_t volume_instance_count{0};
    std::uint64_t volume_arts{0};
    std::uint32_t volume_art_count{0};
};
struct StubParams { StubScene scene; };
__device__ StubParams params;

#include "volume_field.cuh"
#include "volume_transport.cuh"

struct ConstantProvider {
    float seg_start{0.0f};
    float seg_end{1.4f};
    __device__ float majorant(float, float limit, float& t_exit) const {
        t_exit = limit;
        return 2.4f;
    }
    __device__ void advance(float) const {}
    __device__ void eval(float, vec3& sigma_s, vec3& sigma_t, vec3& emission) const {
        sigma_s = vec3(0.5f, 0.5f, 0.0f);
        sigma_t = vec3(2.0f, 0.6f, 0.0f);
        emission = vec3(0.0f);
    }
    __device__ void phase_params(float, float& g, float& rayleigh_weight) const {
        g = 0.0f;
        rayleigh_weight = 0.0f;
    }
    __device__ void eval_extinction(float, vec3& sigma_t) const {
        sigma_t = vec3(2.0f, 0.6f, 0.0f);
    }
    __device__ float max_rate_bound() const { return 2.4f; }
};

struct LowContrastProvider {
    float seg_start{0.0f};
    float seg_end{1.4f};
    __device__ float majorant(float, float limit, float& t_exit) const {
        t_exit = limit;
        return 1.0f;
    }
    __device__ void advance(float) const {}
    __device__ void eval(float, vec3& sigma_s, vec3& sigma_t, vec3& emission) const {
        sigma_s = vec3(0.5f, 0.45f, 0.0f);
        sigma_t = vec3(0.9f, 0.8f, 0.0f);
        emission = vec3(0.0f);
    }
    __device__ void phase_params(float, float& g, float& rayleigh_weight) const {
        g = 0.0f;
        rayleigh_weight = 0.0f;
    }
    __device__ void eval_extinction(float, vec3& sigma_t) const {
        sigma_t = vec3(0.9f, 0.8f, 0.0f);
    }
    __device__ float max_rate_bound() const { return 1.0f; }
};

struct StepProvider {
    float seg_start{0.0f};
    float seg_end{1.4f};
    __device__ float majorant(float, float limit, float& t_exit) const {
        t_exit = limit;
        return 4.8f;
    }
    __device__ void advance(float) const {}
    __device__ void eval(float, vec3& sigma_s, vec3& sigma_t, vec3& emission) const {
        sigma_s = vec3(0.0f);
        sigma_t = vec3(4.0f, 1.2f, 0.0f);
        emission = vec3(0.0f);
    }
    __device__ void eval_extinction(float t, vec3& sigma_t) const {
        sigma_t = (t < 0.7f) ? vec3(4.0f, 1.2f, 0.0f) : vec3(0.8f, 0.4f, 0.0f);
    }
    __device__ float max_rate_bound() const { return 4.8f; }
};

struct MockBridge {
    __device__ bool occluded(const vec3&, const vec3&, float, float) const { return false; }
    __device__ bool sample_volume_light(
        const vec3&, float, float, float, float, VolumeLightSample& out) const {
        out.direction = vec3(0.0f, 1.0f, 0.0f);
        out.radiance = vec3(4.0f * 3.14159265358979323846f, 4.0f * 3.14159265358979323846f, 0.0f);
        out.max_t = 1.0e16f;
        out.cast_shadow = false;
        return true;
    }
};

struct Accum {
    double direct[2];
    double background[2];
    double scatter[2];
    double hom_direct[2];
    double hom_background[2];
    double hom_scatter[2];
    double transmittance[2];
    double step_transmittance[2];
    double analog_direct[2];
    double analog_background[2];
    double analog_scatter[2];
    unsigned long long count;
};

__global__ void volume_transport_kernel(Accum* out, const int samples_per_thread) {
    const std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    double dsum[2] = {0.0, 0.0};
    double bsum[2] = {0.0, 0.0};
    double ssum[2] = {0.0, 0.0};
    double hd[2] = {0.0, 0.0};
    double hb[2] = {0.0, 0.0};
    double hs[2] = {0.0, 0.0};
    double trs[2] = {0.0, 0.0};
    double strs[2] = {0.0, 0.0};
    double adsum[2] = {0.0, 0.0};
    double absum[2] = {0.0, 0.0};
    double assump[2] = {0.0, 0.0};
    unsigned long long done = 0;
    MockBridge bridge{};
    vortex::gpu::GpuVolumeArt art{};
    art.kind = vortex::gpu::GpuVolumeKind::Homogeneous;
    art.scatter_color[0] = 0.5f; art.scatter_color[1] = 0.5f; art.scatter_color[2] = 0.0f;
    art.absorption_color[0] = 1.5f; art.absorption_color[1] = 0.1f; art.absorption_color[2] = 0.0f;
    art.density = 1.0f;
    VolumeRayInstance hray{};
    hray.art = &art;
    hray.lo = vec3(0.0f);
    hray.ld = vec3(0.0f, 0.0f, -1.0f);
    hray.scale = 1.0f;
    hray.t0 = 0.0f;
    hray.t1 = 1.4f;
    hray.valid = true;

    for (int i = 0; i < samples_per_thread; ++i) {
        unsigned int rng = pcg_hash((tid + 1U) * 9781U + static_cast<unsigned int>(i) * 6271U + 17U);
        ConstantProvider provider{};
        vec3 throughput(1.0f);
        vec3 radiance(0.0f);
        const VolumeEvent event = volume_integrate_provider(
            bridge, provider, vec3(0.0f), vec3(0.0f, 0.0f, -1.0f),
            0.3f, throughput, radiance, rng, 256, true);
        dsum[0] += radiance.x;
        dsum[1] += radiance.y;
        if (event.kind == VolumeEventKind::None) {
            bsum[0] += throughput.x;
            bsum[1] += throughput.y;
        } else if (event.kind == VolumeEventKind::Scatter) {
            ssum[0] += throughput.x;
            ssum[1] += throughput.y;
        }

        unsigned int rng2 = pcg_hash(rng ^ 0xA511E9B3U);
        vec3 htp(1.0f);
        vec3 hrad(0.0f);
        const VolumeEvent hevent = volume_integrate_homogeneous(
            bridge, art, hray, vec3(0.0f), vec3(0.0f, 0.0f, -1.0f),
            0.3f, htp, hrad, rng2, 256);
        hd[0] += hrad.x;
        hd[1] += hrad.y;
        if (hevent.kind == VolumeEventKind::None) {
            hb[0] += htp.x;
            hb[1] += htp.y;
        } else if (hevent.kind == VolumeEventKind::Scatter) {
            hs[0] += htp.x;
            hs[1] += htp.y;
        }

        ConstantProvider tr_provider{};
        unsigned int rng3 = pcg_hash(rng2 ^ 0x27D4EB2FU);
        const vec3 tr = volume_uc_transmittance(tr_provider, rng3, 256);
        trs[0] += tr.x;
        trs[1] += tr.y;
        StepProvider step_provider{};
        unsigned int rng4 = pcg_hash(rng3 ^ 0x165667B1U);
        const vec3 str = volume_uc_transmittance(step_provider, rng4, 256);
        strs[0] += str.x;
        strs[1] += str.y;

        unsigned int rng5 = pcg_hash(rng4 ^ 0x85EBCA6BU);
        LowContrastProvider analog_provider{};
        vec3 atp(1.0f);
        vec3 arad(0.0f);
        const VolumeEvent aev = volume_integrate_analog_provider(
            bridge, analog_provider, vec3(0.0f), vec3(0.0f, 0.0f, -1.0f),
            0.3f, atp, arad, rng5, 256, true);
        adsum[0] += arad.x;
        adsum[1] += arad.y;
        if (aev.kind == VolumeEventKind::None) {
            absum[0] += atp.x;
            absum[1] += atp.y;
        } else if (aev.kind == VolumeEventKind::Scatter) {
            assump[0] += atp.x;
            assump[1] += atp.y;
        }
        ++done;
    }
    atomicAdd(&out->direct[0], dsum[0]);
    atomicAdd(&out->direct[1], dsum[1]);
    atomicAdd(&out->background[0], bsum[0]);
    atomicAdd(&out->background[1], bsum[1]);
    atomicAdd(&out->scatter[0], ssum[0]);
    atomicAdd(&out->scatter[1], ssum[1]);
    atomicAdd(&out->hom_direct[0], hd[0]);
    atomicAdd(&out->hom_direct[1], hd[1]);
    atomicAdd(&out->hom_background[0], hb[0]);
    atomicAdd(&out->hom_background[1], hb[1]);
    atomicAdd(&out->hom_scatter[0], hs[0]);
    atomicAdd(&out->hom_scatter[1], hs[1]);
    atomicAdd(&out->transmittance[0], trs[0]);
    atomicAdd(&out->transmittance[1], trs[1]);
    atomicAdd(&out->step_transmittance[0], strs[0]);
    atomicAdd(&out->step_transmittance[1], strs[1]);
    atomicAdd(&out->analog_direct[0], adsum[0]);
    atomicAdd(&out->analog_direct[1], adsum[1]);
    atomicAdd(&out->analog_background[0], absum[0]);
    atomicAdd(&out->analog_background[1], absum[1]);
    atomicAdd(&out->analog_scatter[0], assump[0]);
    atomicAdd(&out->analog_scatter[1], assump[1]);
    atomicAdd(&out->count, done);
}

int main() {
    constexpr int kBlocks = 256;
    constexpr int kThreads = 256;
    constexpr int kSamplesPerThread = 64;
    Accum* d_acc = nullptr;
    if (cudaMalloc(&d_acc, sizeof(Accum)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        return 1;
    }
    cudaMemset(d_acc, 0, sizeof(Accum));
    volume_transport_kernel<<<kBlocks, kThreads>>>(d_acc, kSamplesPerThread);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::fprintf(stderr, "kernel failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    Accum acc{};
    cudaMemcpy(&acc, d_acc, sizeof(Accum), cudaMemcpyDeviceToHost);
    cudaFree(d_acc);

    const double st[2] = {2.0, 0.6};
    const double ss[2] = {0.5, 0.5};
    const double L = 1.4;
    const double n = static_cast<double>(acc.count);
    bool ok = n > 0.0;
    for (int c = 0; c < 2; ++c) {
        const double bg_exact = std::exp(-st[c] * L);
        const double sc_exact = ss[c] * (1.0 - bg_exact) / st[c];
        const double bg = acc.background[c] / n;
        const double sc = acc.scatter[c] / n;
        const double dir = acc.direct[c] / n;
        const double e_bg = std::abs(bg - bg_exact) / bg_exact;
        const double e_sc = std::abs(sc - sc_exact) / sc_exact;
        const double e_dir = std::abs(dir - sc_exact) / sc_exact;
        const double hdir = acc.hom_direct[c] / n;
        const double hbg = acc.hom_background[c] / n;
        const double hsc = acc.hom_scatter[c] / n;
        const double tr = acc.transmittance[c] / n;
        const double e_hbg = std::abs(hbg - bg_exact) / bg_exact;
        const double e_hsc = std::abs(hsc - sc_exact) / sc_exact;
        const double e_hdir = std::abs(hdir - sc_exact) / sc_exact;
        const double e_tr = std::abs(tr - bg_exact) / bg_exact;
        std::printf("ch%d het: direct %.5f (%.2f%%) bg %.5f (%.2f%%) scatter %.5f (%.2f%%)\n",
                    c, dir, e_dir * 100.0, bg, e_bg * 100.0, sc, e_sc * 100.0);
        std::printf("ch%d hom: direct %.5f (%.2f%%) bg %.5f (%.2f%%) scatter %.5f (%.2f%%) T %.5f (%.2f%%)\n",
                    c, hdir, e_hdir * 100.0, hbg, e_hbg * 100.0, hsc, e_hsc * 100.0, tr, e_tr * 100.0);
        const double ast = (c == 0) ? 0.9 : 0.8;
        const double ass = (c == 0) ? 0.5 : 0.45;
        const double a_bg_exact = std::exp(-ast * L);
        const double a_sc_exact = ass * (1.0 - a_bg_exact) / ast;
        const double adir = acc.analog_direct[c] / n;
        const double abg = acc.analog_background[c] / n;
        const double asc = acc.analog_scatter[c] / n;
        const double e_adir = std::abs(adir - a_sc_exact) / a_sc_exact;
        const double e_abg = std::abs(abg - a_bg_exact) / a_bg_exact;
        const double e_asc = std::abs(asc - a_sc_exact) / a_sc_exact;
        std::printf("ch%d analog: direct %.5f (%.2f%%) bg %.5f (%.2f%%) scatter %.5f (%.2f%%)\n",
                    c, adir, e_adir * 100.0, abg, e_abg * 100.0, asc, e_asc * 100.0);
        // 4M samples, generous 3% gate to avoid flaky fails while still catching
        // ordering/weight mistakes (which cause 20%+ or biased channel errors).
        ok = ok && e_bg < 0.03 && e_sc < 0.03 && e_dir < 0.03 &&
             e_hbg < 0.03 && e_hsc < 0.03 && e_hdir < 0.03 && e_tr < 0.03 &&
             e_adir < 0.03 && e_abg < 0.03 && e_asc < 0.03;
    }
    const double step_t[2] = {std::exp(-(4.0 * 0.7 + 0.8 * 0.7)), std::exp(-(1.2 * 0.7 + 0.4 * 0.7))};
    for (int c = 0; c < 2; ++c) {
        const double got = acc.step_transmittance[c] / n;
        const double err = std::abs(got - step_t[c]) / step_t[c];
        std::printf("step ch%d UC transmittance %.5f (err %.2f%%)\n", c, got, err * 100.0);
        ok = ok && err < 0.03;
    }
    std::printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
