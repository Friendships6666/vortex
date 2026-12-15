#include <optix.h>
#include <cuda_runtime.h>

#ifdef VORTEX_HAS_NANOVDB
#include <nanovdb/NanoVDB.h>
#include <nanovdb/math/SampleFromVoxels.h>
#endif

#include <openpbr_vec_cuda.hpp>
#include <openpbr_adapter.hpp>
#include <vortex/gpu_scene.hpp>

extern "C" {
__constant__ vortex::gpu::LaunchParams params;
}

namespace {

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

__device__ __forceinline__ float sobol_sample(unsigned int index, unsigned int dim, unsigned int pixel_seed) {
    unsigned int v = __brev(laine_karras_perm(index, pixel_seed ^ (dim * 0x9E3779B9U)));
    v = laine_karras_perm(v, pixel_seed + dim * 0x85EBCA6BU);
    v = __brev(v);
    return static_cast<float>(v >> 8U) * (1.0f / 16777216.0f);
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
    const std::uint32_t sampler_kind,
    const std::uint32_t sample_idx,
    const std::uint32_t dim,
    const unsigned int pixel_seed,
    unsigned int& rng_state) {
    if (sampler_kind == 1U) {
        return sobol_sample(sample_idx, dim, pixel_seed);
    }
    if (sampler_kind == 2U) {
        return halton_sample(sample_idx, dim, pixel_seed);
    }
    return rand_float(rng_state);
}

__device__ __forceinline__ vec3 heatmap_color(const float t_in) {
    const float t = clamp(t_in, 0.0f, 1.0f);
    const vec3 c0(0.10f, 0.15f, 0.55f);
    const vec3 c1(0.10f, 0.75f, 0.75f);
    const vec3 c2(0.95f, 0.85f, 0.15f);
    const vec3 c3(0.95f, 0.15f, 0.10f);
    if (t < 0.33f) return c0 * (1.0f - t / 0.33f) + c1 * (t / 0.33f);
    if (t < 0.66f) return c1 * (1.0f - (t - 0.33f) / 0.33f) + c2 * ((t - 0.33f) / 0.33f);
    return c2 * (1.0f - (t - 0.66f) / 0.34f) + c3 * ((t - 0.66f) / 0.34f);
}

__device__ __forceinline__ vec2 load_vec2(const std::uint64_t ptr, const std::uint32_t idx) {
    const float* p = reinterpret_cast<const float*>(ptr) + static_cast<std::size_t>(idx) * 2U;
    return vec2(p[0], p[1]);
}

__device__ __forceinline__ vec3 load_vec3(const std::uint64_t ptr, const std::uint32_t idx) {
    const float* p = reinterpret_cast<const float*>(ptr) + static_cast<std::size_t>(idx) * 3U;
    return vec3(p[0], p[1], p[2]);
}

__device__ __forceinline__ vec4 load_vec4(const std::uint64_t ptr, const std::uint32_t idx) {
    const float* p = reinterpret_cast<const float*>(ptr) + static_cast<std::size_t>(idx) * 4U;
    return vec4(p[0], p[1], p[2], p[3]);
}

struct HitUvContext {
    std::uint32_t inst_idx;
    std::uint32_t prim_idx;
    float bary_u;
    float bary_v;
    bool has_tangent;
    vec4 world_tangent;
    float world_footprint;
    float uv_per_world;
};

__device__ __forceinline__ vec3 triangle_geometric_normal(const HitUvContext& ctx) {
    using namespace vortex::gpu;
    const auto* instances = reinterpret_cast<const GpuRenderInstance*>(params.scene.instances);
    const auto* meshes = reinterpret_cast<const GpuGeometryMesh*>(params.scene.meshes);
    const auto& inst = instances[ctx.inst_idx];
    const auto& mesh = meshes[inst.mesh_index];
    const auto* indices = reinterpret_cast<const std::uint32_t*>(mesh.indices_ptr) + ctx.prim_idx * 3U;
    const vec3 p = load_vec3(mesh.positions_ptr, indices[0]);
    const float* m = inst.transform_row_major;
    const auto transform = [m](vec3 v) {
        return vec3(dot(vec3(m[0], m[1], m[2]), v), dot(vec3(m[4], m[5], m[6]), v),
                    dot(vec3(m[8], m[9], m[10]), v));
    };
    const vec3 face = cross(transform(load_vec3(mesh.positions_ptr, indices[1]) - p),
                            transform(load_vec3(mesh.positions_ptr, indices[2]) - p));
    // Keep the authored front side when the node transform reverses winding.
    const bool mirrored = dot(vec3(m[0], m[1], m[2]),
                              cross(vec3(m[4], m[5], m[6]), vec3(m[8], m[9], m[10]))) < 0.0f;
    return normalize(mirrored ? -face : face);
}

// For opaque surfaces, keep the specular axis above the actual triangle.
// Solve on the arc toward Ng; a view-facing shading normal alone is insufficient.
__device__ __forceinline__ vec3 keep_reflection_above_surface(const vec3 n, const vec3 ng, const vec3 view) {
    const float limit = fminf(0.9f * fmaxf(dot(ng, view), 0.0f), 0.01f);
    if (dot(n, ng) > 0.0f && dot(reflect(-view, n), ng) >= limit) return n;
    vec3 good = ng;
    vec3 bad = dot(n, ng) > 0.0f ? n : normalize(n - ng * dot(n, ng));
    if (dot(bad, bad) < 0.5f) return ng;
    #pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        const vec3 mid = normalize(good + bad);
        if (dot(reflect(-view, mid), ng) >= limit) good = mid;
        else bad = mid;
    }
    return good;
}

__device__ __forceinline__ vec2 compute_hit_uv(const HitUvContext& ctx, const std::uint32_t uv_set) {
    using namespace vortex::gpu;
    const auto* instances = reinterpret_cast<const GpuRenderInstance*>(params.scene.instances);
    const auto* meshes = reinterpret_cast<const GpuGeometryMesh*>(params.scene.meshes);
    const GpuGeometryMesh& mesh = meshes[instances[ctx.inst_idx].mesh_index];
    if (mesh.uv_sets_ptr == 0ULL || mesh.uv_set_count == 0U) {
        return vec2(ctx.bary_u, ctx.bary_v);
    }
    const std::uint32_t set = (uv_set < mesh.uv_set_count) ? uv_set : 0U;
    const std::uint32_t base = set * mesh.vertex_count;
    const auto* indices = reinterpret_cast<const std::uint32_t*>(mesh.indices_ptr);
    const std::uint32_t i0 = indices[ctx.prim_idx * 3U + 0U];
    const std::uint32_t i1 = indices[ctx.prim_idx * 3U + 1U];
    const std::uint32_t i2 = indices[ctx.prim_idx * 3U + 2U];
    const vec2 uv0 = load_vec2(mesh.uv_sets_ptr, base + i0);
    const vec2 uv1 = load_vec2(mesh.uv_sets_ptr, base + i1);
    const vec2 uv2 = load_vec2(mesh.uv_sets_ptr, base + i2);
    const float w = 1.0f - ctx.bary_u - ctx.bary_v;
    return uv0 * w + uv1 * ctx.bary_u + uv2 * ctx.bary_v;
}

__device__ __forceinline__ vec4 compute_hit_vertex_color(const HitUvContext& ctx) {
    using namespace vortex::gpu;
    const auto* instances = reinterpret_cast<const GpuRenderInstance*>(params.scene.instances);
    const auto* meshes = reinterpret_cast<const GpuGeometryMesh*>(params.scene.meshes);
    const GpuGeometryMesh& mesh = meshes[instances[ctx.inst_idx].mesh_index];
    if (mesh.colors_ptr == 0ULL || mesh.color_count != mesh.vertex_count) {
        return vec4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    const auto* indices = reinterpret_cast<const std::uint32_t*>(mesh.indices_ptr);
    const std::uint32_t i0 = indices[ctx.prim_idx * 3U + 0U];
    const std::uint32_t i1 = indices[ctx.prim_idx * 3U + 1U];
    const std::uint32_t i2 = indices[ctx.prim_idx * 3U + 2U];
    const vec4 c0 = load_vec4(mesh.colors_ptr, i0);
    const vec4 c1 = load_vec4(mesh.colors_ptr, i1);
    const vec4 c2 = load_vec4(mesh.colors_ptr, i2);
    const float w = 1.0f - ctx.bary_u - ctx.bary_v;
    return vec4(
        c0.x * w + c1.x * ctx.bary_u + c2.x * ctx.bary_v,
        c0.y * w + c1.y * ctx.bary_u + c2.y * ctx.bary_v,
        c0.z * w + c1.z * ctx.bary_u + c2.z * ctx.bary_v,
        c0.w * w + c1.w * ctx.bary_u + c2.w * ctx.bary_v);
}

__device__ __forceinline__ vec4 transform_tangent(const float* m, const vec3 local_t, const float local_w) {
    const vec3 x(m[0], m[1], m[2]);
    const vec3 y(m[4], m[5], m[6]);
    const vec3 z(m[8], m[9], m[10]);
    const vec3 world_t = normalize(vec3(dot(x, local_t), dot(y, local_t), dot(z, local_t)));
    // N uses the inverse transpose, while T uses the linear object-to-world map.
    // A reflection (negative determinant) reverses the orientation of their frame.
    const bool mirrored = dot(x, cross(y, z)) < 0.0f;
    return vec4(world_t, (local_w < 0.0f) != mirrored ? -1.0f : 1.0f);
}

__device__ __forceinline__ HitUvContext make_hit_uv_context(
    const std::uint32_t inst_idx,
    const std::uint32_t prim_idx,
    const float bary_u,
    const float bary_v,
    const float world_footprint = 0.0f) {
    using namespace vortex::gpu;
    HitUvContext ctx{};
    ctx.inst_idx = inst_idx;
    ctx.prim_idx = prim_idx;
    ctx.bary_u = bary_u;
    ctx.bary_v = bary_v;
    ctx.world_footprint = world_footprint;

    const auto* instances = reinterpret_cast<const GpuRenderInstance*>(params.scene.instances);
    const auto* meshes = reinterpret_cast<const GpuGeometryMesh*>(params.scene.meshes);
    const GpuRenderInstance& inst = instances[inst_idx];
    const GpuGeometryMesh& mesh = meshes[inst.mesh_index];
    const auto* indices = reinterpret_cast<const std::uint32_t*>(mesh.indices_ptr);
    const std::uint32_t i0 = indices[prim_idx * 3U + 0U];
    const std::uint32_t i1 = indices[prim_idx * 3U + 1U];
    const std::uint32_t i2 = indices[prim_idx * 3U + 2U];

    if (world_footprint > 0.0f && params.scene.anti_aliasing.enable_ray_cones != 0U &&
        mesh.positions_ptr != 0ULL && mesh.uv_sets_ptr != 0ULL && mesh.uv_set_count > 0U) {
        const vec3 p0 = load_vec3(mesh.positions_ptr, i0);
        const vec3 p1 = load_vec3(mesh.positions_ptr, i1);
        const vec3 p2 = load_vec3(mesh.positions_ptr, i2);
        const float* m = inst.transform_row_major;
        const auto xform = [m](const vec3 v) {
            return vec3(dot(vec3(m[0], m[1], m[2]), v), dot(vec3(m[4], m[5], m[6]), v),
                        dot(vec3(m[8], m[9], m[10]), v));
        };
        const float world_area = length(cross(xform(p1 - p0), xform(p2 - p0)));
        const vec2 uv0 = load_vec2(mesh.uv_sets_ptr, i0);
        const vec2 uv1 = load_vec2(mesh.uv_sets_ptr, i1);
        const vec2 uv2 = load_vec2(mesh.uv_sets_ptr, i2);
        const vec2 d1 = uv1 - uv0;
        const vec2 d2 = uv2 - uv0;
        const float uv_area = fabsf(d1.x * d2.y - d1.y * d2.x);
        if (world_area > 1.0e-12f && uv_area > 1.0e-12f) {
            ctx.uv_per_world = sqrtf(uv_area / world_area);
        }
    }

    if (mesh.tangents_ptr != 0ULL && mesh.tangent_count == mesh.vertex_count) {
        const vec4 t0 = load_vec4(mesh.tangents_ptr, i0);
        const vec4 t1 = load_vec4(mesh.tangents_ptr, i1);
        const vec4 t2 = load_vec4(mesh.tangents_ptr, i2);
        const float w = 1.0f - bary_u - bary_v;
        const vec3 local_t(
            t0.x * w + t1.x * bary_u + t2.x * bary_v,
            t0.y * w + t1.y * bary_u + t2.y * bary_v,
            t0.z * w + t1.z * bary_u + t2.z * bary_v);
        ctx.world_tangent = transform_tangent(inst.transform_row_major, local_t, t0.w);
        ctx.has_tangent = true;
    }
    return ctx;
}

__device__ __forceinline__ bool sample_texture_rgba(
    const vortex::gpu::GpuTextureBinding& tb,
    const HitUvContext& ctx,
    float4& out_val) {
    if (tb.texture_index >= params.scene.texture_count) {
        return false;
    }
    const auto* textures = reinterpret_cast<const vortex::gpu::GpuTextureHandle*>(params.scene.textures);
    const auto& tex = textures[tb.texture_index];
    if (tex.cuda_texture_object == 0ULL) {
        return false;
    }
    const vec2 uv = compute_hit_uv(ctx, tb.uv_set);
    const float su = uv.x * tb.uv_scale[0];
    const float sv = uv.y * tb.uv_scale[1];
    float ru = su;
    float rv = sv;
    if (tb.uv_rotation != 0.0f) {
        const float c = cosf(tb.uv_rotation);
        const float s = sinf(tb.uv_rotation);
        ru = su * c - sv * s;
        rv = su * s + sv * c;
    }
    ru += tb.uv_offset[0];
    rv += tb.uv_offset[1];
    if (ctx.world_footprint > 0.0f && ctx.uv_per_world > 0.0f &&
        params.scene.anti_aliasing.enable_ray_cones != 0U) {
        const float tex_dim = static_cast<float>(max(tex.width, tex.height));
        const float uv_fp = ctx.world_footprint * ctx.uv_per_world * fmaxf(fabsf(tb.uv_scale[0]), fabsf(tb.uv_scale[1]));
        const float lod = fmaxf(0.0f, log2f(fmaxf(uv_fp * tex_dim, 1.0f)) + params.scene.anti_aliasing.mip_bias);
        out_val = tex2DLod<float4>(static_cast<cudaTextureObject_t>(tex.cuda_texture_object), ru, rv, lod);
    } else {
        out_val = tex2D<float4>(static_cast<cudaTextureObject_t>(tex.cuda_texture_object), ru, rv);
    }
    out_val.x *= tb.factor[0];
    out_val.y *= tb.factor[1];
    out_val.z *= tb.factor[2];
    out_val.w *= tb.factor[3];
    return true;
}

__device__ __forceinline__ float pick_channel(const float4 v, const std::uint32_t ch) {
    switch (ch) {
        case 1U: return v.y;
        case 2U: return v.z;
        case 3U: return v.w;
        default: return v.x;
    }
}

__device__ __forceinline__ vec3 perturb_normal(
    const vec3 base_n,
    const HitUvContext& ctx,
    const float4 tex_val,
    const float scale = 1.0f) {
    const vec3 n_ts = normalize(vec3(
        (tex_val.x * 2.0f - 1.0f) * scale,
        (tex_val.y * 2.0f - 1.0f) * scale,
        fmaxf(tex_val.z * 2.0f - 1.0f, 0.05f)));
    if (ctx.has_tangent) {
        const vec3 n = normalize(base_n);
        const vec3 t_raw(ctx.world_tangent.x, ctx.world_tangent.y, ctx.world_tangent.z);
        // Interpolation and instance scaling can leave T non-orthogonal to N.
        const vec3 t_plane = t_raw - n * dot(n, t_raw);
        const float len2 = dot(t_plane, t_plane);
        if (!(len2 > 1.0e-12f)) return n;
        const vec3 t = t_plane * rsqrtf(len2);
        const vec3 b = cross(n, t) * ctx.world_tangent.w;
        return normalize(t * n_ts.x + b * n_ts.y + n * n_ts.z);
    }
    const auto basis = vortex::device::openpbr_make_basis_from_normal(base_n);
    return normalize(vortex::device::openpbr_to_world(basis, n_ts));
}

__device__ __forceinline__ vortex::gpu::GpuOpenPbrShader evaluate_openpbr_textures(
    vortex::gpu::GpuOpenPbrShader s,
    const HitUvContext& ctx,
    vec3& inout_normal,
    vec3& inout_coat_normal,
    float& out_base_alpha,
    float& out_ao) {
    out_base_alpha = 1.0f;
    out_ao = 1.0f;
    float4 tex_val{};
    if (sample_texture_rgba(s.base_weight_tex, ctx, tex_val)) {
        s.base_weight = pick_channel(tex_val, s.base_weight_tex.channel);
    }
    if (sample_texture_rgba(s.base_color_tex, ctx, tex_val)) {
        s.base_color[0] = tex_val.x;
        s.base_color[1] = tex_val.y;
        s.base_color[2] = tex_val.z;
        out_base_alpha = tex_val.w;
    }
    if (sample_texture_rgba(s.base_metalness_tex, ctx, tex_val)) {
        s.base_metalness = pick_channel(tex_val, s.base_metalness_tex.channel);
    }
    if (sample_texture_rgba(s.specular_weight_tex, ctx, tex_val)) {
        s.specular_weight = pick_channel(tex_val, s.specular_weight_tex.channel);
    }
    if (sample_texture_rgba(s.specular_color_tex, ctx, tex_val)) {
        s.specular_color[0] = tex_val.x;
        s.specular_color[1] = tex_val.y;
        s.specular_color[2] = tex_val.z;
    }
    if (sample_texture_rgba(s.specular_roughness_tex, ctx, tex_val)) {
        s.specular_roughness = pick_channel(tex_val, s.specular_roughness_tex.channel);
    }
    if (sample_texture_rgba(s.coat_weight_tex, ctx, tex_val)) {
        s.coat_weight = pick_channel(tex_val, s.coat_weight_tex.channel);
    }
    if (sample_texture_rgba(s.coat_roughness_tex, ctx, tex_val)) {
        s.coat_roughness = pick_channel(tex_val, s.coat_roughness_tex.channel);
    }
    if (sample_texture_rgba(s.fuzz_weight_tex, ctx, tex_val)) {
        s.fuzz_weight = pick_channel(tex_val, s.fuzz_weight_tex.channel);
    }
    if (sample_texture_rgba(s.fuzz_color_tex, ctx, tex_val)) {
        s.fuzz_color[0] = tex_val.x;
        s.fuzz_color[1] = tex_val.y;
        s.fuzz_color[2] = tex_val.z;
    }
    if (sample_texture_rgba(s.fuzz_roughness_tex, ctx, tex_val)) {
        s.fuzz_roughness = pick_channel(tex_val, s.fuzz_roughness_tex.channel);
    }
    if (sample_texture_rgba(s.transmission_weight_tex, ctx, tex_val)) {
        s.transmission_weight = pick_channel(tex_val, s.transmission_weight_tex.channel);
    }
    if (sample_texture_rgba(s.transmission_color_tex, ctx, tex_val)) {
        s.transmission_color[0] = tex_val.x;
        s.transmission_color[1] = tex_val.y;
        s.transmission_color[2] = tex_val.z;
    }
    if (sample_texture_rgba(s.thin_film_weight_tex, ctx, tex_val)) {
        s.thin_film_weight = pick_channel(tex_val, s.thin_film_weight_tex.channel);
    }
    if (sample_texture_rgba(s.thin_film_thickness_tex, ctx, tex_val)) {
        s.thin_film_thickness = pick_channel(tex_val, s.thin_film_thickness_tex.channel);
    }
    if (sample_texture_rgba(s.emission_color_tex, ctx, tex_val)) {
        s.emission_color[0] = tex_val.x;
        s.emission_color[1] = tex_val.y;
        s.emission_color[2] = tex_val.z;
    }
    if (sample_texture_rgba(s.normal_map_tex, ctx, tex_val)) {
        inout_normal = perturb_normal(inout_normal, ctx, tex_val, s.normal_scale);
    }
    if (sample_texture_rgba(s.coat_normal_map_tex, ctx, tex_val)) {
        inout_coat_normal = perturb_normal(inout_coat_normal, ctx, tex_val, s.coat_normal_scale);
    } else {
        inout_coat_normal = inout_normal;
    }
    if (sample_texture_rgba(s.occlusion_map_tex, ctx, tex_val)) {
        const float raw_ao = pick_channel(tex_val, s.occlusion_map_tex.channel);
        out_ao = 1.0f + s.occlusion_strength * (raw_ao - 1.0f);
    }
    if (sample_texture_rgba(s.diffuse_transmission_weight_tex, ctx, tex_val)) {
        s.diffuse_transmission_weight = pick_channel(tex_val, s.diffuse_transmission_weight_tex.channel);
    }
    if (sample_texture_rgba(s.diffuse_transmission_color_tex, ctx, tex_val)) {
        s.diffuse_transmission_color[0] = tex_val.x;
        s.diffuse_transmission_color[1] = tex_val.y;
        s.diffuse_transmission_color[2] = tex_val.z;
    }
    return s;
}

__device__ __forceinline__ vortex::gpu::GpuOpenPbrShader blend_openpbr(
    const vortex::gpu::GpuOpenPbrShader& a,
    const vortex::gpu::GpuOpenPbrShader& b,
    const float t) {
    const float u = 1.0f - t;
    auto mix3 = [&](float* dst, const float* p, const float* q) {
        dst[0] = p[0] * u + q[0] * t;
        dst[1] = p[1] * u + q[1] * t;
        dst[2] = p[2] * u + q[2] * t;
    };
    vortex::gpu::GpuOpenPbrShader out{};
    out.base_weight = a.base_weight * u + b.base_weight * t;
    mix3(out.base_color, a.base_color, b.base_color);
    out.base_diffuse_roughness = a.base_diffuse_roughness * u + b.base_diffuse_roughness * t;
    out.base_metalness = a.base_metalness * u + b.base_metalness * t;

    out.subsurface_weight = a.subsurface_weight * u + b.subsurface_weight * t;
    mix3(out.subsurface_color, a.subsurface_color, b.subsurface_color);
    out.subsurface_radius = a.subsurface_radius * u + b.subsurface_radius * t;
    mix3(out.subsurface_radius_scale, a.subsurface_radius_scale, b.subsurface_radius_scale);
    out.subsurface_scatter_anisotropy = a.subsurface_scatter_anisotropy * u + b.subsurface_scatter_anisotropy * t;

    out.specular_weight = a.specular_weight * u + b.specular_weight * t;
    mix3(out.specular_color, a.specular_color, b.specular_color);
    out.specular_roughness = a.specular_roughness * u + b.specular_roughness * t;
    out.specular_roughness_anisotropy = a.specular_roughness_anisotropy * u + b.specular_roughness_anisotropy * t;
    out.specular_ior = a.specular_ior * u + b.specular_ior * t;
    out.specular_anisotropy_rotation = a.specular_anisotropy_rotation * u + b.specular_anisotropy_rotation * t;

    out.coat_weight = a.coat_weight * u + b.coat_weight * t;
    mix3(out.coat_color, a.coat_color, b.coat_color);
    out.coat_roughness = a.coat_roughness * u + b.coat_roughness * t;
    out.coat_roughness_anisotropy = a.coat_roughness_anisotropy * u + b.coat_roughness_anisotropy * t;
    out.coat_ior = a.coat_ior * u + b.coat_ior * t;
    out.coat_darkening = a.coat_darkening * u + b.coat_darkening * t;
    out.coat_anisotropy_rotation = a.coat_anisotropy_rotation * u + b.coat_anisotropy_rotation * t;

    out.fuzz_weight = a.fuzz_weight * u + b.fuzz_weight * t;
    mix3(out.fuzz_color, a.fuzz_color, b.fuzz_color);
    out.fuzz_roughness = a.fuzz_roughness * u + b.fuzz_roughness * t;

    out.transmission_weight = a.transmission_weight * u + b.transmission_weight * t;
    mix3(out.transmission_color, a.transmission_color, b.transmission_color);
    out.transmission_depth = a.transmission_depth * u + b.transmission_depth * t;
    mix3(out.transmission_scatter, a.transmission_scatter, b.transmission_scatter);
    out.transmission_scatter_anisotropy = a.transmission_scatter_anisotropy * u + b.transmission_scatter_anisotropy * t;
    out.transmission_dispersion_scale = a.transmission_dispersion_scale * u + b.transmission_dispersion_scale * t;
    out.transmission_dispersion_abbe_number = a.transmission_dispersion_abbe_number * u + b.transmission_dispersion_abbe_number * t;

    out.thin_film_weight = a.thin_film_weight * u + b.thin_film_weight * t;
    out.thin_film_thickness = a.thin_film_thickness * u + b.thin_film_thickness * t;
    out.thin_film_ior = a.thin_film_ior * u + b.thin_film_ior * t;

    out.emission_luminance = a.emission_luminance * u + b.emission_luminance * t;
    mix3(out.emission_color, a.emission_color, b.emission_color);

    out.geometry_opacity = a.geometry_opacity * u + b.geometry_opacity * t;
    out.geometry_thin_walled = (t < 0.5f) ? a.geometry_thin_walled : b.geometry_thin_walled;
    out.normal_scale = a.normal_scale * u + b.normal_scale * t;
    out.coat_normal_scale = a.coat_normal_scale * u + b.coat_normal_scale * t;
    out.occlusion_strength = a.occlusion_strength * u + b.occlusion_strength * t;
    out.alpha_mode = (t < 0.5f) ? a.alpha_mode : b.alpha_mode;
    out.alpha_cutoff = a.alpha_cutoff * u + b.alpha_cutoff * t;
    out.double_sided = (t < 0.5f) ? a.double_sided : b.double_sided;
    out.unlit = (t < 0.5f) ? a.unlit : b.unlit;
    out.diffuse_transmission_weight = a.diffuse_transmission_weight * u + b.diffuse_transmission_weight * t;
    mix3(out.diffuse_transmission_color, a.diffuse_transmission_color, b.diffuse_transmission_color);
    return out;
}

__device__ __forceinline__ vortex::gpu::GpuOpenPbrShader fetch_openpbr_by_header(
    const std::uint32_t header_idx,
    const vortex::gpu::GpuShaderHeader* headers,
    const vortex::gpu::GpuOpenPbrShader* openpbrs) {
    using namespace vortex::gpu;
    if (header_idx >= params.scene.shader_header_count) {
        return GpuOpenPbrShader{};
    }
    const GpuShaderHeader& hdr = headers[header_idx];
    if (hdr.kind == GpuShaderKind::OpenPbr && hdr.parameter_offset < params.scene.openpbr_shader_count) {
        return openpbrs[hdr.parameter_offset];
    }
    return GpuOpenPbrShader{};
}

__device__ __forceinline__ vortex::gpu::GpuShaderHeader resolve_hit_shader_header(const HitUvContext& ctx) {
    using namespace vortex::gpu;
    const auto* instances = reinterpret_cast<const GpuRenderInstance*>(params.scene.instances);
    const auto* slices = reinterpret_cast<const GpuMeshSlice*>(params.scene.slices);
    const auto* profiles = reinterpret_cast<const GpuArtProfile*>(params.scene.art_profiles);
    const auto* headers = reinterpret_cast<const GpuShaderHeader*>(params.scene.shader_headers);

    const GpuRenderInstance& inst = instances[ctx.inst_idx];
    std::uint32_t profile_idx = 0xFFFFFFFFU;
    for (std::uint32_t i = 0; i < inst.slice_count; ++i) {
        const GpuMeshSlice& s = slices[inst.slice_offset + i];
        if (ctx.prim_idx >= s.first_triangle && ctx.prim_idx < s.first_triangle + s.triangle_count) {
            profile_idx = s.art_profile_idx;
            break;
        }
    }
    if (profile_idx == 0xFFFFFFFFU && inst.slice_count > 0U) {
        profile_idx = slices[inst.slice_offset].art_profile_idx;
    }
    if (profile_idx >= params.scene.art_profile_count) {
        return GpuShaderHeader{};
    }
    const GpuArtProfile& prof = profiles[profile_idx];
    if (prof.surface_header_idx >= params.scene.shader_header_count) {
        return GpuShaderHeader{};
    }
    return headers[prof.surface_header_idx];
}

__device__ __forceinline__ vortex::gpu::GpuAnimeShader resolve_anime_shader(
    const HitUvContext& ctx,
    const std::uint32_t param_offset,
    vec3& inout_normal,
    float& out_base_alpha) {
    using namespace vortex::gpu;
    out_base_alpha = 1.0f;
    const auto* animes = reinterpret_cast<const GpuAnimeShader*>(params.scene.anime_shaders);
    if (param_offset >= params.scene.anime_shader_count) {
        return GpuAnimeShader{};
    }
    GpuAnimeShader s = animes[param_offset];
    float4 tex_val{};
    if (sample_texture_rgba(s.base_color_tex, ctx, tex_val)) {
        s.base_color[0] = tex_val.x; s.base_color[1] = tex_val.y; s.base_color[2] = tex_val.z;
        out_base_alpha = tex_val.w;
    }
    if (sample_texture_rgba(s.shadow_color_tex, ctx, tex_val)) {
        s.shadow_color[0] = tex_val.x; s.shadow_color[1] = tex_val.y; s.shadow_color[2] = tex_val.z;
    }
    if (sample_texture_rgba(s.deep_shadow_color_tex, ctx, tex_val)) {
        s.deep_shadow_color[0] = tex_val.x; s.deep_shadow_color[1] = tex_val.y; s.deep_shadow_color[2] = tex_val.z;
    }
    if (sample_texture_rgba(s.threshold_tex, ctx, tex_val)) {
        s.threshold = tex_val.x;
    }
    if (sample_texture_rgba(s.metalness_tex, ctx, tex_val)) {
        s.metalness = tex_val.x;
    }
    if (sample_texture_rgba(s.roughness_tex, ctx, tex_val)) {
        s.roughness = tex_val.x;
    }
    if (sample_texture_rgba(s.emission_color_tex, ctx, tex_val)) {
        s.emission_color[0] = tex_val.x; s.emission_color[1] = tex_val.y; s.emission_color[2] = tex_val.z;
    }
    if (sample_texture_rgba(s.normal_map_tex, ctx, tex_val)) {
        inout_normal = perturb_normal(inout_normal, ctx, tex_val);
    }
    return s;
}

__device__ __forceinline__ float smoothstep_f(float edge0, float edge1, float x) {
    const float t = clamp((x - edge0) / fmaxf(edge1 - edge0, 1.0e-5f), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ vec3 eval_anime_light(
    const vortex::gpu::GpuAnimeShader& anime,
    const HitUvContext& ctx,
    const vec3& normal,
    const vec3& view_dir,
    const vec3& L,
    const vec3& light_radiance,
    const bool visible) {
    const float ndl_raw = dot(normal, L);
    const float half_lambert = ndl_raw * 0.5f + 0.5f;
    const float lit_metric = visible ? half_lambert : fminf(half_lambert, anime.threshold * 0.45f);

    const vec3 base_c(anime.base_color[0], anime.base_color[1], anime.base_color[2]);
    const vec3 shd_c(anime.shadow_color[0], anime.shadow_color[1], anime.shadow_color[2]);
    const vec3 dshd_c(anime.deep_shadow_color[0], anime.deep_shadow_color[1], anime.deep_shadow_color[2]);

    vec3 cel_col(0.0f);
    float4 ramp_texel{};
    if (anime.ramp_tex.texture_index != 0xFFFFFFFFU &&
        sample_texture_rgba(anime.ramp_tex, ctx, ramp_texel)) {
        cel_col = base_c * vec3(ramp_texel.x, ramp_texel.y, ramp_texel.z);
    } else {
        const float w_lit = smoothstep_f(
            anime.threshold - anime.shadow_softness,
            anime.threshold + anime.shadow_softness,
            lit_metric);
        const float w_mid = smoothstep_f(
            anime.deep_shadow_threshold - anime.shadow_softness,
            anime.deep_shadow_threshold + anime.shadow_softness,
            lit_metric);
        const vec3 shadow_mix = dshd_c * (1.0f - w_mid) + shd_c * w_mid;
        cel_col = shadow_mix * (1.0f - w_lit) + base_c * w_lit;
    }

    // SSS warm terminator bleed
    if (anime.sss_intensity > 0.0f && anime.sss_width > 1.0e-4f) {
        const float dist_term = (lit_metric - anime.threshold) / anime.sss_width;
        const float sss_band = expf(-dist_term * dist_term) * (visible ? 1.0f : 0.35f);
        cel_col += vec3(anime.sss_color[0], anime.sss_color[1], anime.sss_color[2]) * (anime.sss_intensity * sss_band);
    }

    // Stylized Specular / Hair Angel Ring / Hybrid PBR Metal
    vec3 spec_col(0.0f);
    if (visible && ndl_raw > 0.0f && anime.specular_intensity > 0.0f) {
        const vec3 H = normalize(L + view_dir);
        float spec_mask = 0.0f;
        if (anime.enable_hair_angel_ring != 0U) {
            const vec3 fallback_t = (fabsf(normal.y) < 0.99f)
                ? normalize(cross(vec3(0.0f, 1.0f, 0.0f), normal))
                : normalize(cross(vec3(0.0f, 0.0f, 1.0f), normal));
            const vec3 tangent = ctx.has_tangent
                ? normalize(vec3(ctx.world_tangent.x, ctx.world_tangent.y, ctx.world_tangent.z))
                : fallback_t;
            const vec3 bitangent = normalize(cross(normal, tangent));
            const vec3 shifted_t = normalize(bitangent + normal * anime.hair_ring_shift);
            const float t_dot_h = dot(shifted_t, H);
            const float ring = sqrtf(fmaxf(0.0f, 1.0f - t_dot_h * t_dot_h));
            spec_mask = smoothstep_f(
                1.0f - anime.hair_ring_width - anime.specular_softness,
                1.0f - anime.hair_ring_width + anime.specular_softness,
                ring);
        } else {
            const float ndh = fmaxf(dot(normal, H), 0.0f);
            const float cutoff = 1.0f - anime.specular_size * (0.2f + 0.8f * anime.roughness);
            spec_mask = smoothstep_f(
                cutoff - anime.specular_softness,
                cutoff + anime.specular_softness,
                ndh);
        }
        const vec3 s_tint = vec3(anime.specular_color[0], anime.specular_color[1], anime.specular_color[2]) * (1.0f - anime.metalness) +
                            base_c * anime.metalness;
        spec_col = s_tint * (spec_mask * anime.specular_intensity * (1.0f + anime.metalness * 1.5f));
    }

    // Fresnel Rim Light
    vec3 rim_col(0.0f);
    if (anime.rim_intensity > 0.0f) {
        const float ndv = fmaxf(dot(normal, view_dir), 0.0f);
        const float fres = powf(1.0f - ndv, anime.rim_power);
        const float rim_step = smoothstep_f(
            anime.rim_threshold - anime.rim_softness,
            anime.rim_threshold + anime.rim_softness,
            fres);
        const float l_mask = (1.0f - anime.rim_light_mask) + anime.rim_light_mask * fmaxf(ndl_raw, 0.0f) * (visible ? 1.0f : 0.15f);
        rim_col = vec3(anime.rim_color[0], anime.rim_color[1], anime.rim_color[2]) * (rim_step * anime.rim_intensity * l_mask);
    }

    const vec3 diffuse_part = cel_col * (1.0f - 0.65f * anime.metalness);
    return (diffuse_part + spec_col + rim_col) * light_radiance;
}

__device__ __forceinline__ vortex::gpu::GpuOpenPbrShader resolve_openpbr_shader(
    const HitUvContext& ctx,
    vec3& inout_normal,
    vec3& inout_coat_normal,
    float& out_base_alpha,
    float& out_ao) {
    using namespace vortex::gpu;
    out_base_alpha = 1.0f;
    out_ao = 1.0f;
    const auto* instances = reinterpret_cast<const GpuRenderInstance*>(params.scene.instances);
    const auto* slices = reinterpret_cast<const GpuMeshSlice*>(params.scene.slices);
    const auto* profiles = reinterpret_cast<const GpuArtProfile*>(params.scene.art_profiles);
    const auto* headers = reinterpret_cast<const GpuShaderHeader*>(params.scene.shader_headers);
    const auto* openpbrs = reinterpret_cast<const GpuOpenPbrShader*>(params.scene.openpbr_shaders);
    const auto* mixes = reinterpret_cast<const GpuMaskedMixShader*>(params.scene.masked_mix_shaders);

    const GpuRenderInstance& inst = instances[ctx.inst_idx];
    std::uint32_t profile_idx = 0xFFFFFFFFU;

    for (std::uint32_t i = 0; i < inst.slice_count; ++i) {
        const GpuMeshSlice& s = slices[inst.slice_offset + i];
        if (ctx.prim_idx >= s.first_triangle && ctx.prim_idx < s.first_triangle + s.triangle_count) {
            profile_idx = s.art_profile_idx;
            break;
        }
    }
    if (profile_idx == 0xFFFFFFFFU && inst.slice_count > 0U) {
        profile_idx = slices[inst.slice_offset].art_profile_idx;
    }
    if (profile_idx >= params.scene.art_profile_count) {
        return GpuOpenPbrShader{};
    }

    const GpuArtProfile& prof = profiles[profile_idx];
    if (prof.surface_header_idx >= params.scene.shader_header_count) {
        return GpuOpenPbrShader{};
    }

    const GpuShaderHeader& hdr = headers[prof.surface_header_idx];
    if (hdr.kind == GpuShaderKind::OpenPbr) {
        return evaluate_openpbr_textures(
            openpbrs[hdr.parameter_offset], ctx, inout_normal, inout_coat_normal, out_base_alpha, out_ao);
    }
    if (hdr.kind == GpuShaderKind::MaskedMix && hdr.parameter_offset < params.scene.masked_mix_shader_count) {
        const GpuMaskedMixShader& mix = mixes[hdr.parameter_offset];
        vec3 n_a = inout_normal;
        vec3 n_b = inout_normal;
        vec3 cn_a = inout_coat_normal;
        vec3 cn_b = inout_coat_normal;
        float alpha_a = 1.0f, alpha_b = 1.0f;
        float ao_a = 1.0f, ao_b = 1.0f;
        const GpuOpenPbrShader a = evaluate_openpbr_textures(
            fetch_openpbr_by_header(mix.surface_a_header_idx, headers, openpbrs), ctx, n_a, cn_a, alpha_a, ao_a);
        const GpuOpenPbrShader b = evaluate_openpbr_textures(
            fetch_openpbr_by_header(mix.surface_b_header_idx, headers, openpbrs), ctx, n_b, cn_b, alpha_b, ao_b);
        const float t = clamp(mix.mask, 0.0f, 1.0f);
        inout_normal = normalize(n_a * (1.0f - t) + n_b * t);
        inout_coat_normal = normalize(cn_a * (1.0f - t) + cn_b * t);
        out_base_alpha = alpha_a * (1.0f - t) + alpha_b * t;
        out_ao = ao_a * (1.0f - t) + ao_b * t;
        return blend_openpbr(a, b, t);
    }
    return GpuOpenPbrShader{};
}

__device__ __forceinline__ vec3 rotate_yaw(const vec3 d, const float yaw_rad) {
    if (yaw_rad == 0.0f) return d;
    const float c = cosf(yaw_rad);
    const float s = sinf(yaw_rad);
    return vec3(d.x * c - d.z * s, d.y, d.x * s + d.z * c);
}

__device__ __forceinline__ vec3 eval_physical_sky(const vec3 dir, const vortex::gpu::GpuEnvironment& env) {
    const vec3 sun_dir = normalize(vec3(env.sun_dir[0], env.sun_dir[1], env.sun_dir[2]));
    const float cos_sun = dot(dir, sun_dir);
    const float y = dir.y;
    const float sun_elev = clamp(sun_dir.y, 0.0f, 1.0f);
    const float turb = clamp((env.turbidity - 1.0f) / 9.0f, 0.0f, 1.0f);

    // Nishita-calibrated physical HDR sky & horizon radiance (matched to Cycles MULTIPLE_SCATTERING)
    const float sunset_t = powf(clamp(1.0f - sun_elev * 5.0f, 0.0f, 1.0f), 2.0f);
    const vec3 rayleigh_zenith = vec3(1.10f, 2.30f, 5.20f) * (1.0f - 0.20f * turb);
    const vec3 ozone_tint = vec3(1.0f - 0.20f * env.ozone, 1.0f - 0.04f * env.ozone, 1.0f + 0.22f * env.ozone);
    const vec3 zenith = rayleigh_zenith * ozone_tint * (0.45f + 0.55f * sun_elev);
    const vec3 day_horizon = vec3(3.60f, 4.30f, 5.40f);
    const vec3 sunset_horizon = vec3(5.20f, 3.00f, 1.65f);
    const vec3 horizon_base = mix(day_horizon, sunset_horizon, sunset_t * (0.75f + 0.25f * turb));
    const vec3 sun_col = mix(vec3(1.0f, 0.55f, 0.25f), vec3(1.0f, 0.98f, 0.95f), clamp(sun_elev * 4.0f, 0.0f, 1.0f));
    const vec3 horizon_edge = horizon_base; // Exact C0 continuity at y = 0

    if (y < 0.0f) {
        const vec3 ground(env.ground_albedo[0], env.ground_albedo[1], env.ground_albedo[2]);
        const float sun_elev_factor = clamp(sun_elev * 2.0f + 0.35f, 0.15f, 1.0f);
        const vec3 ground_nadir = (ground * 0.22f + vec3(0.08f, 0.14f, 0.28f)) * sun_elev_factor;
        const float depth = clamp(-y, 0.0f, 1.0f);
        const float horiz_blend = powf(1.0f - depth, 2.2f);
        const float mid_blend = powf(1.0f - depth, 1.4f);
        const vec3 ground_grad = mix(ground_nadir, ground * (0.28f * sun_elev_factor) + vec3(0.18f, 0.28f, 0.44f), mid_blend);
        return mix(ground_grad, horizon_edge, horiz_blend);
    }

    const float horizon_factor = powf(1.0f - y, 4.5f);
    const float horizon_glow = powf(1.0f - y, 16.0f);
    vec3 sky = zenith * (1.0f - horizon_factor) + horizon_base * horizon_factor;
    sky += horizon_base * (0.25f * horizon_glow);

    // Mie forward scatter aureole + crisp solar disk
    const float mie = powf(fmaxf(cos_sun, 0.0f), 12.0f) * (0.30f + 0.45f * turb);
    sky += sun_col * (mie * env.sun_intensity);
    if (cos_sun >= env.sun_cos_radius) {
        sky += sun_col * (16.0f * env.sun_intensity);
    }
    return sky;
}

// Piecewise-constant density per steradian over the panorama cells.
__device__ __forceinline__ double hdri_cell_area(unsigned int row, const vortex::gpu::GpuEnvironment& env) {
    constexpr double pi = 3.14159265358979323846;
    const float dy = static_cast<float>(pi) / env.hdri_cdf_height;
    return (4.0 * pi / env.hdri_cdf_width) * sinf((row + 0.5f) * dy) * sinf(0.5f * dy);
}

__device__ __forceinline__ float hdri_direction_pdf(const vec3 dir, const vortex::gpu::GpuEnvironment& env) {
    const vec3 d = rotate_yaw(dir, env.rotation_yaw_rad);
    const float u = atan2f(d.z, d.x) * 0.1591549430918953f + 0.5f;
    const float v = acosf(clamp(d.y, -1.0f, 1.0f)) * 0.3183098861837907f;
    const auto w = env.hdri_cdf_width;
    const auto row = min(static_cast<unsigned int>(v * env.hdri_cdf_height), env.hdri_cdf_height - 1U);
    const auto col = min(static_cast<unsigned int>((u - floorf(u)) * w), w - 1U);
    const auto i = row * w + col;
    const auto* cdf = reinterpret_cast<const double*>(env.hdri_cdf);
    return static_cast<float>((cdf[i + 1] - cdf[i]) / hdri_cell_area(row, env));
}

__device__ __forceinline__ vec3 sample_hdri(const vortex::gpu::GpuEnvironment& env, unsigned int& rng, float& pdf) {
    constexpr double pi = 3.14159265358979323846;
    const auto* cdf = reinterpret_cast<const double*>(env.hdri_cdf);
    const auto w = env.hdri_cdf_width;
    const auto random = [&rng]() {
        rng = pcg_hash(rng);
        return (double(rng) + 0.5) * 0x1p-32;
    };
    const double q = random();
    unsigned int lo = 0, hi = w * env.hdri_cdf_height;
    while (lo + 1U < hi) {
        const auto mid = (lo + hi) / 2U;
        if (cdf[mid] <= q) lo = mid;
        else hi = mid;
    }
    const auto row = lo / w;
    const float dy = static_cast<float>(pi) / env.hdri_cdf_height;
    const double top = cosf(row * dy);
    const double yy = top - random() * (top - cosf((row + 1) * dy));
    const float phi = static_cast<float>(((lo % w + random()) / w - 0.5) * (2.0 * pi));
    const float r = static_cast<float>(sqrt(fmax(0.0, 1.0 - yy * yy)));
    pdf = static_cast<float>((cdf[lo + 1] - cdf[lo]) / hdri_cell_area(row, env));
    return rotate_yaw(vec3(r * cosf(phi), static_cast<float>(yy), r * sinf(phi)), -env.rotation_yaw_rad);
}

__device__ __forceinline__ vec3 eval_environment(
    const vec3 dir,
    const bool is_camera_ray,
    const std::uint32_t last_lobe_kind) {
    const auto& env = params.scene.environment;
    if (is_camera_ray) {
        if (env.override_camera_bg != 0U) {
            return vec3(env.camera_bg_color[0], env.camera_bg_color[1], env.camera_bg_color[2]);
        }
        if (env.visible_to_camera == 0U) {
            return vec3(0.0f);
        }
    } else {
        if (last_lobe_kind == 0U && env.visible_to_diffuse == 0U) {
            return vec3(0.0f);
        }
        if (last_lobe_kind == 1U && env.visible_to_glossy == 0U) {
            return vec3(0.0f);
        }
    }

    const vec3 tint(env.tint[0], env.tint[1], env.tint[2]);
    vec3 rad(0.0f);

    if (env.kind == 0U) {
        rad = vec3(env.background_color[0], env.background_color[1], env.background_color[2]);
    } else if (env.kind == 1U && env.hdri_texture_index < params.scene.texture_count) {
        const auto* textures = reinterpret_cast<const vortex::gpu::GpuTextureHandle*>(params.scene.textures);
        const auto& tex = textures[env.hdri_texture_index];
        if (tex.cuda_texture_object != 0ULL) {
            const vec3 d = rotate_yaw(normalize(dir), env.rotation_yaw_rad);
            constexpr float kInvTwoPi = 0.15915494309189533577f;
            constexpr float kInvPi = 0.31830988618379067154f;
            const float u = atan2f(d.z, d.x) * kInvTwoPi + 0.5f + env.hdri_uv_offset[0];
            const float v = acosf(clamp(d.y, -1.0f, 1.0f)) * kInvPi + env.hdri_uv_offset[1];
            const float4 c = tex2D<float4>(static_cast<cudaTextureObject_t>(tex.cuda_texture_object), u, v);
            rad = vec3(c.x, c.y, c.z);
            if (env.hdri_clamp_max_luminance > 0.0f) {
                const float lum = vortex::device::luminance(rad);
                if (lum > env.hdri_clamp_max_luminance) {
                    rad *= (env.hdri_clamp_max_luminance / lum);
                }
            }
        }
    } else if (env.kind == 2U) {
        rad = eval_physical_sky(normalize(dir), env);
    } else {
        const vec3 d = rotate_yaw(normalize(dir), env.rotation_yaw_rad);
        const float t = clamp(0.5f * (d.y + 1.0f), 0.0f, 1.0f);
        const vec3 horizon(0.12f, 0.14f, 0.18f);
        const vec3 zenith(0.03f, 0.05f, 0.09f);
        rad = horizon * (1.0f - t) + zenith * t;
    }

    return rad * tint * env.intensity;
}

__device__ __forceinline__ float hg_phase(const float cos_theta, const float g) {
    const float g2 = g * g;
    const float denom = fmaxf(1.0f + g2 - 2.0f * g * cos_theta, 1.0e-3f);
    return (1.0f - g2) / (4.0f * 3.14159265f * denom * sqrtf(denom));
}

__device__ __forceinline__ void apply_atmosphere(
    const vec3 ray_origin,
    const vec3 ray_dir,
    const float dist,
    vec3& throughput,
    vec3& radiance) {
    const auto& env = params.scene.environment;
    if (env.atmo_enabled == 0U || env.atmo_density <= 0.0f) {
        return;
    }
    const float h_avg = 0.5f * (ray_origin.y + (ray_origin.y + ray_dir.y * dist)) - env.atmo_base_height;
    const float height_scale = expf(-fmaxf(h_avg, 0.0f) * env.atmo_height_falloff);
    const vec3 scatter(env.atmo_scatter_color[0], env.atmo_scatter_color[1], env.atmo_scatter_color[2]);
    const vec3 absorb(env.atmo_absorption_color[0], env.atmo_absorption_color[1], env.atmo_absorption_color[2]);
    const vec3 sigma_s = scatter * (env.atmo_density * height_scale);
    const vec3 sigma_t = (scatter + absorb) * (env.atmo_density * height_scale);
    const vec3 tr = exp(-sigma_t * dist);

    const vec3 sun_dir = normalize(vec3(env.sun_dir[0], env.sun_dir[1], env.sun_dir[2]));
    const float phase = hg_phase(dot(ray_dir, sun_dir), env.atmo_anisotropy_g);
    const vec3 single_scatter_albedo = sigma_s / max(sigma_t, vec3(1.0e-5f));
    const vec3 direct_inscatter = (env.kind == 2U)
        ? vec3(1.0f, 0.90f, 0.76f) * (env.sun_intensity * env.intensity * phase)
        : vec3(env.tint[0], env.tint[1], env.tint[2]) * (env.intensity * phase);
    const vec3 ambient_inscatter = vec3(0.10f, 0.14f, 0.22f) * env.intensity;
    const vec3 inscatter = single_scatter_albedo * (vec3(1.0f) - tr) * (direct_inscatter + ambient_inscatter);

    radiance += throughput * inscatter;
    throughput *= tr;
}

__device__ __forceinline__ bool intersect_aabb(
    const vec3& o,
    const vec3& d,
    const vec3& bmin,
    const vec3& bmax,
    float& t_near,
    float& t_far) {
    float t0 = 0.0f;
    float t1 = 1.0e16f;
    auto slab = [&](float orig, float dir, float mn, float mx) {
        if (fabsf(dir) < 1.0e-7f) {
            return (orig >= mn && orig <= mx);
        }
        float inv_d = 1.0f / dir;
        float ta = (mn - orig) * inv_d;
        float tb = (mx - orig) * inv_d;
        if (ta > tb) {
            float tmp = ta; ta = tb; tb = tmp;
        }
        t0 = fmaxf(t0, ta);
        t1 = fminf(t1, tb);
        return t0 <= t1;
    };
    if (!slab(o.x, d.x, bmin.x, bmax.x)) return false;
    if (!slab(o.y, d.y, bmin.y, bmax.y)) return false;
    if (!slab(o.z, d.z, bmin.z, bmax.z)) return false;
    t_near = t0;
    t_far = t1;
    return t_far > t_near;
}

__device__ __forceinline__ vec3 xform_point_3x4(const float mat_row_major[12], const vec3& p) {
    return vec3(
        mat_row_major[0] * p.x + mat_row_major[1] * p.y + mat_row_major[2] * p.z + mat_row_major[3],
        mat_row_major[4] * p.x + mat_row_major[5] * p.y + mat_row_major[6] * p.z + mat_row_major[7],
        mat_row_major[8] * p.x + mat_row_major[9] * p.y + mat_row_major[10] * p.z + mat_row_major[11]);
}

__device__ __forceinline__ vec3 xform_dir_3x4(const float mat_row_major[12], const vec3& d) {
    return vec3(
        mat_row_major[0] * d.x + mat_row_major[1] * d.y + mat_row_major[2] * d.z,
        mat_row_major[4] * d.x + mat_row_major[5] * d.y + mat_row_major[6] * d.z,
        mat_row_major[8] * d.x + mat_row_major[9] * d.y + mat_row_major[10] * d.z);
}

__device__ __forceinline__ float hash31(int x, int y, int z) {
    unsigned int h = static_cast<unsigned int>(x) * 374761393U +
                     static_cast<unsigned int>(y) * 668265263U +
                     static_cast<unsigned int>(z) * 2147483647U;
    h = (h ^ (h >> 13U)) * 1274126177U;
    return static_cast<float>((h ^ (h >> 16U)) & 0x00FFFFFFU) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float value_noise_3d(const vec3& p) {
    const int ix = static_cast<int>(floorf(p.x));
    const int iy = static_cast<int>(floorf(p.y));
    const int iz = static_cast<int>(floorf(p.z));
    const float fx = p.x - static_cast<float>(ix);
    const float fy = p.y - static_cast<float>(iy);
    const float fz = p.z - static_cast<float>(iz);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float uz = fz * fz * (3.0f - 2.0f * fz);

    const float c000 = hash31(ix, iy, iz);
    const float c100 = hash31(ix + 1, iy, iz);
    const float c010 = hash31(ix, iy + 1, iz);
    const float c110 = hash31(ix + 1, iy + 1, iz);
    const float c001 = hash31(ix, iy, iz + 1);
    const float c101 = hash31(ix + 1, iy, iz + 1);
    const float c011 = hash31(ix, iy + 1, iz + 1);
    const float c111 = hash31(ix + 1, iy + 1, iz + 1);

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
        sum += amp * value_noise_3d(q);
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

__device__ __forceinline__ void sample_volume_fields(
    const vortex::gpu::GpuVolumeArt& va,
    const vec3& local_p,
    float& out_dens,
    float& out_temp) {
    float base_d = va.density;
    if (va.kind != 0U) {
#ifdef VORTEX_HAS_NANOVDB
        if (va.format == 0U && va.device_ptr != 0ULL) {
            const auto* grid = reinterpret_cast<const nanovdb::FloatGrid*>(va.device_ptr);
            const nanovdb::Vec3f idx_p = grid->worldToIndexF(nanovdb::Vec3f(local_p.x, local_p.y, local_p.z));
            const auto sampler = nanovdb::math::createSampler<1, nanovdb::FloatGrid::TreeType, false>(grid->tree());
            base_d = fmaxf(sampler(idx_p), 0.0f) * va.density;
        } else {
            base_d = 0.0f;
        }
#else
        base_d = 0.0f;
#endif
    }

    if (base_d > 1.0e-5f && va.height_falloff > 0.0f) {
        const float h = fmaxf(local_p.y - va.base_height, 0.0f);
        base_d *= expf(-h * va.height_falloff);
    }
    if (base_d > 1.0e-5f && va.noise_strength > 0.0f) {
        const float n = sample_fbm_3d(local_p * va.noise_scale, va.noise_octaves);
        const float mod = clamp(1.0f - va.noise_strength + va.noise_strength * (n * 1.85f), 0.0f, 2.0f);
        base_d *= mod;
    }
    out_dens = base_d;

    out_temp = 0.0f;
    if (va.emission_intensity > 0.0f) {
#ifdef VORTEX_HAS_NANOVDB
        if (va.temperature_device_ptr != 0ULL) {
            const auto* tgrid = reinterpret_cast<const nanovdb::FloatGrid*>(va.temperature_device_ptr);
            const nanovdb::Vec3f idx_p = tgrid->worldToIndexF(nanovdb::Vec3f(local_p.x, local_p.y, local_p.z));
            const auto tsamp = nanovdb::math::createSampler<1, nanovdb::FloatGrid::TreeType, false>(tgrid->tree());
            out_temp = fmaxf(tsamp(idx_p), 0.0f);
        } else {
            out_temp = fmaxf(base_d / fmaxf(va.density, 1.0e-4f), 0.0f);
        }
#else
        out_temp = fmaxf(base_d / fmaxf(va.density, 1.0e-4f), 0.0f);
#endif
    }
}

__device__ __forceinline__ float sample_volume_density(
    const vortex::gpu::GpuVolumeArt& va,
    const vec3& local_p) {
    float d = 0.0f, t = 0.0f;
    sample_volume_fields(va, local_p, d, t);
    return d;
}

__device__ __forceinline__ vec3 volume_shadow_transmittance(
    const vec3& ray_o,
    const vec3& ray_d,
    const float max_t) {
    if (params.scene.volume_instance_count == 0U) {
        return vec3(1.0f);
    }
    const auto* vinsts = reinterpret_cast<const vortex::gpu::GpuVolumeInstance*>(params.scene.volume_instances);
    const auto* varts = reinterpret_cast<const vortex::gpu::GpuVolumeArt*>(params.scene.volume_arts);
    const auto& integ = params.scene.integrator;
    vec3 tr(1.0f);

    for (std::uint32_t vi = 0; vi < params.scene.volume_instance_count; ++vi) {
        const auto& inst = vinsts[vi];
        if (inst.cast_shadow == 0U || inst.volume_art_idx >= params.scene.volume_art_count) {
            continue;
        }
        const auto& va = varts[inst.volume_art_idx];
        if (va.density <= 0.0f) {
            continue;
        }
        const vec3 lo = xform_point_3x4(inst.inv_transform_row_major, ray_o);
        const vec3 ld = xform_dir_3x4(inst.inv_transform_row_major, ray_d);
        float t0 = 0.0f, t1 = 0.0f;
        if (!intersect_aabb(
                lo, ld,
                vec3(inst.bounds_min[0], inst.bounds_min[1], inst.bounds_min[2]),
                vec3(inst.bounds_max[0], inst.bounds_max[1], inst.bounds_max[2]),
                t0, t1)) {
            continue;
        }
        t1 = fminf(t1, max_t);
        if (t1 <= t0) {
            continue;
        }

        const vec3 sigma_t_unit(
            va.scatter_color[0] + va.absorption_color[0],
            va.scatter_color[1] + va.absorption_color[1],
            va.scatter_color[2] + va.absorption_color[2]);

        if (va.kind == 0U && integ.volume_homogeneous_shortcut != 0U &&
            va.noise_strength <= 0.0f && va.height_falloff <= 0.0f) {
            tr = tr * exp(-sigma_t_unit * (va.density * (t1 - t0)));
        } else {
            const float min_vox = fminf(va.voxel_size[0], fminf(va.voxel_size[1], va.voxel_size[2]));
            const float seg = t1 - t0;
            const std::uint32_t max_s = min(integ.volume_max_steps > 0U ? integ.volume_max_steps : 64U, 64U);
            const float step = fmaxf((min_vox * 2.0f) / fmaxf(integ.volume_step_rate, 0.2f), seg / static_cast<float>(max_s));
            float od = 0.0f;
            for (float t = t0 + 0.5f * step; t < t1; t += step) {
                const float dt = fminf(step, t1 - (t - 0.5f * step));
                od += sample_volume_density(va, lo + ld * t) * dt;
                if (od > 6.0f) {
                    break;
                }
            }
            tr = tr * exp(-sigma_t_unit * od);
        }
    }
    return tr;
}

__device__ __forceinline__ void integrate_volumes(
    const vec3& ray_o,
    const vec3& ray_d,
    const float max_t,
    const float rand_u,
    vec3& throughput,
    vec3& radiance) {
    if (params.scene.volume_instance_count == 0U) {
        return;
    }
    const auto* vinsts = reinterpret_cast<const vortex::gpu::GpuVolumeInstance*>(params.scene.volume_instances);
    const auto* varts = reinterpret_cast<const vortex::gpu::GpuVolumeArt*>(params.scene.volume_arts);
    const auto& integ = params.scene.integrator;
    const auto& env = params.scene.environment;
    const vec3 sun_dir = normalize(vec3(env.sun_dir[0], env.sun_dir[1], env.sun_dir[2]));

    for (std::uint32_t vi = 0; vi < params.scene.volume_instance_count; ++vi) {
        const auto& inst = vinsts[vi];
        if (inst.visible_to_volume == 0U || inst.volume_art_idx >= params.scene.volume_art_count) {
            continue;
        }
        const auto& va = varts[inst.volume_art_idx];
        if (va.density <= 0.0f) {
            continue;
        }

        const vec3 lo = xform_point_3x4(inst.inv_transform_row_major, ray_o);
        const vec3 ld = xform_dir_3x4(inst.inv_transform_row_major, ray_d);
        float t0 = 0.0f, t1 = 0.0f;
        if (!intersect_aabb(
                lo, ld,
                vec3(inst.bounds_min[0], inst.bounds_min[1], inst.bounds_min[2]),
                vec3(inst.bounds_max[0], inst.bounds_max[1], inst.bounds_max[2]),
                t0, t1)) {
            continue;
        }
        t1 = fminf(t1, max_t);
        if (t1 <= t0) {
            continue;
        }

        const vec3 sigma_s_unit(va.scatter_color[0], va.scatter_color[1], va.scatter_color[2]);
        const vec3 sigma_t_unit = sigma_s_unit + vec3(va.absorption_color[0], va.absorption_color[1], va.absorption_color[2]);
        const float phase_raw = hg_phase(dot(ray_d, sun_dir), va.anisotropy_g);
        const float phase_sun = phase_raw * (1.0f - va.multi_scatter_boost) + 0.25f * va.multi_scatter_boost;
        const vec3 sun_light = (env.kind == 2U)
            ? vec3(1.0f, 0.92f, 0.80f) * (env.sun_intensity * env.intensity * 1.5f)
            : vec3(env.tint[0], env.tint[1], env.tint[2]) * env.intensity;
        const vec3 ambient_sky = vec3(0.18f, 0.22f, 0.30f) * env.intensity;

        if (va.kind == 0U && integ.volume_homogeneous_shortcut != 0U &&
            va.noise_strength <= 0.0f && va.height_falloff <= 0.0f && va.emission_intensity <= 0.0f) {
            const float seg = t1 - t0;
            const vec3 tr = exp(-sigma_t_unit * (va.density * seg));
            const vec3 albedo = sigma_s_unit / max(sigma_t_unit, vec3(1.0e-5f));
            const vec3 inscatter = albedo * (vec3(1.0f) - tr) * (sun_light * phase_sun + ambient_sky);
            radiance += throughput * inscatter;
            throughput = throughput * tr;
        } else {
            const float min_vox = fminf(va.voxel_size[0], fminf(va.voxel_size[1], va.voxel_size[2]));
            const float seg = t1 - t0;
            const std::uint32_t max_s = integ.volume_max_steps > 0U ? integ.volume_max_steps : 128U;
            const float step = fmaxf(min_vox / fmaxf(integ.volume_step_rate, 0.2f), seg / static_cast<float>(max_s));
            vec3 tr(1.0f);
            vec3 accum_inscatter(0.0f);

            for (float t = t0 + rand_u * step; t < t1; t += step) {
                const float dt = fminf(step, t1 - t + rand_u * step);
                const vec3 lp = lo + ld * t;
                float dens = 0.0f;
                float temp = 0.0f;
                sample_volume_fields(va, lp, dens, temp);

                if (dens <= 1.0e-5f && temp <= 1.0e-5f) {
                    continue;
                }

                // Blackbody / artistic fire emission
                if (va.emission_intensity > 0.0f && temp > 1.0e-4f) {
                    vec3 emit_col(va.emission_color[0], va.emission_color[1], va.emission_color[2]);
                    float emit_scale = temp * va.emission_intensity;
                    if (va.use_blackbody_temperature != 0U) {
                        const float kelvin = va.temperature_offset + temp * va.temperature_scale;
                        emit_col = kelvin_to_blackbody_device(kelvin);
                        const float t_norm = fmaxf(kelvin / 3000.0f, 0.1f);
                        emit_scale = va.emission_intensity * (t_norm * t_norm * t_norm) * clamp(temp * 1.5f, 0.0f, 2.0f);
                    }
                    accum_inscatter += tr * emit_col * (emit_scale * dt);
                }

                if (dens > 1.0e-5f) {
                    const vec3 step_tr = exp(-sigma_t_unit * (dens * dt));
                    vec3 sun_tr = vec3(1.0f);
                    if (env.kind == 2U) {
                        const vec3 s_ld = xform_dir_3x4(inst.inv_transform_row_major, sun_dir);
                        float st0 = 0.0f, st1 = 0.0f;
                        if (intersect_aabb(
                                lp, s_ld,
                                vec3(inst.bounds_min[0], inst.bounds_min[1], inst.bounds_min[2]),
                                vec3(inst.bounds_max[0], inst.bounds_max[1], inst.bounds_max[2]),
                                st0, st1)) {
                            st0 = fmaxf(st0, 0.0f);
                            if (st1 > st0) {
                                const float s_step = fmaxf(min_vox * 3.0f, (st1 - st0) / 8.0f);
                                float sod = 0.0f;
                                for (float st = st0 + 0.5f * s_step; st < st1; st += s_step) {
                                    sod += sample_volume_density(va, lp + s_ld * st) * s_step;
                                    if (sod > 5.0f) break;
                                }
                                sun_tr = exp(-sigma_t_unit * sod);
                            }
                        }
                    }
                    const vec3 step_scatter = sigma_s_unit * (dens * dt) * (sun_light * sun_tr * phase_sun + ambient_sky);
                    accum_inscatter += tr * step_scatter;
                    tr = tr * step_tr;
                    if (fmaxf(tr.x, fmaxf(tr.y, tr.z)) < 1.0e-3f) {
                        break;
                    }
                }
            }
            radiance += throughput * accum_inscatter;
            throughput = throughput * tr;
        }
    }
}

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
            OptixVisibilityMask(1),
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
            OptixVisibilityMask(1),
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
        const auto shader_hdr = resolve_hit_shader_header(uv_ctx);
        const bool is_anime = (shader_hdr.kind == vortex::gpu::GpuShaderKind::Anime);

        std::uint32_t alpha_mode = 0U;
        float alpha_cutoff = 0.5f;
        std::uint32_t double_sided = 0U;
        bool is_transmissive = false;
        float raw_opacity = 1.0f;
        float base_tex_alpha = 1.0f;
        vec3 dummy_n = outward_normal;
        vec3 dummy_cn = outward_normal;

        if (is_anime) {
            const auto anime = resolve_anime_shader(uv_ctx, shader_hdr.parameter_offset, dummy_n, base_tex_alpha);
            alpha_mode = anime.alpha_mode;
            alpha_cutoff = anime.alpha_cutoff;
            double_sided = anime.double_sided;
            raw_opacity = anime.opacity;
        } else {
            float dummy_ao = 1.0f;
            const auto sh = resolve_openpbr_shader(uv_ctx, dummy_n, dummy_cn, base_tex_alpha, dummy_ao);
            alpha_mode = sh.alpha_mode;
            alpha_cutoff = sh.alpha_cutoff;
            double_sided = sh.double_sided;
            is_transmissive = (sh.transmission_weight > 0.0f && sh.geometry_thin_walled == 0U);
            raw_opacity = sh.geometry_opacity;
        }

        const bool back_culled = !is_transmissive && double_sided == 0U &&
                                 dot(triangle_geometric_normal(uv_ctx), dir) > 0.0f;
        bool transparent_pass = back_culled;
        if (!transparent_pass && alpha_mode != 0U) {
            const vec4 vtx_col = compute_hit_vertex_color(uv_ctx);
            const float eff_alpha = clamp(raw_opacity * base_tex_alpha * vtx_col.w, 0.0f, 1.0f);
            if (alpha_mode == 1U) {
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

    if (cam.projection == 0U && (cam.radial_k1 != 0.0f || cam.radial_k2 != 0.0f)) {
        const float distort = 1.0f + cam.radial_k1 * r2_raw + cam.radial_k2 * r2_raw * r2_raw;
        sx *= distort;
        sy *= distort;
    }
    if (cam.projection == 0U && fabsf(cam.anamorphic_squeeze - 1.0f) > 1.0e-4f) {
        sx /= cam.anamorphic_squeeze;
    }

    if (cam.projection == 1U) {
        // Orthographic
        const float half_h = 0.5f * cam.orthographic_height;
        const float half_w = half_h * cam.aspect;
        ray_origin = pos + right * (sx * half_w) + up * (sy * half_h);
        ray_dir = fwd;
    } else if (cam.projection == 2U) {
        // Equirectangular 360x180
        const float phi = (u - 0.5f) * (2.0f * kPi);
        const float theta = (0.5f - v) * kPi;
        const float cos_t = cosf(theta);
        ray_origin = pos;
        ray_dir = normalize(
            fwd * (cos_t * cosf(phi)) +
            right * (cos_t * sinf(phi)) +
            up * sinf(theta));
    } else if (cam.projection == 3U) {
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

    if (cam.dof_enabled != 0U && cam.aperture_radius > 0.0f && (cam.projection == 0U || cam.projection == 1U)) {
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
    const std::uint32_t max_bounces = (integ.kind == 1U) ? 1U : (integ.max_bounces > 0 ? integ.max_bounces : 1U);
    const bool is_debug_mode = (integ.kind == 2U || integ.kind == 3U);
    const std::uint32_t effective_spp = is_debug_mode ? 1U : spp;
    // The HDRI MIS variant uses plain traversal until its SER path is validated.
    const bool use_ser = integ.enable_ser != 0U && params.scene.environment.hdri_cdf == 0ULL;
    const bool use_dlss_jitter = (dlss.enabled != 0U && dlss.enable_subpixel_jitter != 0U);

    const unsigned int frame_seed = (integ.animate_seed != 0U || dlss.enabled != 0U)
        ? (params.frame_index * 9277U)
        : 0U;
    const unsigned int pixel_seed = pcg_hash(pixel_idx ^ integ.random_seed ^ frame_seed ^ 0x9E3779B9U);

    vec3 accum_sample(0.0f);
    vec3 accum_albedo(0.0f);
    vec3 accum_normal(0.0f);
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

    for (std::uint32_t s = 0; s < effective_spp; ++s) {
        const auto& aa = params.scene.anti_aliasing;
        unsigned int rng_state = pcg_hash(pixel_seed ^ (s * 1973U));
        float u_jit = 0.5f;
        float v_jit = 0.5f;
        if (aa.mode == 2U && aa.enable_blue_noise != 0U) {
            // Spatio-temporal blue-noise + Owen-scrambled Sobol
            const float bn_u = blue_noise_2d(idx.x, idx.y, 0U, params.frame_index);
            const float bn_v = blue_noise_2d(idx.x, idx.y, 1U, params.frame_index);
            u_jit = fmodf(sobol_sample(s, 0U, pixel_seed) + bn_u, 1.0f);
            v_jit = fmodf(sobol_sample(s, 1U, pixel_seed) + bn_v, 1.0f);
        } else {
            u_jit = sample_1d(integ.sampler, s, 0U, pixel_seed, rng_state);
            v_jit = sample_1d(integ.sampler, s, 1U, pixel_seed, rng_state);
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

        const float rand_t = sample_1d(integ.sampler, s, 2U, pixel_seed, rng_state);
        const float rand_lu = sample_1d(integ.sampler, s, 3U, pixel_seed, rng_state);
        const float rand_lv = sample_1d(integ.sampler, s, 4U, pixel_seed, rng_state);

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
        unsigned int env_rng = pcg_hash(pixel_seed ^ (s * 0x9E3779B9U) ^ 0x6af3773dU);
        float cone_width = 0.0f;
        float cone_spread = (cam.projection == 0U)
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
                (bounce == 0U) ? cam.near_clip : 1.0e-4f,
                (bounce == 0U) ? cam.far_clip : 1.0e16f,
                hit, px, py, pz, nx, ny, nz, inst_idx, prim_idx, uvx, uvy);

            if (hit == 0U) {
                const vec3 bg = eval_environment(ray_dir, bounce == 0U, last_lobe_kind);
                if (bounce == 0U) {
                    accum_albedo += bg;
                    accum_normal += vec3(0.0f, 0.0f, 1.0f);
                    accum_diffuse_albedo += bg;
                    accum_roughness += 1.0f;
                    accum_hit_dist += (dlss.depth_inverted != 0U) ? 0.0f : 1000.0f;
                    const float2 mv = compute_motion_vector(vec3(0.0f), ray_dir, false, cur_u_mv, cur_v_mv, dim);
                    mv_accum_x += mv.x;
                    mv_accum_y += mv.y;
                }
                if (integ.kind == 2U) {
                    radiance = bg;
                } else if (integ.kind == 3U) {
                    radiance = vec3(0.5f, 0.5f, 1.0f);
                } else {
                    apply_atmosphere(ray_origin, ray_dir, 25.0f, throughput, radiance);
                    integrate_volumes(ray_origin, ray_dir, 50.0f, rand_t, throughput, radiance);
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
            if (medium_absorption.x > 0.0f || medium_absorption.y > 0.0f || medium_absorption.z > 0.0f) {
                throughput *= exp(-medium_absorption * hit_dist);
            }
            if (!is_debug_mode && integ.kind != 4U) {
                apply_atmosphere(ray_origin, ray_dir, hit_dist, throughput, radiance);
                integrate_volumes(ray_origin, ray_dir, hit_dist, rand_t, throughput, radiance);
            }
            const vec3 outward_normal = normalize(vec3(__uint_as_float(nx), __uint_as_float(ny), __uint_as_float(nz)));
            const vec3 view_dir = -ray_dir;
            cone_width += cone_spread * hit_dist;
            const float world_footprint = (params.scene.anti_aliasing.enable_ray_cones != 0U)
                ? (cone_width / fmaxf(fabsf(dot(outward_normal, view_dir)), 0.15f))
                : 0.0f;

            vec3 hit_normal = outward_normal;
            vec3 coat_normal = outward_normal;
            const HitUvContext uv_ctx = make_hit_uv_context(
                inst_idx, prim_idx, __uint_as_float(uvx), __uint_as_float(uvy), world_footprint);

            const auto shader_hdr = resolve_hit_shader_header(uv_ctx);
            const bool is_anime = (shader_hdr.kind == vortex::gpu::GpuShaderKind::Anime);

            vortex::gpu::GpuOpenPbrShader shader{};
            vortex::gpu::GpuAnimeShader anime{};
            bool is_transmissive = false;
            float base_tex_alpha = 1.0f;
            float ao_factor = 1.0f;
            if (is_anime) {
                anime = resolve_anime_shader(uv_ctx, shader_hdr.parameter_offset, hit_normal, base_tex_alpha);
                coat_normal = hit_normal;
            } else {
                shader = resolve_openpbr_shader(uv_ctx, hit_normal, coat_normal, base_tex_alpha, ao_factor);
                is_transmissive = (shader.transmission_weight > 0.0f && shader.geometry_thin_walled == 0U);
            }
            const vec4 vtx_col = compute_hit_vertex_color(uv_ctx);
            const std::uint32_t alpha_mode = is_anime ? anime.alpha_mode : shader.alpha_mode;
            const float alpha_cutoff = is_anime ? anime.alpha_cutoff : shader.alpha_cutoff;
            const std::uint32_t double_sided = is_anime ? anime.double_sided : shader.double_sided;

            // glTF 2.0 backface culling (when double_sided == false and not refractive)
            const vec3 face_normal = triangle_geometric_normal(uv_ctx);
            const bool front_face = dot(face_normal, view_dir) >= 0.0f;
            bool skip_surface = !is_transmissive && double_sided == 0U && !front_face;

            // glTF 2.0 alphaMode (0=Opaque, 1=Mask, 2=Blend)
            if (!skip_surface && alpha_mode != 0U) {
                const float raw_opacity = is_anime ? anime.opacity : shader.geometry_opacity;
                const float eff_alpha = clamp(raw_opacity * base_tex_alpha * vtx_col.w, 0.0f, 1.0f);
                if (alpha_mode == 1U) {
                    skip_surface = eff_alpha < alpha_cutoff;
                } else if (eff_alpha < 1.0f) {
                    alpha_state = pcg_hash(alpha_state);
                    const float u_alpha = static_cast<float>(alpha_state >> 8U) * 0x1p-24f;
                    skip_surface = u_alpha >= eff_alpha;
                }
            }
            if (skip_surface) {
                if (++null_hits >= max_consecutive_null_hits) break;
                ray_origin = hit_pos + ray_dir * 1.0e-4f;
                continue;
            }
            null_hits = 0U;

            if (is_anime) {
                anime.base_color[0] *= vtx_col.x;
                anime.base_color[1] *= vtx_col.y;
                anime.base_color[2] *= vtx_col.z;
            } else {
                shader.base_color[0] *= vtx_col.x;
                shader.base_color[1] *= vtx_col.y;
                shader.base_color[2] *= vtx_col.z;
            }
            const vec3 geom_normal = front_face ? face_normal : -face_normal;

            if (is_transmissive) {
                // OpenPBR infers the incident medium from the signed shading basis.
                // A normal map must not swap the two media at a grazing angle.
                if ((dot(hit_normal, view_dir) >= 0.0f) != front_face) hit_normal = face_normal;
                if ((dot(coat_normal, view_dir) >= 0.0f) != front_face) coat_normal = face_normal;
            } else {
                if (dot(hit_normal, view_dir) <= 1.0e-3f) {
                    hit_normal = normalize(hit_normal - view_dir * (dot(hit_normal, view_dir) - 1.0e-3f));
                }
                if (dot(coat_normal, view_dir) <= 1.0e-3f) {
                    coat_normal = normalize(coat_normal - view_dir * (dot(coat_normal, view_dir) - 1.0e-3f));
                }
            }

            OpenPBR_ResolvedInputs inputs{};
            if (is_anime) {
                inputs.base_color = vec3(anime.base_color[0], anime.base_color[1], anime.base_color[2]);
                inputs.base_metalness = anime.metalness;
                inputs.specular_roughness = anime.roughness;
                inputs.specular_weight = anime.specular_intensity;
            } else {
                if (shader.transmission_weight > 0.0f && shader.transmission_depth <= 0.0f && is_transmissive && !front_face) {
                    shader.transmission_color[0] = 1.0f;
                    shader.transmission_color[1] = 1.0f;
                    shader.transmission_color[2] = 1.0f;
                }
                if (shader.transmission_weight <= 0.0f && shader.diffuse_transmission_weight <= 0.0f) {
                    hit_normal = keep_reflection_above_surface(hit_normal, geom_normal, view_dir);
                    coat_normal = keep_reflection_above_surface(coat_normal, geom_normal, view_dir);
                }
                inputs = vortex::device::openpbr_resolve_inputs(shader, hit_normal, coat_normal);
            }
            if (params.scene.anti_aliasing.enable_roughness_aa != 0U && cone_spread > 0.0f) {
                const float cone_r = clamp(cone_spread * 0.35f, 0.0f, 0.25f);
                inputs.specular_roughness = clamp(
                    sqrtf(inputs.specular_roughness * inputs.specular_roughness + cone_r * cone_r),
                    0.0f,
                    1.0f);
            }

            if (bounce == 0U) {
                const auto* instances = reinterpret_cast<const vortex::gpu::GpuRenderInstance*>(params.scene.instances);
                const std::uint32_t raw_obj_id = instances[inst_idx].object_id_aov;
                primary_object_id = (raw_obj_id > 0U) ? raw_obj_id : (inst_idx + 1U);
                accum_albedo += inputs.base_color;
                accum_normal += hit_normal;
                const vec3 diff_alb = inputs.base_color * (1.0f - inputs.base_metalness);
                const vec3 f0 = vec3(0.04f) * (1.0f - inputs.base_metalness) + inputs.base_color * inputs.base_metalness;
                const vec3 spec_alb = f0 * inputs.specular_weight;
                accum_diffuse_albedo += diff_alb;
                accum_specular_albedo += spec_alb;
                accum_roughness += inputs.specular_roughness;
                accum_hit_dist += (dlss.depth_inverted != 0U) ? (1.0f / (1.0f + hit_dist)) : hit_dist;
                const float2 mv = compute_motion_vector(hit_pos, ray_dir, true, cur_u_mv, cur_v_mv, dim);
                mv_accum_x += mv.x;
                mv_accum_y += mv.y;
            }

            if (integ.kind == 2U) {
                radiance = inputs.base_color;
                break;
            }
            if (integ.kind == 3U) {
                radiance = geom_normal * 0.5f + vec3(0.5f);
                break;
            }
            if (!is_anime && shader.unlit != 0U) {
                radiance += throughput * inputs.base_color;
                break;
            }

            if (is_anime && bounce == 0U && anime.outline_width > 0.0f) {
                const float ndv_ink = fmaxf(dot(hit_normal, view_dir), 0.0f);
                if (ndv_ink < anime.outline_width) {
                    const float ink_w = 1.0f - smoothstep_f(anime.outline_width * 0.65f, anime.outline_width, ndv_ink);
                    if (ink_w > 0.85f) {
                        radiance += throughput * vec3(anime.outline_color[0], anime.outline_color[1], anime.outline_color[2]);
                        break;
                    }
                }
            }

            OpenPBR_PreparedBsdf prepared{};
            vec3 local_emission(0.0f);
            if (is_anime) {
                local_emission = vec3(anime.emission_color[0], anime.emission_color[1], anime.emission_color[2]) * anime.emission_intensity;
                if (anime.matcap_intensity > 0.0f && anime.matcap_tex.texture_index < params.scene.texture_count) {
                    const vec3 cam_r(cam.right[0], cam.right[1], cam.right[2]);
                    const vec3 cam_u(cam.up[0], cam.up[1], cam.up[2]);
                    const float mu = 0.5f + 0.49f * dot(hit_normal, cam_r);
                    const float mv = 0.5f + 0.49f * dot(hit_normal, cam_u);
                    const auto* stex = reinterpret_cast<const vortex::gpu::GpuTextureHandle*>(params.scene.textures);
                    const float4 mc = tex2D<float4>(
                        static_cast<cudaTextureObject_t>(stex[anime.matcap_tex.texture_index].cuda_texture_object),
                        mu, mv);
                    local_emission += inputs.base_color * vec3(mc.x, mc.y, mc.z) * anime.matcap_intensity;
                }
            } else {
                prepared = vortex::device::vortex_openpbr_prepare(inputs, throughput, view_dir);
                local_emission = prepared.emission;
            }
            if (bounce == 0U) {
                radiance += throughput * local_emission;
            } else {
                indirect_radiance += throughput * local_emission;
            }

            // Direct lighting (NEE) - unified single shadow/BSDF/tex2D tail to keep OptiX IR compact
            vec3 direct_radiance(0.0f);
            const auto& hdri = params.scene.environment;
            // Alpha has already selected a null event or an interacting surface.
            // On the interacting branch, both techniques sample the same BSDF.
            const bool env_nee = hdri.hdri_cdf != 0ULL &&
                hdri.visible_to_diffuse && hdri.visible_to_glossy && !is_anime &&
                shader.transmission_weight <= 0.0f && shader.diffuse_transmission_weight <= 0.0f &&
                shader.subsurface_weight <= 0.0f &&
                (integ.enable_reflective_caustics != 0U || diffuse_depth == 0U) &&
                diffuse_depth < integ.diffuse_bounces && glossy_depth < integ.glossy_bounces;
            if (env_nee) {
                float light_pdf;
                const vec3 L = sample_hdri(hdri, env_rng, light_pdf);
                if (light_pdf > 0.0f && dot(geom_normal, L) > 0.0f) {
                    const auto bsdf = ::openpbr_eval(prepared, L);
                    const vec3 f = bsdf.diffuse * ao_factor + bsdf.specular;
                    if (dot(f, f) > 0.0f) {
                        ++rays_traced;
                        if (!trace_shadow_ray(hit_pos + geom_normal * 1.0e-4f, L, 1.0e16f, 0.5f, true, env_rng)) {
                            const float bsdf_pdf = bounce + 1U < max_bounces ? ::openpbr_pdf(prepared, L) : 0.0f;
                            // Balance heuristic, with the light PDF canceled against the NEE estimator.
                            direct_radiance += f * eval_environment(L, false, 1U) / (light_pdf + bsdf_pdf);
                        }
                    }
                }
            }
            const auto* lights = reinterpret_cast<const vortex::gpu::GpuLight*>(params.scene.lights);
            const auto* scene_tex = reinterpret_cast<const vortex::gpu::GpuTextureHandle*>(params.scene.textures);
            for (std::uint32_t li = 0; li < params.scene.light_count; ++li) {
                const auto& light = lights[li];
                if (bounce > 0U) {
                    if ((last_lobe_kind == 0U && light.visible_to_diffuse == 0U) ||
                        (last_lobe_kind != 0U && light.visible_to_glossy == 0U)) {
                        continue;
                    }
                }

                const float lu1 = sample_1d(integ.sampler, s, 8U + li * 2U, pixel_seed, rng_state);
                const float lu2 = sample_1d(integ.sampler, s, 9U + li * 2U, pixel_seed, rng_state);
                vec3 light_color(light.color[0], light.color[1], light.color[2]);

                vec3 light_pos(light.position[0], light.position[1], light.position[2]);
                vec3 light_dir = normalize(vec3(light.direction[0], light.direction[1], light.direction[2]));
                if (light.motion_enabled != 0U) {
                    const vec3 ep(light.end_position[0], light.end_position[1], light.end_position[2]);
                    const vec3 ed(light.end_direction[0], light.end_direction[1], light.end_direction[2]);
                    light_pos = light_pos * (1.0f - rand_t) + ep * rand_t;
                    light_dir = normalize(light_dir * (1.0f - rand_t) + ed * rand_t);
                }
                const vec3 l_right(light.right[0], light.right[1], light.right[2]);
                const vec3 l_up(light.up[0], light.up[1], light.up[2]);

                vec3 L(0.0f);
                float shadow_tmax = 0.0f;
                float weight = 0.0f;
                bool use_tex = false;
                float tex_u = 0.0f;
                float tex_v = 0.0f;

                if (light.kind == vortex::gpu::GpuLightKind::Point ||
                    light.kind == vortex::gpu::GpuLightKind::Spot) {
                    vec3 sample_pos = light_pos;
                    if (light.radius > 0.0f) {
                        const float z = 1.0f - 2.0f * lu1;
                        const float r_xy = sqrtf(fmaxf(0.0f, 1.0f - z * z));
                        const float phi = 6.2831853f * lu2;
                        sample_pos = light_pos + vec3(r_xy * cosf(phi), r_xy * sinf(phi), z) * light.radius;
                    }
                    const vec3 to_light = sample_pos - hit_pos;
                    const float dist2 = dot(to_light, to_light);
                    const float dist = sqrtf(dist2);
                    if (dist > 1.0e-4f) {
                        L = to_light / dist;
                        shadow_tmax = dist - 2.0e-4f;
                        float spot_factor = 1.0f;
                        if (light.kind == vortex::gpu::GpuLightKind::Spot) {
                            const float cos_theta = dot(-L, light_dir);
                            const float half_outer = light.outer_angle * (3.14159265f / 180.0f) * 0.5f;
                            const float cos_outer = cosf(half_outer);
                            const float cos_inner = cosf(half_outer * (1.0f - light.inner_blend));
                            spot_factor = clamp((cos_theta - cos_outer) / fmaxf(cos_inner - cos_outer, 1.0e-4f), 0.0f, 1.0f);
                            if (spot_factor > 0.0f && light.texture_index < params.scene.texture_count) {
                                const float tan_half = fmaxf(tanf(half_outer), 1.0e-4f);
                                const float denom = fmaxf(dot(-L, light_dir), 1.0e-4f) * tan_half;
                                tex_u = 0.5f + 0.5f * (dot(-L, l_right) / denom);
                                tex_v = 0.5f + 0.5f * (dot(-L, l_up) / denom);
                                if (tex_u >= 0.0f && tex_u <= 1.0f && tex_v >= 0.0f && tex_v <= 1.0f) {
                                    use_tex = true;
                                } else {
                                    spot_factor = 0.0f;
                                }
                            }
                        }
                        weight = light.intensity * spot_factor / fmaxf(dist2, 1.0e-3f);
                    }
                } else if (light.kind == vortex::gpu::GpuLightKind::Area) {
                    vec3 sample_pos = light_pos;
                    vec3 emit_normal = light_dir;
                    float area = light.size_xy[0] * light.size_xy[1];
                    tex_u = lu1;
                    tex_v = lu2;

                    if (light.area_shape == 1U) {
                        const float2 d = sample_aperture_point(lu1, lu2, 0U, 0.0f);
                        sample_pos = light_pos + l_right * (d.x * 0.5f * light.size_xy[0]) + l_up * (d.y * 0.5f * light.size_xy[1]);
                        area = 3.14159265f * 0.25f * light.size_xy[0] * light.size_xy[1];
                        tex_u = 0.5f + 0.5f * d.x;
                        tex_v = 0.5f + 0.5f * d.y;
                    } else if (light.area_shape == 2U) {
                        const float z = 1.0f - 2.0f * lu1;
                        const float r_xy = sqrtf(fmaxf(0.0f, 1.0f - z * z));
                        const float phi = 6.2831853f * lu2;
                        const vec3 n_sph = vec3(r_xy * cosf(phi), r_xy * sinf(phi), z);
                        sample_pos = light_pos + n_sph * (0.5f * light.size_xy[0]);
                        emit_normal = n_sph;
                        area = 3.14159265f * light.size_xy[0] * light.size_xy[0];
                    } else if (light.area_shape == 3U) {
                        const float phi = 6.2831853f * lu1;
                        const vec3 radial_dir = l_right * cosf(phi) + light_dir * sinf(phi);
                        sample_pos = light_pos + radial_dir * (0.5f * light.size_xy[0]) + l_up * ((lu2 - 0.5f) * light.size_xy[1]);
                        emit_normal = radial_dir;
                        area = 3.14159265f * light.size_xy[0] * light.size_xy[1];
                    } else {
                        sample_pos = light_pos +
                            l_right * ((lu1 - 0.5f) * light.size_xy[0]) +
                            l_up * ((lu2 - 0.5f) * light.size_xy[1]);
                    }
                    use_tex = (light.texture_index < params.scene.texture_count);

                    const vec3 to_light = sample_pos - hit_pos;
                    const float dist2 = dot(to_light, to_light);
                    const float dist = sqrtf(dist2);
                    if (dist > 1.0e-4f) {
                        L = to_light / dist;
                        shadow_tmax = dist - 2.0e-4f;
                        const float cos_emit = dot(-L, emit_normal);
                        if (cos_emit > 0.0f) {
                            float spread_w = 1.0f;
                            if (light.spread_angle_rad < 3.13f) {
                                const float cos_spread = cosf(light.spread_angle_rad * 0.5f);
                                spread_w = clamp((cos_emit - cos_spread) / fmaxf(1.0f - cos_spread, 1.0e-4f), 0.0f, 1.0f);
                            }
                            weight = light.intensity * area * cos_emit * spread_w / fmaxf(dist2, 1.0e-3f);
                        }
                    }
                } else if (light.kind == vortex::gpu::GpuLightKind::Directional) {
                    L = -light_dir;
                    if (light.angular_diameter_rad > 1.0e-4f) {
                        const float half_ang = 0.5f * light.angular_diameter_rad;
                        const float cos_theta = 1.0f - lu1 * (1.0f - cosf(half_ang));
                        const float sin_theta = sqrtf(fmaxf(0.0f, 1.0f - cos_theta * cos_theta));
                        const float phi = 6.2831853f * lu2;
                        const vec3 up_ref = (fabsf(L.y) < 0.99f) ? vec3(0.0f, 1.0f, 0.0f) : vec3(0.0f, 0.0f, 1.0f);
                        const vec3 t1 = normalize(cross(up_ref, L));
                        const vec3 t2 = cross(L, t1);
                        L = normalize(t1 * (sin_theta * cosf(phi)) + t2 * (sin_theta * sinf(phi)) + L * cos_theta);
                    }
                    shadow_tmax = 1.0e16f;
                    weight = light.intensity;
                } else if (light.kind == vortex::gpu::GpuLightKind::Laser) {
                    const vec3 to_hit = hit_pos - light_pos;
                    const float t_proj = dot(to_hit, light_dir);
                    if (t_proj > 1.0e-4f) {
                        const vec3 perp = to_hit - light_dir * t_proj;
                        const float d_perp = length(perp);
                        const float r_beam = light.radius + t_proj * tanf(0.5f * light.divergence_rad);
                        if (d_perp <= r_beam) {
                            L = -light_dir;
                            shadow_tmax = t_proj - 2.0e-4f;
                            const float radial_falloff = clamp(1.0f - (d_perp * d_perp) / fmaxf(r_beam * r_beam, 1.0e-6f), 0.0f, 1.0f);
                            weight = light.intensity * radial_falloff;
                        }
                    }
                }

                const float ndl_geom = dot(geom_normal, L);
                if (weight > 0.0f && (is_anime || ndl_geom > 0.0f || (!is_anime && shader.diffuse_transmission_weight > 0.0f && ndl_geom < 0.0f))) {
                    if (use_tex) {
                        const float4 texel = tex2D<float4>(
                            static_cast<cudaTextureObject_t>(scene_tex[light.texture_index].cuda_texture_object),
                            tex_u, tex_v);
                        light_color = light_color * vec3(texel.x, texel.y, texel.z);
                    }
                    if (light.cast_shadow != 0U) ++rays_traced;
                    if (!is_anime && shader.diffuse_transmission_weight > 0.0f && ndl_geom < 0.0f) {
                        const bool back_occluded = (light.cast_shadow != 0U) &&
                            trace_shadow_ray(hit_pos - geom_normal * 5.0e-4f, L, shadow_tmax, lu1);
                        if (!back_occluded) {
                            const vec3 dt_col(
                                shader.diffuse_transmission_color[0],
                                shader.diffuse_transmission_color[1],
                                shader.diffuse_transmission_color[2]);
                            const float dt_w = shader.diffuse_transmission_weight * (1.0f - inputs.base_metalness);
                            const float cos_back = fmaxf(-dot(hit_normal, L), 0.0f);
                            direct_radiance += dt_col * (dt_w * cos_back * (1.0f / 3.14159265f)) * light_color * weight;
                        }
                    } else {
                        const bool occluded = (light.cast_shadow != 0U) &&
                            ((ndl_geom <= 0.0f) ||
                             (ndl_geom > 0.02f && trace_shadow_ray(hit_pos + geom_normal * 5.0e-4f, L, shadow_tmax, lu2)));
                        if (is_anime) {
                            direct_radiance += eval_anime_light(
                                anime, uv_ctx, hit_normal, view_dir, L, light_color * weight, !occluded);
                        } else if (!occluded) {
                            const vec3 f = vortex::device::vortex_openpbr_eval(prepared, L);
                            direct_radiance += f * light_color * weight;
                        }
                    }
                }
            }

            // PhysicalSky Sun NEE
            const auto& env = params.scene.environment;
            if (env.kind == 2U && env.sun_intensity > 0.0f && env.sun_dir[1] > -0.05f) {
                const vec3 sun_L = normalize(vec3(env.sun_dir[0], env.sun_dir[1], env.sun_dir[2]));
                if (is_anime || dot(geom_normal, sun_L) > 0.0f) {
                    ++rays_traced;
                    const float ndl_sun_geom = dot(geom_normal, sun_L);
                    const float u_sun_shd = sample_1d(integ.sampler, s, 70U + bounce, pixel_seed, rng_state);
                    const bool sun_occluded = (ndl_sun_geom <= 0.0f) ||
                        (ndl_sun_geom > 0.02f && trace_shadow_ray(hit_pos + geom_normal * 5.0e-4f, sun_L, 1.0e16f, u_sun_shd));
                    const vec3 vol_sun_tr = (!sun_occluded && params.scene.volume_instance_count > 0U)
                        ? volume_shadow_transmittance(hit_pos + geom_normal * 5.0e-4f, sun_L, 1.0e16f)
                        : vec3(1.0f);
                    const float elev_t = clamp(sun_L.y * 2.5f, 0.0f, 1.0f);
                    const vec3 sun_col = vec3(1.0f, 0.55f + 0.41f * elev_t, 0.25f + 0.63f * elev_t)
                        * vec3(env.tint[0], env.tint[1], env.tint[2]) * vol_sun_tr;
                    if (is_anime) {
                        direct_radiance += eval_anime_light(
                            anime, uv_ctx, hit_normal, view_dir, sun_L,
                            sun_col * (env.sun_intensity * env.intensity * 1.5f), !sun_occluded);
                    } else if (!sun_occluded) {
                        const vec3 f = vortex::device::vortex_openpbr_eval(prepared, sun_L);
                        direct_radiance += f * sun_col * (env.sun_intensity * env.intensity * 3.6f);
                    }
                }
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

            if (integ.kind == 1U || bounce + 1U >= max_bounces) {
                break;
            }

            // Sample next bounce
            const std::uint32_t dim_base = 2U + bounce * 4U;
            const vec3 rand3(
                clamp(sample_1d(integ.sampler, s, dim_base + 0U, pixel_seed, rng_state), 0.0f, 0.9999999f),
                clamp(sample_1d(integ.sampler, s, dim_base + 1U, pixel_seed, rng_state), 0.0f, 0.9999999f),
                clamp(sample_1d(integ.sampler, s, dim_base + 2U, pixel_seed, rng_state), 0.0f, 0.9999999f));

            vec3 next_dir(0.0f);
            vec3 weight(0.0f);
            float pdf = 0.0f;
            std::uint32_t lobe_kind = 0U;
            bool sampled_transmission = false;
            bool sampled_delta = false;
            if (is_anime) {
                const float gi_w = fmaxf(anime.gi_receive_strength, anime.metalness * 0.65f);
                if (gi_w <= 0.01f) {
                    break;
                }
                if (anime.metalness > 0.35f) {
                    const vec3 refl = reflect(ray_dir, hit_normal);
                    const vec3 up_r = (fabsf(refl.y) < 0.99f) ? vec3(0.0f, 1.0f, 0.0f) : vec3(0.0f, 0.0f, 1.0f);
                    const vec3 t1 = normalize(cross(up_r, refl));
                    const vec3 t2 = cross(refl, t1);
                    const float phi = 6.2831853f * rand3.x;
                    const float spread = anime.roughness * 0.35f;
                    next_dir = normalize(refl + (t1 * cosf(phi) + t2 * sinf(phi)) * (spread * sqrtf(rand3.y)));
                    weight = inputs.base_color * gi_w;
                    lobe_kind = 1U;
                } else {
                    const float phi = 6.2831853f * rand3.x;
                    const float r = sqrtf(rand3.y);
                    const vec3 up_h = (fabsf(hit_normal.y) < 0.99f) ? vec3(0.0f, 1.0f, 0.0f) : vec3(0.0f, 0.0f, 1.0f);
                    const vec3 t1 = normalize(cross(up_h, hit_normal));
                    const vec3 t2 = cross(hit_normal, t1);
                    next_dir = normalize(t1 * (r * cosf(phi)) + t2 * (r * sinf(phi)) + hit_normal * sqrtf(fmaxf(0.0f, 1.0f - rand3.y)));
                    weight = inputs.base_color * gi_w;
                    lobe_kind = 0U;
                }
            } else {
                const float dt_prob = clamp(shader.diffuse_transmission_weight * (1.0f - inputs.base_metalness), 0.0f, 0.95f);
                if (dt_prob > 0.0f && rand3.z < dt_prob) {
                    const float phi = 6.2831853f * rand3.x;
                    const float r = sqrtf(rand3.y);
                    const vec3 back_n = -hit_normal;
                    const vec3 up_h = (fabsf(back_n.y) < 0.99f) ? vec3(0.0f, 1.0f, 0.0f) : vec3(0.0f, 0.0f, 1.0f);
                    const vec3 t1 = normalize(cross(up_h, back_n));
                    const vec3 t2 = cross(back_n, t1);
                    next_dir = normalize(t1 * (r * cosf(phi)) + t2 * (r * sinf(phi)) + back_n * sqrtf(fmaxf(0.0f, 1.0f - rand3.y)));
                    weight = vec3(
                        shader.diffuse_transmission_color[0],
                        shader.diffuse_transmission_color[1],
                        shader.diffuse_transmission_color[2]);
                    lobe_kind = 0U;
                    sampled_transmission = true;
                } else if (!vortex::device::vortex_openpbr_sample(prepared, rand3, next_dir, weight, pdf, lobe_kind,
                                sampled_transmission, sampled_delta, env_nee ? ao_factor : 1.0f)) {
                    break;
                }
            }
            last_lobe_kind = lobe_kind;
            env_miss_weight = env_nee && !sampled_delta
                ? pdf / (pdf + hdri_direction_pdf(next_dir, hdri))
                : 1.0f;
            cone_spread += (lobe_kind == 0U) ? 0.25f : (inputs.specular_roughness * 0.5f);

            const float outgoing_side = dot(next_dir, geom_normal);
            // The sampled lobe decides the event type; the actual triangle decides
            // whether the resulting direction is on the valid side of the boundary.
            if (!is_anime && (sampled_transmission ? outgoing_side >= 0.0f : outgoing_side <= 0.0f)) break;
            const bool crosses_medium_boundary = is_transmissive && sampled_transmission;

            if (lobe_kind == 0U) {
                if (diffuse_depth >= integ.diffuse_bounces) break;
                ++diffuse_depth;
                if (!env_nee) weight *= ao_factor;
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
                const float u_rr = sample_1d(integ.sampler, s, dim_base + 3U, pixel_seed, rng_state);
                if (u_rr > p_survive) {
                    break;
                }
                throughput /= p_survive;
            }

            if (crosses_medium_boundary && shader.transmission_depth > 0.0f) {
                if (front_face) {
                    const vec3 tcol = max(vec3(shader.transmission_color[0], shader.transmission_color[1], shader.transmission_color[2]), vec3(1.0e-4f));
                    medium_absorption = vec3(-logf(tcol.x), -logf(tcol.y), -logf(tcol.z)) / fmaxf(shader.transmission_depth, 1.0e-4f);
                } else {
                    medium_absorption = vec3(0.0f);
                }
            }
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

    const float max_expected_rays = static_cast<float>(effective_spp) * static_cast<float>(max_bounces * 2U);
    vec3 color = (integ.kind == 4U)
        ? heatmap_color(static_cast<float>(rays_traced) / fmaxf(max_expected_rays, 1.0f))
        : (accum_sample / static_cast<float>(samples_taken > 0U ? samples_taken : 1U));

    const float inv_samples = 1.0f / static_cast<float>(samples_taken > 0U ? samples_taken : 1U);
    if (params.albedo_buffer != 0ULL) {
        const vec3 alb = accum_albedo * inv_samples;
        reinterpret_cast<float4*>(params.albedo_buffer)[pixel_idx] = make_float4(alb.x, alb.y, alb.z, 1.0f);
    }
    if (params.normal_buffer != 0ULL) {
        const vec3 nrm = normalize(accum_normal * inv_samples);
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
        reinterpret_cast<float4*>(params.accum_buffer)[pixel_idx] = make_float4(color.x, color.y, color.z, 1.0f);
    }

    if (params.output_rgba8 != 0ULL) {
        const vec3 mapped = is_debug_mode || (integ.kind == 4U) ? clamp(color, 0.0f, 1.0f) : aces_tonemap(color);
        const vec3 srgb = (integ.kind == 3U || integ.kind == 4U) ? mapped : pow(mapped, 1.0f / 2.2f);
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
