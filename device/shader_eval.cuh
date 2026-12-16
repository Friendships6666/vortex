// Geometry attribute interpolation, texture sampling, OpenPBR & Anime shader resolution.
#pragma once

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

__device__ __forceinline__ float triangle_world_area(const HitUvContext& ctx) {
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
    return 0.5f * length(cross(transform(load_vec3(mesh.positions_ptr, indices[1]) - p),
                               transform(load_vec3(mesh.positions_ptr, indices[2]) - p)));
}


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
        s.thin_film_thickness = s.thin_film_thickness_min + pick_channel(tex_val, s.thin_film_thickness_tex.channel);
    }
    if (sample_texture_rgba(s.specular_anisotropy_tex, ctx, tex_val)) {
        const float dx = tex_val.x * 2.0f - 1.0f;
        const float dy = tex_val.y * 2.0f - 1.0f;
        s.specular_roughness_anisotropy *= clamp(tex_val.z, 0.0f, 1.0f);
        s.specular_anisotropy_rotation += atan2f(dy, dx) * (1.0f / 6.28318530718f);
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

