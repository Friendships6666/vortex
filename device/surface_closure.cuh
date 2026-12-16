#pragma once

// Unified GPU surface closure interface decoupling device/render.cu from specific shader models
// (OpenPBR, AnimeShader, MaskedMix). Assumes shader_eval.cuh and openpbr_adapter.hpp are included.

struct ShadowHitInfo {
    std::uint32_t alpha_mode{0U};
    float alpha_cutoff{0.5f};
    std::uint32_t double_sided{0U};
    bool is_transmissive{false};
    bool is_transparent_thin_glass{false};
    float raw_opacity{1.0f};
    float base_tex_alpha{1.0f};
};

__device__ __forceinline__ ShadowHitInfo resolve_shadow_hit_info(
    const HitUvContext& uv_ctx,
    const vec3& outward_normal) {
    ShadowHitInfo out{};
    const auto shader_hdr = resolve_hit_shader_header(uv_ctx);
    vec3 dummy_n = outward_normal;
    vec3 dummy_cn = outward_normal;
    if (shader_hdr.kind == vortex::gpu::GpuShaderKind::Anime) {
        const auto anime = resolve_anime_shader(uv_ctx, shader_hdr.parameter_offset, dummy_n, out.base_tex_alpha);
        out.alpha_mode = anime.alpha_mode;
        out.alpha_cutoff = anime.alpha_cutoff;
        out.double_sided = anime.double_sided;
        out.raw_opacity = anime.opacity;
        return out;
    }
    float dummy_ao = 1.0f;
    const auto sh = resolve_openpbr_shader(uv_ctx, dummy_n, dummy_cn, out.base_tex_alpha, dummy_ao);
    out.alpha_mode = sh.alpha_mode;
    out.alpha_cutoff = sh.alpha_cutoff;
    out.double_sided = sh.double_sided;
    out.is_transmissive = (sh.transmission_weight > 0.0f && sh.geometry_thin_walled == 0U);
    out.raw_opacity = sh.geometry_opacity;
    out.is_transparent_thin_glass =
        (sh.transmission_weight > 0.5f && sh.geometry_thin_walled != 0U && sh.specular_roughness <= 0.15f);
    return out;
}

struct SurfaceClosure {
    vortex::gpu::GpuShaderKind kind{vortex::gpu::GpuShaderKind::OpenPbr};
    OpenPBR_PreparedBsdf openpbr_bsdf{};
    vortex::gpu::GpuAnimeShader anime_data{};

    vec3 hit_normal{0.0f, 1.0f, 0.0f};
    vec3 geom_normal{0.0f, 1.0f, 0.0f};
    vec3 view_dir{0.0f, 0.0f, 1.0f};

    vec3 base_color{0.0f};
    vec3 diffuse_albedo{0.0f};
    vec3 specular_albedo{0.0f};
    float specular_roughness{0.0f};
    vec3 emission{0.0f};

    vec3 transmission_color{1.0f};
    float transmission_weight{0.0f};
    float transmission_depth{0.0f};
    float specular_weight{1.0f};
    float specular_ior{1.5f};
    float base_metalness{0.0f};
    std::uint32_t geometry_thin_walled{0U};
    std::uint32_t double_sided{1U};
    bool front_face{true};
    bool is_transmissive{false};
    bool enforce_hemisphere_side{true};

    float dt_w{0.0f};
    float dt_diff_scale{1.0f};
    vec3 dt_color{0.0f};
    float dt_prob{0.0f};

    bool terminate_ray{false};
    vec3 terminate_radiance{0.0f};
    bool is_delta_guide{false};
    bool supports_env_nee{false};
    bool supports_mesh_nee{false};
    bool supports_path_guiding{false};
    bool supports_backface_nee{false};
    bool always_eval_direct_in_shadow{false};
    bool has_emission_texture{false};

    __device__ __forceinline__ bool is_primary_thin_glass() const {
        return kind != vortex::gpu::GpuShaderKind::Anime &&
            geometry_thin_walled != 0U &&
            transmission_weight > 0.5f &&
            specular_roughness <= 0.02f &&
            base_metalness < 0.1f;
    }

    __device__ __forceinline__ bool can_accept_direct_dir(const vec3& L) const {
        const float ndl = dot(geom_normal, L);
        if (always_eval_direct_in_shadow) {
            return true;
        }
        return (ndl > 0.0f) || (supports_backface_nee && ndl < 0.0f);
    }
};

__device__ __forceinline__ bool resolve_surface_closure(
    const HitUvContext& uv_ctx,
    const vec3& outward_normal,
    const vec3& ray_dir,
    const vec3& view_dir,
    const vec3& throughput,
    const float cone_spread,
    const std::uint32_t bounce,
    const vortex::gpu::GpuSamplerKind sampler_kind,
    const std::uint32_t sample_idx,
    const std::uint32_t null_hits,
    const std::uint32_t pixel_seed,
    std::uint32_t& rng_state,
    const std::uint32_t spp_mask,
    SurfaceClosure& sc,
    bool& out_skip_surface) {
    out_skip_surface = false;
    sc = SurfaceClosure{};
    sc.view_dir = view_dir;

    const auto shader_hdr = resolve_hit_shader_header(uv_ctx);
    sc.kind = shader_hdr.kind;
    const bool is_anime = (shader_hdr.kind == vortex::gpu::GpuShaderKind::Anime);

    vec3 hit_normal = outward_normal;
    vec3 coat_normal = outward_normal;
    vortex::gpu::GpuOpenPbrShader shader{};
    float base_tex_alpha = 1.0f;
    float ao_factor = 1.0f;
    bool is_transmissive = false;

    if (is_anime) {
        sc.anime_data = resolve_anime_shader(uv_ctx, shader_hdr.parameter_offset, hit_normal, base_tex_alpha);
        coat_normal = hit_normal;
    } else {
        shader = resolve_openpbr_shader(uv_ctx, hit_normal, coat_normal, base_tex_alpha, ao_factor);
        is_transmissive = (shader.transmission_weight > 0.0f && shader.geometry_thin_walled == 0U);
    }

    const vec4 vtx_col = compute_hit_vertex_color(uv_ctx);
    const std::uint32_t alpha_mode = is_anime ? sc.anime_data.alpha_mode : shader.alpha_mode;
    const float alpha_cutoff = is_anime ? sc.anime_data.alpha_cutoff : shader.alpha_cutoff;
    sc.double_sided = is_anime ? sc.anime_data.double_sided : shader.double_sided;

    const vec3 face_normal = triangle_geometric_normal(uv_ctx);
    const bool front_face = dot(face_normal, view_dir) >= 0.0f;
    sc.front_face = front_face;
    sc.is_transmissive = is_transmissive;
    sc.enforce_hemisphere_side = !is_anime;

    if (alpha_mode != static_cast<std::uint32_t>(vortex::gpu::GpuAlphaMode::Opaque)) {
        const float raw_opacity = is_anime ? sc.anime_data.opacity : shader.geometry_opacity;
        const float eff_alpha = clamp(raw_opacity * base_tex_alpha * vtx_col.w, 0.0f, 1.0f);
        if (alpha_mode == static_cast<std::uint32_t>(vortex::gpu::GpuAlphaMode::Mask)) {
            out_skip_surface = eff_alpha < alpha_cutoff;
        } else if (eff_alpha < 1.0f) {
            const float u_alpha = sample_1d(sampler_kind, sample_idx, 0x20000U + bounce * 32U + null_hits, pixel_seed, rng_state, spp_mask);
            out_skip_surface = u_alpha >= eff_alpha;
        }
    }
    if (out_skip_surface) {
        return true;
    }

    if (is_anime) {
        sc.anime_data.base_color[0] *= vtx_col.x;
        sc.anime_data.base_color[1] *= vtx_col.y;
        sc.anime_data.base_color[2] *= vtx_col.z;
    } else {
        shader.base_color[0] *= vtx_col.x;
        shader.base_color[1] *= vtx_col.y;
        shader.base_color[2] *= vtx_col.z;
    }

    sc.geom_normal = front_face ? face_normal : -face_normal;
    if (is_transmissive) {
        if ((dot(hit_normal, view_dir) >= 0.0f) != front_face) hit_normal = face_normal;
        if ((dot(coat_normal, view_dir) >= 0.0f) != front_face) coat_normal = face_normal;
    } else {
        if (!front_face) {
            hit_normal = -hit_normal;
            coat_normal = -coat_normal;
        }
        if (dot(hit_normal, view_dir) <= 1.0e-3f) {
            hit_normal = normalize(hit_normal - view_dir * (dot(hit_normal, view_dir) - 1.0e-3f));
        }
        if (dot(coat_normal, view_dir) <= 1.0e-3f) {
            coat_normal = normalize(coat_normal - view_dir * (dot(coat_normal, view_dir) - 1.0e-3f));
        }
    }
    sc.hit_normal = hit_normal;

    OpenPBR_ResolvedInputs inputs{};
    if (is_anime) {
        inputs.base_color = vec3(sc.anime_data.base_color[0], sc.anime_data.base_color[1], sc.anime_data.base_color[2]);
        inputs.base_metalness = sc.anime_data.metalness;
        inputs.specular_roughness = sc.anime_data.roughness;
        inputs.specular_weight = sc.anime_data.specular_intensity;
    } else {
        if (shader.transmission_weight > 0.0f && shader.transmission_depth <= 0.0f && is_transmissive && !front_face) {
            shader.transmission_color[0] = 1.0f;
            shader.transmission_color[1] = 1.0f;
            shader.transmission_color[2] = 1.0f;
        }
        if (shader.transmission_weight <= 0.0f && shader.diffuse_transmission_weight <= 0.0f) {
            hit_normal = keep_reflection_above_surface(hit_normal, sc.geom_normal, view_dir);
            coat_normal = keep_reflection_above_surface(coat_normal, sc.geom_normal, view_dir);
            sc.hit_normal = hit_normal;
        }
        inputs = vortex::device::openpbr_resolve_inputs(shader, hit_normal, coat_normal);
    }

    if (params.scene.anti_aliasing.enable_roughness_aa != 0U &&
        cone_spread > 0.0f &&
        inputs.specular_roughness > 0.02f) {
        const float cone_r = clamp(cone_spread * 0.35f, 0.0f, 0.25f);
        inputs.specular_roughness = clamp(
            sqrtf(inputs.specular_roughness * inputs.specular_roughness + cone_r * cone_r),
            0.0f,
            1.0f);
    }

    sc.base_color = inputs.base_color;
    sc.base_metalness = inputs.base_metalness;
    sc.specular_roughness = inputs.specular_roughness;
    sc.specular_weight = inputs.specular_weight;
    sc.specular_ior = inputs.specular_ior;
    sc.transmission_weight = inputs.transmission_weight;
    sc.diffuse_albedo = inputs.base_color * (1.0f - inputs.base_metalness);
    const vec3 f0 = vec3(0.04f) * (1.0f - inputs.base_metalness) + inputs.base_color * inputs.base_metalness;
    sc.specular_albedo = f0 * inputs.specular_weight;

    if (!is_anime && shader.unlit != 0U) {
        sc.terminate_ray = true;
        sc.terminate_radiance = inputs.base_color;
        return true;
    }

    if (is_anime && bounce == 0U && sc.anime_data.outline_width > 0.0f) {
        const float ndv_ink = fmaxf(dot(hit_normal, view_dir), 0.0f);
        if (ndv_ink < sc.anime_data.outline_width) {
            const float ink_w = 1.0f - smoothstep_f(sc.anime_data.outline_width * 0.65f, sc.anime_data.outline_width, ndv_ink);
            if (ink_w > 0.85f) {
                sc.terminate_ray = true;
                sc.terminate_radiance = vec3(sc.anime_data.outline_color[0], sc.anime_data.outline_color[1], sc.anime_data.outline_color[2]);
                return true;
            }
        }
    }

    if (is_anime) {
        sc.emission = vec3(sc.anime_data.emission_color[0], sc.anime_data.emission_color[1], sc.anime_data.emission_color[2]) * sc.anime_data.emission_intensity;
        if (sc.anime_data.matcap_intensity > 0.0f && sc.anime_data.matcap_tex.texture_index < params.scene.texture_count) {
            const auto& cam = params.scene.camera;
            const vec3 cam_r(cam.right[0], cam.right[1], cam.right[2]);
            const vec3 cam_u(cam.up[0], cam.up[1], cam.up[2]);
            const float mu = 0.5f + 0.49f * dot(hit_normal, cam_r);
            const float mv = 0.5f + 0.49f * dot(hit_normal, cam_u);
            const auto* stex = reinterpret_cast<const vortex::gpu::GpuTextureHandle*>(params.scene.textures);
            const float4 mc = tex2D<float4>(
                static_cast<cudaTextureObject_t>(stex[sc.anime_data.matcap_tex.texture_index].cuda_texture_object),
                mu, mv);
            sc.emission += inputs.base_color * vec3(mc.x, mc.y, mc.z) * sc.anime_data.matcap_intensity;
        }
        sc.always_eval_direct_in_shadow = true;
        return true;
    }

    sc.openpbr_bsdf = vortex::device::vortex_openpbr_prepare(inputs, throughput, view_dir);
    sc.emission = sc.openpbr_bsdf.emission;
    sc.geometry_thin_walled = shader.geometry_thin_walled;
    sc.transmission_depth = shader.transmission_depth;
    sc.transmission_color = vec3(shader.transmission_color[0], shader.transmission_color[1], shader.transmission_color[2]);
    sc.has_emission_texture = (shader.emission_color_tex.texture_index != 0xFFFFFFFFU);

    sc.dt_w = clamp(shader.diffuse_transmission_weight * (1.0f - inputs.base_metalness), 0.0f, 1.0f);
    sc.dt_diff_scale = 1.0f - sc.dt_w;
    sc.dt_color = vec3(shader.diffuse_transmission_color[0], shader.diffuse_transmission_color[1], shader.diffuse_transmission_color[2]);
    if (sc.dt_w > 0.0f) {
        const float dt_energy = sc.dt_w * fmaxf(vortex::device::luminance(sc.dt_color), 0.05f);
        const float diff_energy = sc.dt_diff_scale * (1.0f - inputs.base_metalness) * fmaxf(vortex::device::luminance(inputs.base_color), 0.05f);
        const float spec_energy = clamp(0.04f + 0.96f * inputs.base_metalness, 0.04f, 1.0f) * inputs.specular_weight;
        sc.dt_prob = clamp(dt_energy / fmaxf(dt_energy + diff_energy + spec_energy, 1.0e-4f), 0.05f, 0.90f);
    }

    sc.is_delta_guide = (inputs.specular_roughness <= 0.04f &&
        (inputs.base_metalness > 0.8f || inputs.transmission_weight > 0.5f));
    sc.supports_env_nee = (shader.transmission_weight <= 0.0f && shader.diffuse_transmission_weight <= 0.0f && shader.subsurface_weight <= 0.0f);
    sc.supports_mesh_nee = !sc.is_delta_guide;
    sc.supports_backface_nee = (shader.diffuse_transmission_weight > 0.0f);
    sc.supports_path_guiding = (inputs.base_metalness == 0.0f && inputs.specular_weight == 0.0f &&
        inputs.coat_weight == 0.0f && inputs.fuzz_weight == 0.0f &&
        inputs.transmission_weight == 0.0f && shader.diffuse_transmission_weight == 0.0f &&
        inputs.subsurface_weight == 0.0f && inputs.thin_film_weight == 0.0f);
    (void)ray_dir;
    return true;
}

__device__ __forceinline__ vec3 surface_eval_bsdf(const SurfaceClosure& sc, const vec3& L) {
    if (sc.kind == vortex::gpu::GpuShaderKind::Anime) {
        return vec3(0.0f);
    }
    const auto bsdf = ::openpbr_eval(sc.openpbr_bsdf, L);
    return bsdf.diffuse * sc.dt_diff_scale + bsdf.specular;
}

__device__ __forceinline__ float surface_pdf(const SurfaceClosure& sc, const vec3& L) {
    if (sc.kind == vortex::gpu::GpuShaderKind::Anime) {
        return 0.0f;
    }
    return ::openpbr_pdf(sc.openpbr_bsdf, L);
}

__device__ __forceinline__ vec3 surface_eval_direct(
    const SurfaceClosure& sc,
    const HitUvContext& uv_ctx,
    const vec3& L,
    const vec3& light_radiance,
    const bool occluded,
    const bool is_sun_light) {
    if (sc.kind == vortex::gpu::GpuShaderKind::Anime) {
        const float sun_scale = is_sun_light ? 1.5f : 1.0f;
        return eval_anime_light(sc.anime_data, uv_ctx, sc.hit_normal, sc.view_dir, L, light_radiance * sun_scale, !occluded);
    }
    if (occluded) {
        return vec3(0.0f);
    }
    const float ndl_geom = dot(sc.geom_normal, L);
    if (sc.supports_backface_nee && ndl_geom < 0.0f) {
        const float cos_back = fmaxf(-dot(sc.hit_normal, L), 0.0f);
        return sc.dt_color * (sc.dt_w * cos_back * (1.0f / 3.14159265f)) * light_radiance;
    }
    const float sun_scale = is_sun_light ? 3.6f : 1.0f;
    const vec3 f = vortex::device::vortex_openpbr_eval(sc.openpbr_bsdf, L, sc.dt_diff_scale);
    return f * light_radiance * sun_scale;
}

__device__ __forceinline__ bool surface_sample_bsdf(
    const SurfaceClosure& sc,
    const vec3& rand3,
    vec3& out_dir,
    vec3& out_weight,
    float& out_pdf,
    std::uint32_t& out_lobe_kind,
    bool& out_sampled_transmission,
    bool& out_sampled_delta) {
    out_pdf = 0.0f;
    out_sampled_transmission = false;
    out_sampled_delta = false;

    if (sc.kind == vortex::gpu::GpuShaderKind::Anime) {
        const float gi_w = fmaxf(sc.anime_data.gi_receive_strength, sc.anime_data.metalness * 0.65f);
        if (gi_w <= 0.01f) {
            return false;
        }
        if (sc.anime_data.metalness > 0.35f) {
            const vec3 refl = reflect(-sc.view_dir, sc.hit_normal);
            const vec3 up_r = (fabsf(refl.y) < 0.99f) ? vec3(0.0f, 1.0f, 0.0f) : vec3(0.0f, 0.0f, 1.0f);
            const vec3 t1 = normalize(cross(up_r, refl));
            const vec3 t2 = cross(refl, t1);
            const float phi = 6.2831853f * rand3.x;
            const float spread = sc.anime_data.roughness * 0.35f;
            out_dir = normalize(refl + (t1 * cosf(phi) + t2 * sinf(phi)) * (spread * sqrtf(rand3.y)));
            out_weight = sc.base_color * gi_w;
            out_lobe_kind = 1U;
        } else {
            const float phi = 6.2831853f * rand3.x;
            const float r = sqrtf(rand3.y);
            const vec3 up_h = (fabsf(sc.hit_normal.y) < 0.99f) ? vec3(0.0f, 1.0f, 0.0f) : vec3(0.0f, 0.0f, 1.0f);
            const vec3 t1 = normalize(cross(up_h, sc.hit_normal));
            const vec3 t2 = cross(sc.hit_normal, t1);
            out_dir = normalize(t1 * (r * cosf(phi)) + t2 * (r * sinf(phi)) + sc.hit_normal * sqrtf(fmaxf(0.0f, 1.0f - rand3.y)));
            out_weight = sc.base_color * gi_w;
            out_lobe_kind = 0U;
        }
        return true;
    }

    if (sc.dt_prob > 0.0f && rand3.z < sc.dt_prob) {
        const float phi = 6.2831853f * rand3.x;
        const float r = sqrtf(rand3.y);
        const vec3 back_n = -sc.hit_normal;
        const vec3 up_h = (fabsf(back_n.y) < 0.99f) ? vec3(0.0f, 1.0f, 0.0f) : vec3(0.0f, 0.0f, 1.0f);
        const vec3 t1 = normalize(cross(up_h, back_n));
        const vec3 t2 = cross(back_n, t1);
        out_dir = normalize(t1 * (r * cosf(phi)) + t2 * (r * sinf(phi)) + back_n * sqrtf(fmaxf(0.0f, 1.0f - rand3.y)));
        const float cos_back = fmaxf(dot(out_dir, back_n), 0.0f);
        out_weight = sc.dt_color * (sc.dt_w / sc.dt_prob);
        out_pdf = sc.dt_prob * cos_back * (1.0f / 3.14159265f);
        out_lobe_kind = 0U;
        out_sampled_transmission = true;
        out_sampled_delta = false;
        return true;
    }

    vec3 openpbr_rand3 = rand3;
    if (sc.dt_prob > 0.0f) {
        openpbr_rand3.z = clamp((rand3.z - sc.dt_prob) / fmaxf(1.0f - sc.dt_prob, 1.0e-5f), 0.0f, 0.9999999f);
    }
    if (!vortex::device::vortex_openpbr_sample(
            sc.openpbr_bsdf, openpbr_rand3, out_dir, out_weight, out_pdf, out_lobe_kind,
            out_sampled_transmission, out_sampled_delta, sc.dt_diff_scale)) {
        return false;
    }
    if (sc.dt_prob > 0.0f) {
        out_weight /= (1.0f - sc.dt_prob);
        out_pdf *= (1.0f - sc.dt_prob);
    }
    return true;
}

__device__ __forceinline__ void surface_update_medium(
    const SurfaceClosure& sc,
    const bool sampled_transmission,
    vec3& throughput,
    vec3& medium_absorption) {
    if (sc.is_transmissive && sampled_transmission && sc.transmission_depth > 0.0f) {
        throughput *= sc.base_color;
        if (sc.front_face) {
            const vec3 tcol = max(sc.transmission_color, vec3(1.0e-4f));
            medium_absorption = vec3(-logf(tcol.x), -logf(tcol.y), -logf(tcol.z)) / fmaxf(sc.transmission_depth, 1.0e-4f);
        } else {
            medium_absorption = vec3(0.0f);
        }
    }
}
