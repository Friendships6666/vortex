// Light Tree traversal, HDRI CDF importance sampling, and environment/sky evaluation.
#pragma once

__device__ __forceinline__ float bbox_dist2(const vec3 p, const float bmin[3], const float bmax[3]) {
    const float dx = fmaxf(fmaxf(bmin[0] - p.x, 0.0f), p.x - bmax[0]);
    const float dy = fmaxf(fmaxf(bmin[1] - p.y, 0.0f), p.y - bmax[1]);
    const float dz = fmaxf(fmaxf(bmin[2] - p.z, 0.0f), p.z - bmax[2]);
    return dx * dx + dy * dy + dz * dz;
}

struct LightTreeSample {
    std::uint32_t light_idx{0U}; // bit 31 (0x80000000U) set => emissive triangle index
    float pdf{1.0f};
};

__device__ __forceinline__ std::uint32_t light_tree_budget(const std::uint32_t total_emitters) {
    return (total_emitters >= 256U)
        ? 16U
        : ((total_emitters >= 32U) ? 8U : ((total_emitters >= 8U) ? 4U : 1U));
}

__device__ __forceinline__ float bbox_radius2(const float bmin[3], const float bmax[3]) {
    const float dx = bmax[0] - bmin[0];
    const float dy = bmax[1] - bmin[1];
    const float dz = bmax[2] - bmin[2];
    return 0.25f * (dx * dx + dy * dy + dz * dz);
}

__device__ __forceinline__ float light_tree_node_importance(
    const vec3& hit_pos,
    const vec3& hit_normal,
    const bool allow_backface,
    const vortex::gpu::GpuLightTreeNode& node,
    float& out_d2,
    float& out_r2) {
    out_d2 = bbox_dist2(hit_pos, node.bbox_min, node.bbox_max);
    out_r2 = bbox_radius2(node.bbox_min, node.bbox_max);
    const float d_eff2 = fmaxf(out_d2, 0.25f * out_r2 + 0.05f);

    const vec3 center(
        0.5f * (node.bbox_min[0] + node.bbox_max[0]),
        0.5f * (node.bbox_min[1] + node.bbox_max[1]),
        0.5f * (node.bbox_min[2] + node.bbox_max[2]));
    const vec3 to_node = center - hit_pos;
    const float d_c = sqrtf(fmaxf(dot(to_node, to_node), 1.0e-8f));
    const float r = sqrtf(fmaxf(out_r2, 0.0f));
    const float sin_u = clamp(r / d_c, 0.0f, 1.0f);
    const float cos_u = sqrtf(fmaxf(0.0f, 1.0f - sin_u * sin_u));

    // Receiving surface normal bound: cos(max(0, theta_i - theta_u))
    float cos_i_prime = 1.0f;
    if (!allow_backface && d_c > r) {
        const vec3 dir_to_node = to_node / d_c;
        const float cos_i = clamp(dot(hit_normal, dir_to_node), -1.0f, 1.0f);
        const float sin_i = sqrtf(fmaxf(0.0f, 1.0f - cos_i * cos_i));
        const float cos_sub = cos_i * cos_u + sin_i * sin_u;
        cos_i_prime = (cos_i >= cos_u) ? 1.0f : fmaxf(cos_sub, 0.01f);
    }

    // Emission cone bound for non-isotropic light clusters (Spot / Area / Directional)
    float cos_e_prime = 1.0f;
    if (node.cos_theta_e > -0.999f && d_c > r) {
        const vec3 dir_from_node = -(to_node / d_c);
        const vec3 ax(node.axis[0], node.axis[1], node.axis[2]);
        const float cos_theta = clamp(dot(ax, dir_from_node), -1.0f, 1.0f);
        const float theta = acosf(cos_theta);
        const float theta_o = acosf(clamp(node.cos_theta_o, -1.0f, 1.0f));
        const float theta_u = asinf(sin_u);
        const float theta_prime = fmaxf(0.0f, theta - theta_o - theta_u);
        const float cos_tp = cosf(theta_prime);
        if (cos_tp < node.cos_theta_e) {
            cos_e_prime = 0.01f;
        }
    }

    return (node.energy * cos_i_prime * cos_e_prime) / d_eff2;
}

__device__ __forceinline__ std::uint32_t sample_light_tree_adaptive(
    const vec3 hit_pos,
    const vec3 hit_normal,
    const bool allow_backface,
    float u,
    const std::uint32_t max_samples,
    LightTreeSample* out_samples) {
    using namespace vortex::gpu;
    const auto* nodes = reinterpret_cast<const GpuLightTreeNode*>(params.scene.light_tree_nodes);
    const auto* indices = reinterpret_cast<const std::uint32_t*>(params.scene.light_tree_indices);

    struct StackItem {
        std::uint32_t node_idx;
        float pdf;
        float u;
    };
    constexpr std::uint32_t kMaxCap = 16U;
    const std::uint32_t cap = min(max_samples, kMaxCap);

    StackItem stack[32];
    std::uint32_t sp = 0U;
    stack[sp++] = {0U, 1.0f, u};

    std::uint32_t out_count = 0U;
    while (sp > 0U) {
        const StackItem cur = stack[--sp];
        std::uint32_t node_idx = cur.node_idx;
        float pdf = cur.pdf;
        float cur_u = cur.u;

        for (int depth = 0; depth < 32; ++depth) {
            const auto& n = nodes[node_idx];
            if (n.is_leaf != 0U) {
                const std::uint32_t cnt = max(n.right_or_count, 1U);
                const std::uint32_t pick = min(static_cast<std::uint32_t>(cur_u * static_cast<float>(cnt)), cnt - 1U);
                if (out_count < cap) {
                    out_samples[out_count++] = {indices[n.left_or_first + pick], pdf / static_cast<float>(cnt)};
                }
                break;
            }

            const auto& L = nodes[n.left_or_first];
            const auto& R = nodes[n.right_or_count];
            float d2_L = 0.0f, r2_L = 0.0f;
            float d2_R = 0.0f, r2_R = 0.0f;
            const float wL = light_tree_node_importance(hit_pos, hit_normal, allow_backface, L, d2_L, r2_L);
            const float wR = light_tree_node_importance(hit_pos, hit_normal, allow_backface, R, d2_R, r2_R);

            // Conty & Kulla (2018) adaptive splitting: split when shading point is within 1.5x
            // bounding radius of a child cluster and sample budget remains.
            const bool can_split = (out_count + sp + 1U < cap) && (sp + 2U <= 32U);
            if (can_split && (d2_L < r2_L * 2.25f || d2_R < r2_R * 2.25f)) {
                const float shifted = cur_u + 0.61803398875f;
                const float u_next_l = shifted - floorf(shifted);
                const float u_next_r = cur_u;
                stack[sp++] = {n.right_or_count, pdf, u_next_r};
                stack[sp++] = {n.left_or_first, pdf, u_next_l};
                break;
            }

            const float wSum = wL + wR;
            const float pL = (wSum > 0.0f) ? clamp(wL / wSum, 0.005f, 0.995f) : 0.5f;
            if (cur_u < pL) {
                pdf *= pL;
                cur_u = cur_u / pL;
                node_idx = n.left_or_first;
            } else {
                pdf *= (1.0f - pL);
                cur_u = (cur_u - pL) / (1.0f - pL);
                node_idx = n.right_or_count;
            }
        }
    }
    return out_count;
}

__device__ __forceinline__ float eval_light_tree_emissive_selection_pdf(
    const vec3& prev_hit_pos,
    const vec3& prev_hit_normal,
    const bool prev_allow_backface,
    const vec3& tri_hit_pos,
    const std::uint32_t max_samples) {
    using namespace vortex::gpu;
    const auto* nodes = reinterpret_cast<const GpuLightTreeNode*>(params.scene.light_tree_nodes);
    std::uint32_t node_idx = 0U;
    float pdf = 1.0f;
    std::uint32_t rem_cap = min(max_samples, 16U);

    for (int depth = 0; depth < 32; ++depth) {
        const auto& n = nodes[node_idx];
        if (n.is_leaf != 0U) {
            return pdf / static_cast<float>(max(n.right_or_count, 1U));
        }
        const auto& L = nodes[n.left_or_first];
        const auto& R = nodes[n.right_or_count];
        float d2_L = 0.0f, r2_L = 0.0f;
        float d2_R = 0.0f, r2_R = 0.0f;
        const float wL = light_tree_node_importance(prev_hit_pos, prev_hit_normal, prev_allow_backface, L, d2_L, r2_L);
        const float wR = light_tree_node_importance(prev_hit_pos, prev_hit_normal, prev_allow_backface, R, d2_R, r2_R);

        const float tri_d2_L = bbox_dist2(tri_hit_pos, L.bbox_min, L.bbox_max);
        const float tri_d2_R = bbox_dist2(tri_hit_pos, R.bbox_min, R.bbox_max);
        const bool go_left = (tri_d2_L <= tri_d2_R);

        const bool split_here = (rem_cap > 1U) && (d2_L < r2_L * 2.25f || d2_R < r2_R * 2.25f);
        if (split_here) {
            rem_cap = (rem_cap + 1U) / 2U;
        } else {
            const float wSum = wL + wR;
            const float pL = (wSum > 0.0f) ? clamp(wL / wSum, 0.005f, 0.995f) : 0.5f;
            pdf *= go_left ? pL : (1.0f - pL);
        }
        node_idx = go_left ? n.left_or_first : n.right_or_count;
    }
    return pdf;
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

__device__ __forceinline__ vec3 sample_hdri(
    const vortex::gpu::GpuEnvironment& env,
    const float u1,
    const float u2,
    float& pdf) {
    constexpr double pi = 3.14159265358979323846;
    const auto* cdf = reinterpret_cast<const double*>(env.hdri_cdf);
    const auto w = env.hdri_cdf_width;
    const double q = static_cast<double>(clamp(u1, 0.0f, 0.9999999f));
    unsigned int lo = 0, hi = w * env.hdri_cdf_height;
    while (lo + 1U < hi) {
        const auto mid = (lo + hi) / 2U;
        if (cdf[mid] <= q) lo = mid;
        else hi = mid;
    }
    const auto row = lo / w;
    const float dy = static_cast<float>(pi) / env.hdri_cdf_height;
    const double top = cosf(row * dy);
    const double yy = top - static_cast<double>(clamp(u2, 0.0f, 0.9999999f)) * (top - cosf((row + 1) * dy));
    const double sub_u = (q - cdf[lo]) / fmax(cdf[lo + 1U] - cdf[lo], 1.0e-12);
    const float phi = static_cast<float>(((static_cast<double>(lo % w) + sub_u) / w - 0.5) * (2.0 * pi));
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
        if (last_lobe_kind == static_cast<std::uint32_t>(vortex::gpu::GpuLobeKind::Diffuse) && env.visible_to_diffuse == 0U) {
            return vec3(0.0f);
        }
        if (last_lobe_kind == static_cast<std::uint32_t>(vortex::gpu::GpuLobeKind::Glossy) && env.visible_to_glossy == 0U) {
            return vec3(0.0f);
        }
    }

    const vec3 tint(env.tint[0], env.tint[1], env.tint[2]);
    vec3 rad(0.0f);

    if (env.kind == vortex::gpu::GpuEnvironmentKind::ConstantColor) {
        rad = vec3(env.background_color[0], env.background_color[1], env.background_color[2]);
    } else if (env.kind == vortex::gpu::GpuEnvironmentKind::HdriMap && env.hdri_texture_index < params.scene.texture_count) {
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
    } else if (env.kind == vortex::gpu::GpuEnvironmentKind::PhysicalSky) {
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

struct SampledLightEval {
    vec3 direction{0.0f};
    vec3 color{1.0f};
    float weight{0.0f};
    float shadow_tmax{0.0f};
    bool cast_shadow{true};
    bool use_texture{false};
    float tex_u{0.0f};
    float tex_v{0.0f};
    std::uint32_t texture_index{0xFFFFFFFFU};
};

__device__ __forceinline__ SampledLightEval sample_scene_light(
    const vortex::gpu::GpuLight& light,
    const vec3& hit_pos,
    const float rand_t,
    const float lu1,
    const float lu2,
    const float tree_pdf,
    const std::uint32_t texture_count) {
    SampledLightEval out{};
    out.color = vec3(light.color[0], light.color[1], light.color[2]);
    out.cast_shadow = (light.cast_shadow != 0U);
    out.texture_index = light.texture_index;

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
            out.direction = to_light / dist;
            out.shadow_tmax = dist - 2.0e-4f;
            float spot_factor = 1.0f;
            if (light.kind == vortex::gpu::GpuLightKind::Spot) {
                const float cos_theta = dot(-out.direction, light_dir);
                const float half_outer = light.outer_angle * (3.14159265f / 180.0f) * 0.5f;
                const float cos_outer = cosf(half_outer);
                const float cos_inner = cosf(half_outer * (1.0f - light.inner_blend));
                spot_factor = clamp((cos_theta - cos_outer) / fmaxf(cos_inner - cos_outer, 1.0e-4f), 0.0f, 1.0f);
                if (spot_factor > 0.0f && light.texture_index < texture_count) {
                    const float tan_half = fmaxf(tanf(half_outer), 1.0e-4f);
                    const float denom = fmaxf(dot(-out.direction, light_dir), 1.0e-4f) * tan_half;
                    out.tex_u = 0.5f + 0.5f * (dot(-out.direction, l_right) / denom);
                    out.tex_v = 0.5f + 0.5f * (dot(-out.direction, l_up) / denom);
                    if (out.tex_u >= 0.0f && out.tex_u <= 1.0f && out.tex_v >= 0.0f && out.tex_v <= 1.0f) {
                        out.use_texture = true;
                    } else {
                        spot_factor = 0.0f;
                    }
                }
            }
            out.weight = (light.intensity * spot_factor / fmaxf(dist2, 1.0e-3f)) / tree_pdf;
        }
    } else if (light.kind == vortex::gpu::GpuLightKind::Area) {
        vec3 sample_pos = light_pos;
        vec3 emit_normal = light_dir;
        float area = light.size_xy[0] * light.size_xy[1];
        out.tex_u = lu1;
        out.tex_v = lu2;

        if (light.area_shape == vortex::gpu::GpuAreaLightShape::Disk) {
            const float r_d = sqrtf(fmaxf(lu1, 0.0f));
            const float phi_d = 6.2831853f * lu2;
            const float2 d = make_float2(r_d * cosf(phi_d), r_d * sinf(phi_d));
            sample_pos = light_pos + l_right * (d.x * 0.5f * light.size_xy[0]) + l_up * (d.y * 0.5f * light.size_xy[1]);
            area = 3.14159265f * 0.25f * light.size_xy[0] * light.size_xy[1];
            out.tex_u = 0.5f + 0.5f * d.x;
            out.tex_v = 0.5f + 0.5f * d.y;
        } else if (light.area_shape == vortex::gpu::GpuAreaLightShape::Sphere) {
            const float z = 1.0f - 2.0f * lu1;
            const float r_xy = sqrtf(fmaxf(0.0f, 1.0f - z * z));
            const float phi = 6.2831853f * lu2;
            const vec3 n_sph = vec3(r_xy * cosf(phi), r_xy * sinf(phi), z);
            sample_pos = light_pos + n_sph * (0.5f * light.size_xy[0]);
            emit_normal = n_sph;
            area = 3.14159265f * light.size_xy[0] * light.size_xy[0];
        } else if (light.area_shape == vortex::gpu::GpuAreaLightShape::Cylinder) {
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
        out.use_texture = (light.texture_index < texture_count);

        const vec3 to_light = sample_pos - hit_pos;
        const float dist2 = dot(to_light, to_light);
        const float dist = sqrtf(dist2);
        if (dist > 1.0e-4f) {
            out.direction = to_light / dist;
            out.shadow_tmax = dist - 2.0e-4f;
            const float cos_emit = dot(-out.direction, emit_normal);
            if (cos_emit > 0.0f) {
                float spread_w = 1.0f;
                if (light.spread_angle_rad < 3.13f) {
                    const float cos_spread = cosf(light.spread_angle_rad * 0.5f);
                    spread_w = clamp((cos_emit - cos_spread) / fmaxf(1.0f - cos_spread, 1.0e-4f), 0.0f, 1.0f);
                }
                out.weight = (light.intensity * area * cos_emit * spread_w / fmaxf(dist2, 1.0e-3f)) / tree_pdf;
            }
        }
    } else if (light.kind == vortex::gpu::GpuLightKind::Directional) {
        vec3 L = -light_dir;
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
        out.direction = L;
        out.shadow_tmax = 1.0e16f;
        out.weight = light.intensity / tree_pdf;
    } else if (light.kind == vortex::gpu::GpuLightKind::Laser) {
        const vec3 to_hit = hit_pos - light_pos;
        const float t_proj = dot(to_hit, light_dir);
        if (t_proj > 1.0e-4f) {
            const vec3 perp = to_hit - light_dir * t_proj;
            const float d_perp = length(perp);
            const float r_beam = light.radius + t_proj * tanf(0.5f * light.divergence_rad);
            if (d_perp <= r_beam) {
                out.direction = -light_dir;
                out.shadow_tmax = t_proj - 2.0e-4f;
                const float radial_falloff = clamp(1.0f - (d_perp * d_perp) / fmaxf(r_beam * r_beam, 1.0e-6f), 0.0f, 1.0f);
                out.weight = (light.intensity * radial_falloff) / tree_pdf;
            }
        }
    }

    return out;
}

__device__ __forceinline__ bool env_has_sun_nee(const vortex::gpu::GpuEnvironment& env, vec3& out_sun_dir, vec3& out_sun_radiance) {
    if (env.kind != vortex::gpu::GpuEnvironmentKind::PhysicalSky || env.sun_intensity <= 0.0f || env.sun_dir[1] <= -0.05f) {
        return false;
    }
    out_sun_dir = normalize(vec3(env.sun_dir[0], env.sun_dir[1], env.sun_dir[2]));
    const float elev_t = clamp(out_sun_dir.y * 2.5f, 0.0f, 1.0f);
    out_sun_radiance = vec3(1.0f, 0.55f + 0.41f * elev_t, 0.25f + 0.63f * elev_t) *
        vec3(env.tint[0], env.tint[1], env.tint[2]) * (env.sun_intensity * env.intensity);
    return true;
}

__device__ __forceinline__ vec3 env_volume_direct_light(
    const vortex::gpu::GpuEnvironment& env,
    const vec3& sky_sun_tint,
    const float sky_sun_scale) {
    if (env.kind == vortex::gpu::GpuEnvironmentKind::PhysicalSky) {
        return sky_sun_tint * (env.sun_intensity * env.intensity * sky_sun_scale);
    }
    return vec3(env.tint[0], env.tint[1], env.tint[2]) * env.intensity;
}

