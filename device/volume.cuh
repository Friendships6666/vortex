// NanoVDB & procedural 3D heterogeneous volume integration and atmosphere.
#pragma once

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
    const vec3 direct_inscatter = env_volume_direct_light(env, vec3(1.0f, 0.90f, 0.76f), 1.0f) * phase;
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
    if (va.kind != vortex::gpu::GpuVolumeKind::Homogeneous) {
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

        if (va.kind == vortex::gpu::GpuVolumeKind::Homogeneous && integ.volume_homogeneous_shortcut != 0U &&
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
        const vec3 sun_light = env_volume_direct_light(env, vec3(1.0f, 0.92f, 0.80f), 1.5f);
        const vec3 ambient_sky = vec3(0.18f, 0.22f, 0.30f) * env.intensity;

        if (va.kind == vortex::gpu::GpuVolumeKind::Homogeneous && integ.volume_homogeneous_shortcut != 0U &&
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
                    if (env.kind == vortex::gpu::GpuEnvironmentKind::PhysicalSky) {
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

