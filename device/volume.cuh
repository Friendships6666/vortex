// Public device volume facade. The implementation is split into:
//   volume_field.cuh     - pure field/material/phase sampling
//   volume_transport.cuh - conservative tracking and path vertices
// Render-specific scene/light bindings are injected through Bridge by render.cu.
#pragma once

#include <volume_field.cuh>
#include <volume_transport.cuh>

// Analytic environment atmosphere layer (independent of explicit VolumeInstance media).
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
    const vec3 sun_light = env_volume_direct_light(env, vec3(1.0f, 0.92f, 0.80f), 1.5f);
    const float phase = volume_hg_phase(dot(ray_dir, sun_dir), env.atmo_anisotropy_g);
    const vec3 albedo = sigma_s / max(sigma_t, vec3(1.0e-5f));
    const vec3 inscatter = albedo * (vec3(1.0f) - tr) * (sun_light * phase);
    radiance += throughput * inscatter;
    throughput *= tr;
}
