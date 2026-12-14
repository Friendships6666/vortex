#include <optix.h>
#include <cuda_runtime.h>

// OpenPBR vector layer must precede the Adobe interop header (see the header).
#include <openpbr_vec_cuda.hpp>
#include <interop/openpbr_interop_cuda.h>
#include <openpbr.h>

#include <vortex/triangle_launch.hpp>

extern "C" {
__constant__ vortex::device::LaunchParams params;
}

static __forceinline__ __device__ void set_payload_color(const float r, const float g, const float b) {
    optixSetPayload_0(__float_as_uint(r));
    optixSetPayload_1(__float_as_uint(g));
    optixSetPayload_2(__float_as_uint(b));
}

static __forceinline__ __device__ float payload_color(const unsigned int value) {
    return __uint_as_float(value);
}

static __forceinline__ __device__ unsigned int to_byte(const float value) {
    return static_cast<unsigned int>(fminf(fmaxf(value * 255.0F, 0.0F), 255.0F));
}

extern "C" __global__ void __raygen__rg() {
    const uint3 index = optixGetLaunchIndex();
    const uint3 dimensions = optixGetLaunchDimensions();
    const float2 pixel = make_float2(
        (static_cast<float>(index.x) + 0.5F) / static_cast<float>(dimensions.x),
        (static_cast<float>(index.y) + 0.5F) / static_cast<float>(dimensions.y));

    const float2 screen = make_float2(pixel.x * 2.0F - 1.0F, pixel.y * 2.0F - 1.0F);
    const float3 origin = make_float3(0.0F, 0.0F, 2.0F);
    const float3 direction = to_float3(normalize(vec3(screen.x, -screen.y, -2.0F)));
    unsigned int r = 0;
    unsigned int g = 0;
    unsigned int b = 0;
    optixTrace(
        static_cast<OptixTraversableHandle>(params.traversable),
        origin,
        direction,
        0.0F,
        1.0e16F,
        0.0F,
        OptixVisibilityMask(1),
        OPTIX_RAY_FLAG_NONE,
        0,
        0,
        0,
        r,
        g,
        b);

    const unsigned int packed = to_byte(payload_color(r)) |
        (to_byte(payload_color(g)) << 8U) |
        (to_byte(payload_color(b)) << 16U) |
        (255U << 24U);
    reinterpret_cast<unsigned int*>(params.output)[index.y * params.width + index.x] = packed;
}

extern "C" __global__ void __miss__ms() {
    set_payload_color(0.035F, 0.045F, 0.065F);
}

// Shaded with Adobe's OpenPBR reference BSDF (openpbr_prepare / openpbr_eval).
extern "C" __global__ void __closesthit__ch() {
    const vec3 view_direction = normalize(vec3(0.0F, 0.0F, 1.0F));
    const vec3 light_direction = normalize(vec3(-0.5F, 0.8F, 1.0F));

    OpenPBR_ResolvedInputs inputs = openpbr_make_default_resolved_inputs();
    inputs.base_color = vec3(params.base_color[0], params.base_color[1], params.base_color[2]);
    inputs.specular_roughness = params.roughness;
    inputs.geometry_basis = openpbr_make_identity_basis();
    inputs.geometry_coat_basis = inputs.geometry_basis;

    const OpenPBR_PreparedBsdf prepared = openpbr_prepare(
        inputs,
        vec3(1.0F, 1.0F, 1.0F),
        OpenPBR_BaseRgbWavelengths_nm,
        OpenPBR_VacuumIor,
        view_direction);
    const OpenPBR_DiffuseSpecular value = openpbr_eval(prepared, light_direction);
    const vec3 color = openpbr_get_sum_of_diffuse_specular(value);
    set_payload_color(color.x, color.y, color.z);
}
