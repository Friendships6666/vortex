// Vortex CUDA vector layer for Adobe's OpenPBR reference BSDF.
//
// Adobe ships a CUDA interop header, but it only supplies macros plus saturate()
// and aliases vec2/vec3/vec4 onto the built-in float2/float3/float4 aggregates.
// Those have no constructors, no component access (v[channel]), no .r/.g/.b
// swizzles and no arithmetic, while the BSDF body uses all of them, so the BSDF
// cannot compile against them. We therefore opt into OPENPBR_USE_CUSTOM_VEC_TYPES
// and provide a GLSL-compatible vector layer instead.
//
// IMPORTANT: include this header BEFORE <interop/openpbr_interop_cuda.h>, because
// that header references vec3 (swizzle helpers, saturate) even when custom types
// are enabled.
//
// It also requires nvcc flag --expt-relaxed-constexpr: Adobe declares its helpers
// as `static constexpr` (OPENPBR_CONSTEXPR_FUNCTION), which is host-only, and the
// BSDF calls them from device code.

#pragma once

#include <cuda_runtime.h>

#define OPENPBR_USE_CUSTOM_VEC_TYPES 1
#define OPENPBR_USE_CUSTOM_SATURATE 1

struct vec2 {
    union {
        struct { float x, y; };
        struct { float r, g; };
    };
    __host__ __device__ constexpr vec2() : x(0.0f), y(0.0f) {}
    __host__ __device__ constexpr vec2(float s) : x(s), y(s) {}
    __host__ __device__ constexpr vec2(float a, float b) : x(a), y(b) {}
    __host__ __device__ constexpr explicit vec2(float2 v) : x(v.x), y(v.y) {}
    __host__ __device__ float& operator[](int i) { return i == 0 ? x : y; }
    __host__ __device__ float operator[](int i) const { return i == 0 ? x : y; }
};

struct vec3 {
    union {
        struct { float x, y, z; };
        struct { float r, g, b; };
    };
    __host__ __device__ constexpr vec3() : x(0.0f), y(0.0f), z(0.0f) {}
    __host__ __device__ constexpr vec3(float s) : x(s), y(s), z(s) {}
    __host__ __device__ constexpr vec3(float a, float b, float c) : x(a), y(b), z(c) {}
    __host__ __device__ constexpr vec3(vec2 v, float c) : x(v.x), y(v.y), z(c) {}
    __host__ __device__ float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
    __host__ __device__ float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
};

struct vec4 {
    union {
        struct { float x, y, z, w; };
        struct { float r, g, b, a; };
    };
    __host__ __device__ constexpr vec4() : x(0.0f), y(0.0f), z(0.0f), w(0.0f) {}
    __host__ __device__ constexpr vec4(float s) : x(s), y(s), z(s), w(s) {}
    __host__ __device__ constexpr vec4(float p, float q, float s, float t) : x(p), y(q), z(s), w(t) {}
    __host__ __device__ constexpr vec4(vec2 v, float c, float d) : x(v.x), y(v.y), z(c), w(d) {}
    __host__ __device__ constexpr vec4(vec3 v, float d) : x(v.x), y(v.y), z(v.z), w(d) {}
    __host__ __device__ float& operator[](int i) { return i == 0 ? x : (i == 1 ? y : (i == 2 ? z : w)); }
    __host__ __device__ float operator[](int i) const { return i == 0 ? x : (i == 1 ? y : (i == 2 ? z : w)); }
};

// Conversions to / from CUDA native types, for interop with host-facing params.
__host__ __device__ inline float2 to_float2(vec2 v) { return make_float2(v.x, v.y); }
__host__ __device__ inline float3 to_float3(vec3 v) { return make_float3(v.x, v.y, v.z); }
__host__ __device__ inline vec2 from_float2(float2 v) { return vec2(v.x, v.y); }
__host__ __device__ inline vec3 from_float3(float3 v) { return vec3(v.x, v.y, v.z); }

// ---- vec2 operators -----------------------------------------------------
__host__ __device__ inline vec2 operator+(vec2 a, vec2 b) { return vec2(a.x + b.x, a.y + b.y); }
__host__ __device__ inline vec2 operator-(vec2 a, vec2 b) { return vec2(a.x - b.x, a.y - b.y); }
__host__ __device__ inline vec2 operator-(vec2 a) { return vec2(-a.x, -a.y); }
__host__ __device__ inline vec2 operator*(vec2 a, vec2 b) { return vec2(a.x * b.x, a.y * b.y); }
__host__ __device__ inline vec2 operator*(vec2 a, float s) { return vec2(a.x * s, a.y * s); }
__host__ __device__ inline vec2 operator*(float s, vec2 a) { return a * s; }
__host__ __device__ inline vec2 operator/(vec2 a, vec2 b) { return vec2(a.x / b.x, a.y / b.y); }
__host__ __device__ inline vec2 operator/(vec2 a, float s) { return vec2(a.x / s, a.y / s); }
__host__ __device__ inline vec2& operator+=(vec2& a, vec2 b) { a.x += b.x; a.y += b.y; return a; }

// ---- vec3 operators -----------------------------------------------------
__host__ __device__ inline vec3 operator+(vec3 a, vec3 b) { return vec3(a.x + b.x, a.y + b.y, a.z + b.z); }
__host__ __device__ inline vec3 operator-(vec3 a, vec3 b) { return vec3(a.x - b.x, a.y - b.y, a.z - b.z); }
__host__ __device__ inline vec3 operator-(vec3 a) { return vec3(-a.x, -a.y, -a.z); }
__host__ __device__ inline vec3 operator*(vec3 a, vec3 b) { return vec3(a.x * b.x, a.y * b.y, a.z * b.z); }
__host__ __device__ inline vec3 operator*(vec3 a, float s) { return vec3(a.x * s, a.y * s, a.z * s); }
__host__ __device__ inline vec3 operator*(float s, vec3 a) { return a * s; }
__host__ __device__ inline vec3 operator/(vec3 a, vec3 b) { return vec3(a.x / b.x, a.y / b.y, a.z / b.z); }
__host__ __device__ inline vec3 operator/(vec3 a, float s) { return vec3(a.x / s, a.y / s, a.z / s); }
__host__ __device__ inline vec3& operator+=(vec3& a, vec3 b) { a.x += b.x; a.y += b.y; a.z += b.z; return a; }
__host__ __device__ inline vec3& operator-=(vec3& a, vec3 b) { a.x -= b.x; a.y -= b.y; a.z -= b.z; return a; }
__host__ __device__ inline vec3& operator*=(vec3& a, vec3 b) { a.x *= b.x; a.y *= b.y; a.z *= b.z; return a; }
__host__ __device__ inline vec3& operator*=(vec3& a, float s) { a.x *= s; a.y *= s; a.z *= s; return a; }
__host__ __device__ inline vec3& operator/=(vec3& a, float s) { a.x /= s; a.y /= s; a.z /= s; return a; }

__host__ __device__ inline bool operator==(vec3 a, vec3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; }
__host__ __device__ inline bool operator!=(vec3 a, vec3 b) { return !(a == b); }
__host__ __device__ inline bool operator>(vec3 a, vec3 b) { return a.x > b.x && a.y > b.y && a.z > b.z; }
__host__ __device__ inline bool operator>=(vec3 a, vec3 b) { return a.x >= b.x && a.y >= b.y && a.z >= b.z; }
__host__ __device__ inline bool operator<(vec3 a, vec3 b) { return a.x < b.x && a.y < b.y && a.z < b.z; }
__host__ __device__ inline bool operator<=(vec3 a, vec3 b) { return a.x <= b.x && a.y <= b.y && a.z <= b.z; }
__host__ __device__ inline bool operator>=(vec2 a, vec2 b) { return a.x >= b.x && a.y >= b.y; }
__host__ __device__ inline bool operator<=(vec2 a, vec2 b) { return a.x <= b.x && a.y <= b.y; }

// ---- geometric ----------------------------------------------------------
__host__ __device__ inline float dot(vec2 a, vec2 b) { return a.x * b.x + a.y * b.y; }
__host__ __device__ inline float dot(vec3 a, vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__host__ __device__ inline vec3 cross(vec3 a, vec3 b) { return vec3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
__host__ __device__ inline float length(vec2 a) { return sqrtf(dot(a, a)); }
__host__ __device__ inline float length(vec3 a) { return sqrtf(dot(a, a)); }
__host__ __device__ inline vec2 normalize(vec2 a) { const float l = length(a); return l > 0.0f ? a / l : a; }
__host__ __device__ inline vec3 normalize(vec3 a) { const float l = length(a); return l > 0.0f ? a / l : a; }
__host__ __device__ inline vec3 reflect(vec3 i, vec3 n) { return i - n * (2.0f * dot(n, i)); }
__host__ __device__ inline vec3 faceforward(vec3 n, vec3 i, vec3 nref) { return dot(nref, i) < 0.0f ? n : -n; }

// ---- componentwise ------------------------------------------------------
__host__ __device__ inline vec2 abs(vec2 a) { return vec2(fabsf(a.x), fabsf(a.y)); }
__host__ __device__ inline vec3 abs(vec3 a) { return vec3(fabsf(a.x), fabsf(a.y), fabsf(a.z)); }
__host__ __device__ inline vec2 min(vec2 a, vec2 b) { return vec2(fminf(a.x, b.x), fminf(a.y, b.y)); }
__host__ __device__ inline vec3 min(vec3 a, vec3 b) { return vec3(fminf(a.x, b.x), fminf(a.y, b.y), fminf(a.z, b.z)); }
__host__ __device__ inline vec3 min(vec3 a, float s) { return vec3(fminf(a.x, s), fminf(a.y, s), fminf(a.z, s)); }
__host__ __device__ inline vec2 max(vec2 a, vec2 b) { return vec2(fmaxf(a.x, b.x), fmaxf(a.y, b.y)); }
__host__ __device__ inline vec3 max(vec3 a, vec3 b) { return vec3(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z)); }
__host__ __device__ inline vec3 max(vec3 a, float s) { return vec3(fmaxf(a.x, s), fmaxf(a.y, s), fmaxf(a.z, s)); }
__host__ __device__ inline vec2 clamp(vec2 v, float lo, float hi) { return vec2(fminf(fmaxf(v.x, lo), hi), fminf(fmaxf(v.y, lo), hi)); }
__host__ __device__ inline vec3 clamp(vec3 v, float lo, float hi) { return vec3(fminf(fmaxf(v.x, lo), hi), fminf(fmaxf(v.y, lo), hi), fminf(fmaxf(v.z, lo), hi)); }
__host__ __device__ inline vec3 clamp(vec3 v, vec3 lo, vec3 hi) { return vec3(fminf(fmaxf(v.x, lo.x), hi.x), fminf(fmaxf(v.y, lo.y), hi.y), fminf(fmaxf(v.z, lo.z), hi.z)); }
__host__ __device__ inline float clamp(float v, float lo, float hi) { return fminf(fmaxf(v, lo), hi); }

__host__ __device__ inline vec2 sqrt(vec2 v) { return vec2(sqrtf(v.x), sqrtf(v.y)); }
__host__ __device__ inline vec3 sqrt(vec3 v) { return vec3(sqrtf(v.x), sqrtf(v.y), sqrtf(v.z)); }
__host__ __device__ inline vec2 exp(vec2 v) { return vec2(expf(v.x), expf(v.y)); }
__host__ __device__ inline vec3 exp(vec3 v) { return vec3(expf(v.x), expf(v.y), expf(v.z)); }
__host__ __device__ inline vec2 log(vec2 v) { return vec2(logf(v.x), logf(v.y)); }
__host__ __device__ inline vec3 log(vec3 v) { return vec3(logf(v.x), logf(v.y), logf(v.z)); }
__host__ __device__ inline vec2 pow(vec2 a, vec2 b) { return vec2(powf(a.x, b.x), powf(a.y, b.y)); }
__host__ __device__ inline vec3 pow(vec3 a, vec3 b) { return vec3(powf(a.x, b.x), powf(a.y, b.y), powf(a.z, b.z)); }
__host__ __device__ inline vec3 pow(vec3 a, float s) { return vec3(powf(a.x, s), powf(a.y, s), powf(a.z, s)); }
__host__ __device__ inline vec2 sin(vec2 v) { return vec2(sinf(v.x), sinf(v.y)); }
__host__ __device__ inline vec3 sin(vec3 v) { return vec3(sinf(v.x), sinf(v.y), sinf(v.z)); }
__host__ __device__ inline vec2 cos(vec2 v) { return vec2(cosf(v.x), cosf(v.y)); }
__host__ __device__ inline vec3 cos(vec3 v) { return vec3(cosf(v.x), cosf(v.y), cosf(v.z)); }
__host__ __device__ inline vec3 tan(vec3 v) { return vec3(tanf(v.x), tanf(v.y), tanf(v.z)); }
__host__ __device__ inline vec2 floor(vec2 v) { return vec2(floorf(v.x), floorf(v.y)); }
__host__ __device__ inline vec3 floor(vec3 v) { return vec3(floorf(v.x), floorf(v.y), floorf(v.z)); }
__host__ __device__ inline vec2 ceil(vec2 v) { return vec2(ceilf(v.x), ceilf(v.y)); }
__host__ __device__ inline vec3 ceil(vec3 v) { return vec3(ceilf(v.x), ceilf(v.y), ceilf(v.z)); }
__host__ __device__ inline vec2 fract(vec2 v) { return v - floor(v); }
__host__ __device__ inline vec3 fract(vec3 v) { return v - floor(v); }
__host__ __device__ inline vec3 sign(vec3 v) {
    return vec3(v.x > 0.0f ? 1.0f : (v.x < 0.0f ? -1.0f : 0.0f),
                v.y > 0.0f ? 1.0f : (v.y < 0.0f ? -1.0f : 0.0f),
                v.z > 0.0f ? 1.0f : (v.z < 0.0f ? -1.0f : 0.0f));
}
__host__ __device__ inline vec3 step(float e, vec3 v) { return vec3(v.x < e ? 0.0f : 1.0f, v.y < e ? 0.0f : 1.0f, v.z < e ? 0.0f : 1.0f); }
__host__ __device__ inline float smoothstep(float e0, float e1, float x) { const float t = clamp((x - e0) / (e1 - e0), 0.0f, 1.0f); return t * t * (3.0f - 2.0f * t); }
__host__ __device__ inline vec3 smoothstep(float e0, float e1, vec3 v) { return vec3(smoothstep(e0, e1, v.x), smoothstep(e0, e1, v.y), smoothstep(e0, e1, v.z)); }
__host__ __device__ inline vec3 fma(vec3 a, vec3 b, vec3 c) { return vec3(fmaf(a.x, b.x, c.x), fmaf(a.y, b.y, c.y), fmaf(a.z, b.z, c.z)); }

// vec2 equality is required by the interop macros (equal()/all()).
__host__ __device__ inline bool operator==(vec2 a, vec2 b) { return a.x == b.x && a.y == b.y; }
__host__ __device__ inline bool operator!=(vec2 a, vec2 b) { return !(a == b); }
__host__ __device__ inline bool operator==(vec4 a, vec4 b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; }

// Scalar and vec2 saturate: the BSDF calls saturate() on floats as well, and
// OPENPBR_USE_CUSTOM_SATURATE suppresses Adobe's own scalar overload.
__host__ __device__ inline float saturate(float x) { return __saturatef(x); }
__host__ __device__ inline vec2 saturate(vec2 v) { return vec2(__saturatef(v.x), __saturatef(v.y)); }
__host__ __device__ inline vec3 saturate(vec3 v) { return vec3(__saturatef(v.x), __saturatef(v.y), __saturatef(v.z)); }
