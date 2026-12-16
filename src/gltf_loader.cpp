module;

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>
#include <mikktspace.h>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#ifdef VORTEX_HAS_WEBP
#include <webp/decode.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

module vortex;

namespace vortex {
namespace {

constexpr float kPi = 3.14159265358979323846F;

struct ScopedCgltf {
    cgltf_data* data{nullptr};
    ~ScopedCgltf() {
        if (data != nullptr) {
            cgltf_free(data);
        }
    }
};

WrapMode to_wrap_mode(cgltf_wrap_mode w) noexcept {
    switch (w) {
    case cgltf_wrap_mode_clamp_to_edge:
        return WrapMode::Clamp;
    case cgltf_wrap_mode_mirrored_repeat:
        return WrapMode::Mirror;
    case cgltf_wrap_mode_repeat:
    default:
        return WrapMode::Repeat;
    }
}

FilterMode to_filter_mode(cgltf_filter_type f) noexcept {
    switch (f) {
    case cgltf_filter_type_nearest:
    case cgltf_filter_type_nearest_mipmap_nearest:
    case cgltf_filter_type_nearest_mipmap_linear:
        return FilterMode::Nearest;
    default:
        return FilterMode::Linear;
    }
}

AlphaMode to_alpha_mode(cgltf_alpha_mode m) noexcept {
    switch (m) {
    case cgltf_alpha_mode_mask:
        return AlphaMode::Mask;
    case cgltf_alpha_mode_blend:
        return AlphaMode::Blend;
    case cgltf_alpha_mode_opaque:
    default:
        return AlphaMode::Opaque;
    }
}

Mat4 transpose_col_major_to_row_major(const cgltf_float col_major_mat[16]) noexcept {
    Mat4 row_major_out{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            row_major_out.row_major_values[r * 4 + c] = col_major_mat[c * 4 + r];
        }
    }
    return row_major_out;
}

Vec3 xform_point(const Mat4& mat_row_major, const Vec3& p) noexcept {
    return {
        mat_row_major.row_major_values[0] * p.x + mat_row_major.row_major_values[1] * p.y + mat_row_major.row_major_values[2] * p.z + mat_row_major.row_major_values[3],
        mat_row_major.row_major_values[4] * p.x + mat_row_major.row_major_values[5] * p.y + mat_row_major.row_major_values[6] * p.z + mat_row_major.row_major_values[7],
        mat_row_major.row_major_values[8] * p.x + mat_row_major.row_major_values[9] * p.y + mat_row_major.row_major_values[10] * p.z + mat_row_major.row_major_values[11],
    };
}

Vec3 xform_dir(const Mat4& mat_row_major, const Vec3& d) noexcept {
    return {
        mat_row_major.row_major_values[0] * d.x + mat_row_major.row_major_values[1] * d.y + mat_row_major.row_major_values[2] * d.z,
        mat_row_major.row_major_values[4] * d.x + mat_row_major.row_major_values[5] * d.y + mat_row_major.row_major_values[6] * d.z,
        mat_row_major.row_major_values[8] * d.x + mat_row_major.row_major_values[9] * d.y + mat_row_major.row_major_values[10] * d.z,
    };
}

Mat4 identity_mat4_row_major() noexcept {
    Mat4 m_row_major{};
    m_row_major.row_major_values[0] = 1.0F;
    m_row_major.row_major_values[5] = 1.0F;
    m_row_major.row_major_values[10] = 1.0F;
    m_row_major.row_major_values[15] = 1.0F;
    return m_row_major;
}

Mat4 mul_mat4_row_major(const Mat4& a_row_major, const Mat4& b_row_major) noexcept {
    Mat4 out_row_major{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0F;
            for (int k = 0; k < 4; ++k) {
                sum += a_row_major.row_major_values[r * 4 + k] * b_row_major.row_major_values[k * 4 + c];
            }
            out_row_major.row_major_values[r * 4 + c] = sum;
        }
    }
    return out_row_major;
}

Vec3 normalize_or(Vec3 v, Vec3 fallback) noexcept {
    const float len2 = v.x * v.x + v.y * v.y + v.z * v.z;
    if (len2 <= 1.0e-12F) {
        return fallback;
    }
    const float inv = 1.0F / std::sqrt(len2);
    return {v.x * inv, v.y * inv, v.z * inv};
}

Vec3 xform_normal_cofactor(const Mat4& mat_row_major, const Vec3& n) noexcept {
    const float* m = mat_row_major.row_major_values;
    const float c00 = m[5] * m[10] - m[6] * m[9];
    const float c01 = m[6] * m[8] - m[4] * m[10];
    const float c02 = m[4] * m[9] - m[5] * m[8];
    const float c10 = m[2] * m[9] - m[1] * m[10];
    const float c11 = m[0] * m[10] - m[2] * m[8];
    const float c12 = m[1] * m[8] - m[0] * m[9];
    const float c20 = m[1] * m[6] - m[2] * m[5];
    const float c21 = m[2] * m[4] - m[0] * m[6];
    const float c22 = m[0] * m[5] - m[1] * m[4];
    const Vec3 out{
        c00 * n.x + c01 * n.y + c02 * n.z,
        c10 * n.x + c11 * n.y + c12 * n.z,
        c20 * n.x + c21 * n.y + c22 * n.z,
    };
    return normalize_or(out, normalize_or(xform_dir(mat_row_major, n), Vec3{0.0F, 1.0F, 0.0F}));
}

void sample_animation_sampler(
    const cgltf_animation_sampler& sampler,
    float time_sec,
    float* out_vals,
    std::size_t num_comp,
    bool is_rotation) {
    if (sampler.input == nullptr || sampler.output == nullptr || sampler.input->count == 0) {
        return;
    }
    const std::size_t count = sampler.input->count;
    std::vector<float> times(count);
    cgltf_accessor_unpack_floats(sampler.input, times.data(), count);

    const std::size_t stride_comp =
        (sampler.interpolation == cgltf_interpolation_type_cubic_spline) ? (num_comp * 3U) : num_comp;
    std::vector<float> outputs(count * stride_comp);
    cgltf_accessor_unpack_floats(sampler.output, outputs.data(), outputs.size());

    auto read_key = [&](std::size_t k, std::size_t sub_offset) -> const float* {
        if (sampler.interpolation == cgltf_interpolation_type_cubic_spline) {
            return &outputs[k * num_comp * 3U + sub_offset * num_comp];
        }
        return &outputs[k * num_comp];
    };

    if (time_sec <= times.front() || count == 1) {
        const float* src = read_key(0, 1);
        std::copy_n(src, num_comp, out_vals);
    } else if (time_sec >= times.back()) {
        const float* src = read_key(count - 1, 1);
        std::copy_n(src, num_comp, out_vals);
    } else {
        std::size_t k = 0;
        for (std::size_t i = 0; i + 1 < count; ++i) {
            if (time_sec >= times[i] && time_sec <= times[i + 1]) {
                k = i;
                break;
            }
        }
        const float dt = std::max(times[k + 1] - times[k], 1.0e-6F);
        const float t = std::clamp((time_sec - times[k]) / dt, 0.0F, 1.0F);
        if (sampler.interpolation == cgltf_interpolation_type_step) {
            const float* src = read_key(k, 1);
            std::copy_n(src, num_comp, out_vals);
        } else if (sampler.interpolation == cgltf_interpolation_type_cubic_spline) {
            const float* p0 = read_key(k, 1);
            const float* b0 = read_key(k, 2);
            const float* a1 = read_key(k + 1, 0);
            const float* p1 = read_key(k + 1, 1);
            const float t2 = t * t;
            const float t3 = t2 * t;
            const float h00 = 2.0F * t3 - 3.0F * t2 + 1.0F;
            const float h10 = t3 - 2.0F * t2 + t;
            const float h01 = -2.0F * t3 + 3.0F * t2;
            const float h11 = t3 - t2;
            for (std::size_t c = 0; c < num_comp; ++c) {
                out_vals[c] = h00 * p0[c] + h10 * dt * b0[c] + h01 * p1[c] + h11 * dt * a1[c];
            }
        } else {
            const float* a = read_key(k, 1);
            const float* b = read_key(k + 1, 1);
            if (is_rotation && num_comp == 4) {
                float dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
                const float sign = (dot < 0.0F) ? -1.0F : 1.0F;
                dot = std::abs(dot);
                if (dot > 0.9995F) {
                    for (int c = 0; c < 4; ++c) {
                        out_vals[c] = a[c] * (1.0F - t) + sign * b[c] * t;
                    }
                } else {
                    const float theta0 = std::acos(std::clamp(dot, -1.0F, 1.0F));
                    const float theta = theta0 * t;
                    const float sin_theta = std::sin(theta);
                    const float sin_theta0 = std::sin(theta0);
                    const float s0 = std::cos(theta) - dot * sin_theta / sin_theta0;
                    const float s1 = sin_theta / sin_theta0;
                    for (int c = 0; c < 4; ++c) {
                        out_vals[c] = s0 * a[c] + s1 * sign * b[c];
                    }
                }
            } else {
                for (std::size_t c = 0; c < num_comp; ++c) {
                    out_vals[c] = a[c] * (1.0F - t) + b[c] * t;
                }
            }
        }
    }

    if (is_rotation && num_comp == 4) {
        const float n2 = out_vals[0] * out_vals[0] + out_vals[1] * out_vals[1] +
                         out_vals[2] * out_vals[2] + out_vals[3] * out_vals[3];
        if (n2 > 1.0e-12F) {
            const float inv = 1.0F / std::sqrt(n2);
            for (int c = 0; c < 4; ++c) {
                out_vals[c] *= inv;
            }
        }
    }
}

void apply_first_frame_animation(
    cgltf_data* data,
    const GltfLoadOptions& options,
    std::unordered_map<const cgltf_node*, std::vector<float>>& animated_morph_weights) {
    if (!options.load_animations_first_frame || data->animations_count == 0) {
        return;
    }
    const cgltf_animation& anim = data->animations[0];
    float eval_time = 0.0F;
    if (options.animation_time_seconds.has_value()) {
        eval_time = *options.animation_time_seconds;
    } else {
        float min_t = std::numeric_limits<float>::max();
        for (cgltf_size ci = 0; ci < anim.channels_count; ++ci) {
            const cgltf_animation_channel& ch = anim.channels[ci];
            if (ch.sampler != nullptr && ch.sampler->input != nullptr && ch.sampler->input->count > 0) {
                float t0 = 0.0F;
                if (cgltf_accessor_read_float(ch.sampler->input, 0, &t0, 1)) {
                    min_t = std::min(min_t, t0);
                }
            }
        }
        eval_time = (min_t < std::numeric_limits<float>::max()) ? min_t : 0.0F;
    }

    for (cgltf_size ci = 0; ci < anim.channels_count; ++ci) {
        const cgltf_animation_channel& ch = anim.channels[ci];
        if (ch.target_node == nullptr || ch.sampler == nullptr) {
            continue;
        }
        cgltf_node* node = ch.target_node;
        if (ch.target_path == cgltf_animation_path_type_translation) {
            sample_animation_sampler(*ch.sampler, eval_time, node->translation, 3, false);
            node->has_translation = 1;
            node->has_matrix = 0;
        } else if (ch.target_path == cgltf_animation_path_type_rotation) {
            sample_animation_sampler(*ch.sampler, eval_time, node->rotation, 4, true);
            node->has_rotation = 1;
            node->has_matrix = 0;
        } else if (ch.target_path == cgltf_animation_path_type_scale) {
            sample_animation_sampler(*ch.sampler, eval_time, node->scale, 3, false);
            node->has_scale = 1;
            node->has_matrix = 0;
        } else if (ch.target_path == cgltf_animation_path_type_weights) {
            const std::size_t in_count = ch.sampler->input ? ch.sampler->input->count : 0U;
            const cgltf_accessor* out_acc = ch.sampler->output;
            if (in_count > 0U && out_acc != nullptr) {
                const std::size_t out_floats = out_acc->count * cgltf_num_components(out_acc->type);
                const std::size_t denom =
                    in_count * ((ch.sampler->interpolation == cgltf_interpolation_type_cubic_spline) ? 3U : 1U);
                const std::size_t w_count = (denom > 0U) ? (out_floats / denom) : 0U;
                if (w_count > 0U) {
                    std::vector<float> w(w_count, 0.0F);
                    sample_animation_sampler(*ch.sampler, eval_time, w.data(), w_count, false);
                    animated_morph_weights[node] = std::move(w);
                }
            }
        }
    }
}

void generate_missing_normals(MeshAsset& mesh) {
    if (mesh.normals.size() == mesh.positions.size()) {
        return;
    }
    mesh.normals.assign(mesh.positions.size(), Vec3{0.0F, 0.0F, 0.0F});
    for (std::size_t t = 0; t + 2 < mesh.indices.size(); t += 3) {
        const std::uint32_t i0 = mesh.indices[t + 0];
        const std::uint32_t i1 = mesh.indices[t + 1];
        const std::uint32_t i2 = mesh.indices[t + 2];
        const Vec3& p0 = mesh.positions[i0];
        const Vec3& p1 = mesh.positions[i1];
        const Vec3& p2 = mesh.positions[i2];
        const Vec3 e1{p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
        const Vec3 e2{p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
        const Vec3 fn{
            e1.y * e2.z - e1.z * e2.y,
            e1.z * e2.x - e1.x * e2.z,
            e1.x * e2.y - e1.y * e2.x,
        };
        for (std::uint32_t idx : {i0, i1, i2}) {
            mesh.normals[idx].x += fn.x;
            mesh.normals[idx].y += fn.y;
            mesh.normals[idx].z += fn.z;
        }
    }
    for (auto& n : mesh.normals) {
        n = normalize_or(n, Vec3{0.0F, 1.0F, 0.0F});
    }
}

struct TangentInput {
    const MeshAsset& mesh;
    std::size_t first_index;
    std::size_t uv_set;
    std::vector<Vec4> corners;

    static TangentInput& from(const SMikkTSpaceContext* ctx) {
        return *static_cast<TangentInput*>(ctx->m_pUserData);
    }

    std::uint32_t vertex(int face, int corner) const {
        return mesh.indices[first_index + static_cast<std::size_t>(face) * 3U + corner];
    }
};

void generate_missing_tangents(MeshAsset& mesh, std::size_t first, std::size_t count,
                               std::size_t uv_set, std::size_t vertex_base, std::size_t vertex_count) {
    if (count == 0 || count / 3U > static_cast<std::size_t>(std::numeric_limits<int>::max() / 4) ||
        uv_set >= mesh.uv_sets.size()) return;
    for (std::size_t i = first; i < first + count; ++i) {
        if (mesh.indices[i] < vertex_base || mesh.indices[i] - vertex_base >= vertex_count) return;
    }
    TangentInput input{mesh, first, uv_set, std::vector<Vec4>(count)};
    SMikkTSpaceInterface callbacks{};
    callbacks.m_getNumFaces = [](const SMikkTSpaceContext* ctx) { return static_cast<int>(TangentInput::from(ctx).corners.size() / 3U); };
    callbacks.m_getNumVerticesOfFace = [](const SMikkTSpaceContext*, int) { return 3; };
    callbacks.m_getPosition = [](const SMikkTSpaceContext* ctx, float* out, int face, int corner) {
        const auto& in = TangentInput::from(ctx);
        const auto p = in.mesh.positions[in.vertex(face, corner)];
        out[0] = p.x; out[1] = p.y; out[2] = p.z;
    };
    callbacks.m_getNormal = [](const SMikkTSpaceContext* ctx, float* out, int face, int corner) {
        const auto& in = TangentInput::from(ctx);
        const auto n = in.mesh.normals[in.vertex(face, corner)];
        out[0] = n.x; out[1] = n.y; out[2] = n.z;
    };
    callbacks.m_getTexCoord = [](const SMikkTSpaceContext* ctx, float* out, int face, int corner) {
        const auto& in = TangentInput::from(ctx);
        const auto uv = in.mesh.uv_sets[in.uv_set][in.vertex(face, corner)];
        // Use the normal-map baking convention for generated frames only
        // (KhronosGroup/glTF#2056). Keep stored UVs and authored tangents unchanged.
        out[0] = uv.x; out[1] = 1.0F - uv.y;
    };
    callbacks.m_setTSpaceBasic = [](const SMikkTSpaceContext* ctx, const float* t, float sign, int face, int corner) {
        TangentInput::from(ctx).corners[static_cast<std::size_t>(face) * 3U + corner] = {t[0], t[1], t[2], sign};
    };
    const SMikkTSpaceContext context{&callbacks, &input};
    if (!genTangSpaceDefault(&context)) return;

    // MikkTSpace emits a frame per corner; never average incompatible frames at a shared vertex.
    mesh.tangents.resize(mesh.positions.size(), Vec4{1.0F, 0.0F, 0.0F, 1.0F});
    std::vector<bool> assigned(vertex_count);
    std::unordered_multimap<std::uint32_t, std::uint32_t> splits;
    const auto same = [](Vec4 a, Vec4 b) { return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w; };
    for (std::size_t i = 0; i < count; ++i) {
        auto& index = mesh.indices[first + i];
        const auto t = input.corners[i];
        if (t.w == 0.0F) continue;
        if (!assigned[index - vertex_base]) {
            assigned[index - vertex_base] = true;
            mesh.tangents[index] = t;
        } else if (!same(mesh.tangents[index], t)) {
            const auto [begin, end] = splits.equal_range(index);
            const auto match = std::find_if(begin, end, [&](const auto& split) { return same(mesh.tangents[split.second], t); });
            if (match != end) {
                index = match->second;
                continue;
            }
            if (mesh.positions.size() >= std::numeric_limits<std::uint32_t>::max()) return;
            const auto duplicate = static_cast<std::uint32_t>(mesh.positions.size());
            splits.emplace(index, duplicate);
            mesh.positions.push_back(mesh.positions[index]);
            mesh.normals.push_back(mesh.normals[index]);
            if (!mesh.colors.empty()) mesh.colors.push_back(mesh.colors[index]);
            for (auto& uv : mesh.uv_sets) uv.push_back(uv[index]);
            mesh.tangents.push_back(t);
            index = duplicate;
        }
    }
}

SceneLoadResult convert_cgltf_to_scene(
    cgltf_data* data,
    const std::filesystem::path& base_dir,
    const GltfLoadOptions& options) {
    std::unordered_map<const cgltf_node*, std::vector<float>> animated_morph_weights;
    apply_first_frame_animation(data, options, animated_morph_weights);

    SceneData scene{};
    scene.scene_settings.environment = {
        .kind = EnvironmentKind::PhysicalSky,
        .intensity = 0.85F,
        .physical_sky = {.sun_elevation = 35.0F, .sun_azimuth = -35.0F, .sun_intensity = 2.4F},
    };
    scene.scene_settings.denoiser = {.enabled = true, .backend = DenoiserBackend::OptiX};
    scene.scene_settings.integrator = {
        .bounces = {.max_bounces = 10, .diffuse_bounces = 8, .glossy_bounces = 6, .transmission_bounces = 8},
        .acceleration = {.enable_ser = true, .enable_path_guiding = true},
    };

    // 1. Decode textures (keyed by (cgltf_texture*, color_space))
    struct TexKey {
        const cgltf_texture* tex{};
        ColorSpace cs{};
        bool operator==(const TexKey& o) const noexcept { return tex == o.tex && cs == o.cs; }
    };
    struct TexKeyHash {
        std::size_t operator()(const TexKey& k) const noexcept {
            return std::hash<const void*>{}(k.tex) ^ (static_cast<std::size_t>(k.cs) << 1U);
        }
    };
    std::unordered_map<TexKey, Id, TexKeyHash> tex_id_map;
    Id next_tex_id = 1;

    auto acquire_tex_id = [&](const cgltf_texture* ctex, ColorSpace cs) -> Id {
        if (ctex == nullptr) {
            return 0U;
        }
        const cgltf_image* img = (ctex->image != nullptr) ? ctex->image : ctex->webp_image;
        if (img == nullptr) {
            return 0U;
        }
        const TexKey key{ctex, cs};
        if (const auto it = tex_id_map.find(key); it != tex_id_map.end()) {
            return it->second;
        }
        int w = 0, h = 0, comp = 0;
        stbi_uc* pixels = nullptr;
        bool is_webp_alloc = false;
        auto free_pixels = [&]() {
            if (pixels == nullptr) return;
#ifdef VORTEX_HAS_WEBP
            if (is_webp_alloc) {
                WebPFree(pixels);
                pixels = nullptr;
                return;
            }
#endif
            stbi_image_free(pixels);
            pixels = nullptr;
        };
        if (img->buffer_view != nullptr && img->buffer_view->buffer != nullptr &&
            img->buffer_view->buffer->data != nullptr) {
            const auto* raw = static_cast<const stbi_uc*>(img->buffer_view->buffer->data) +
                              img->buffer_view->offset;
            const std::size_t raw_sz = img->buffer_view->size;
            const bool want_webp = (ctex->has_webp != 0) ||
                (img->mime_type != nullptr && std::strcmp(img->mime_type, "image/webp") == 0);
            if (!want_webp) {
                pixels = stbi_load_from_memory(raw, static_cast<int>(raw_sz), &w, &h, &comp, 4);
            }
#ifdef VORTEX_HAS_WEBP
            if (pixels == nullptr) {
                if (std::uint8_t* wp = WebPDecodeRGBA(raw, raw_sz, &w, &h); wp != nullptr) {
                    pixels = wp;
                    is_webp_alloc = true;
                }
            }
#endif
        } else if (img->uri != nullptr && std::strncmp(img->uri, "data:", 5) != 0) {
            const std::filesystem::path img_path = base_dir.empty()
                ? std::filesystem::path(img->uri)
                : (base_dir / img->uri);
            pixels = stbi_load(img_path.string().c_str(), &w, &h, &comp, 4);
#ifdef VORTEX_HAS_WEBP
            if (pixels == nullptr) {
                std::ifstream wfs(img_path, std::ios::binary | std::ios::ate);
                if (wfs.is_open()) {
                    const auto fsz = static_cast<std::size_t>(wfs.tellg());
                    wfs.seekg(0);
                    std::vector<std::uint8_t> wbytes(fsz);
                    if (wfs.read(reinterpret_cast<char*>(wbytes.data()), static_cast<std::streamsize>(fsz))) {
                        if (std::uint8_t* wp = WebPDecodeRGBA(wbytes.data(), wbytes.size(), &w, &h); wp != nullptr) {
                            pixels = wp;
                            is_webp_alloc = true;
                        }
                    }
                }
            }
#endif
        }
        if (pixels == nullptr || w <= 0 || h <= 0) {
            free_pixels();
            return 0U;
        }

        TextureAsset ta{
            .id = next_tex_id++,
            .width = static_cast<std::uint32_t>(w),
            .height = static_cast<std::uint32_t>(h),
            .format = (cs == ColorSpace::SRGB) ? PixelFormat::RGBA8_SRGB : PixelFormat::RGBA8_UNorm,
            .color_space = cs,
            .wrap_u = (ctex->sampler != nullptr) ? to_wrap_mode(ctex->sampler->wrap_s) : WrapMode::Repeat,
            .wrap_v = (ctex->sampler != nullptr) ? to_wrap_mode(ctex->sampler->wrap_t) : WrapMode::Repeat,
            .filter = (ctex->sampler != nullptr) ? to_filter_mode(ctex->sampler->mag_filter) : FilterMode::Linear,
        };
        const std::size_t nbytes = static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4U;
        ta.pixels.resize(nbytes);
        std::memcpy(ta.pixels.data(), pixels, nbytes);
        free_pixels();

        tex_id_map[key] = ta.id;
        scene.resource_pool.textures.push_back(std::move(ta));
        return tex_id_map[key];
    };

    auto make_tex_binding = [&](
        const cgltf_texture_view& tv,
        std::uint8_t channel,
        Vec4 factor,
        ColorSpace cs) -> std::optional<TextureBinding> {
        const Id tid = acquire_tex_id(tv.texture, cs);
        if (tid == 0U) {
            return std::nullopt;
        }
        TextureBinding tb{
            .texture_id = tid,
            .uv_set = static_cast<std::uint8_t>(std::max<cgltf_int>(0, tv.texcoord)),
            .channel = channel,
            .factor = factor,
        };
        if (tv.has_transform) {
            tb.uv_offset = {tv.transform.offset[0], tv.transform.offset[1]};
            tb.uv_scale = {tv.transform.scale[0], tv.transform.scale[1]};
            tb.uv_rotation = tv.transform.rotation;
            if (tv.transform.has_texcoord) {
                tb.uv_set = static_cast<std::uint8_t>(std::max<cgltf_int>(0, tv.transform.texcoord));
            }
        }
        return tb;
    };

    // 2. Materials -> OpenPbrShader + ArtProfile
    std::unordered_map<const cgltf_material*, Id> profile_by_mat;
    Id next_art_id = 1;
    auto create_profile_from_shader = [&](OpenPbrShader sh) -> Id {
        const Id surf_id = next_art_id++;
        const Id prof_id = next_art_id++;
        scene.art_pool.surfaces.push_back(SurfaceShaderAsset{.id = surf_id, .surface = std::move(sh)});
        scene.art_pool.profiles.push_back(ArtProfile{.id = prof_id, .surface_id = surf_id});
        return prof_id;
    };

    const Id default_profile_id = create_profile_from_shader(OpenPbrShader{});

    for (cgltf_size mi = 0; mi < data->materials_count; ++mi) {
        const cgltf_material& mat = data->materials[mi];
        OpenPbrShader sh{};
        sh.alpha_mode = to_alpha_mode(mat.alpha_mode);
        sh.alpha_cutoff = mat.alpha_cutoff;
        sh.double_sided = mat.double_sided != 0;
        sh.unlit = mat.unlit != 0;

        if (mat.has_pbr_metallic_roughness) {
            const auto& mr = mat.pbr_metallic_roughness;
            const Vec4 bc_f{mr.base_color_factor[0], mr.base_color_factor[1], mr.base_color_factor[2], mr.base_color_factor[3]};
            if (auto tb = make_tex_binding(mr.base_color_texture, 0U, bc_f, ColorSpace::SRGB)) {
                sh.base_color = *tb;
            } else {
                sh.base_color = Vec3{bc_f.x, bc_f.y, bc_f.z};
            }
            sh.geometry_opacity = bc_f.w;

            const Vec4 mr_f{1.0F, mr.roughness_factor, mr.metallic_factor, 1.0F};
            if (auto tb = make_tex_binding(mr.metallic_roughness_texture, 2U, mr_f, ColorSpace::Linear)) {
                sh.base_metalness = *tb;
                tb->channel = 1U;
                sh.specular_roughness = *tb;
            } else {
                sh.base_metalness = mr.metallic_factor;
                sh.specular_roughness = mr.roughness_factor;
            }
        }

        if (auto tb = make_tex_binding(mat.normal_texture, 0U, {1.0F, 1.0F, 1.0F, 1.0F}, ColorSpace::Linear)) {
            sh.normal_map = *tb;
            sh.normal_scale = mat.normal_texture.scale;
        }
        if (auto tb = make_tex_binding(mat.occlusion_texture, 0U, {1.0F, 1.0F, 1.0F, 1.0F}, ColorSpace::Linear)) {
            sh.occlusion_map = *tb;
            sh.occlusion_strength = mat.occlusion_texture.scale;
        }

        const float emit_str = mat.has_emissive_strength ? mat.emissive_strength.emissive_strength : 1.0F;
        const Vec4 em_f{mat.emissive_factor[0], mat.emissive_factor[1], mat.emissive_factor[2], 1.0F};
        if (auto tb = make_tex_binding(mat.emissive_texture, 0U, em_f, ColorSpace::SRGB)) {
            sh.emission_color = *tb;
            sh.emission_luminance = emit_str;
        } else {
            sh.emission_color = Vec3{em_f.x, em_f.y, em_f.z};
            const bool has_emit = (em_f.x > 0.0F || em_f.y > 0.0F || em_f.z > 0.0F);
            sh.emission_luminance = has_emit ? emit_str : 0.0F;
        }

        if (mat.has_ior) {
            sh.specular_ior = mat.ior.ior;
        }
        if (mat.has_specular) {
            // In glTF 2.0 KHR_materials_specular, specularFactor only applies to dielectric surfaces,
            // whereas OpenPBR multiplies base_metalness by specular_weight.
            const float metal_f = mat.has_pbr_metallic_roughness ? mat.pbr_metallic_roughness.metallic_factor : 0.0F;
            const bool pure_metal = mat.has_pbr_metallic_roughness &&
                metal_f >= 0.999F &&
                mat.pbr_metallic_roughness.metallic_roughness_texture.texture == nullptr;
            if (!pure_metal) {
                const Vec4 sp_f{mat.specular.specular_color_factor[0], mat.specular.specular_color_factor[1], mat.specular.specular_color_factor[2], mat.specular.specular_factor};
                if (auto tb = make_tex_binding(mat.specular.specular_texture, 3U, sp_f, ColorSpace::Linear)) {
                    sh.specular_weight = *tb;
                } else {
                    sh.specular_weight = mat.specular.specular_factor;
                }
                if (auto tb = make_tex_binding(mat.specular.specular_color_texture, 0U, sp_f, ColorSpace::SRGB)) {
                    sh.specular_color = *tb;
                } else {
                    sh.specular_color = Vec3{sp_f.x, sp_f.y, sp_f.z};
                }
            }
        }
        if (mat.has_clearcoat) {
            // KHR_materials_clearcoat fixes the coat IOR at 1.5 and uses Fresnel attenuation without OpenPBR coat darkening.
            sh.coat_ior = 1.5F;
            sh.coat_darkening = 0.0F;
            const Vec4 cc_f{mat.clearcoat.clearcoat_factor, mat.clearcoat.clearcoat_roughness_factor, 1.0F, 1.0F};
            if (auto tb = make_tex_binding(mat.clearcoat.clearcoat_texture, 0U, cc_f, ColorSpace::Linear)) {
                sh.coat_weight = *tb;
            } else {
                sh.coat_weight = mat.clearcoat.clearcoat_factor;
            }
            if (auto tb = make_tex_binding(mat.clearcoat.clearcoat_roughness_texture, 1U, cc_f, ColorSpace::Linear)) {
                sh.coat_roughness = *tb;
            } else {
                sh.coat_roughness = mat.clearcoat.clearcoat_roughness_factor;
            }
            if (auto tb = make_tex_binding(mat.clearcoat.clearcoat_normal_texture, 0U, {1.0F, 1.0F, 1.0F, 1.0F}, ColorSpace::Linear)) {
                sh.coat_normal_map = *tb;
                sh.coat_normal_scale = mat.clearcoat.clearcoat_normal_texture.scale;
            }
        }
        if (mat.has_sheen) {
            const Vec4 sh_f{mat.sheen.sheen_color_factor[0], mat.sheen.sheen_color_factor[1], mat.sheen.sheen_color_factor[2], 1.0F};
            if (auto tb = make_tex_binding(mat.sheen.sheen_color_texture, 0U, sh_f, ColorSpace::SRGB)) {
                sh.fuzz_color = *tb;
                sh.fuzz_weight = 1.0F;
            } else {
                sh.fuzz_color = Vec3{sh_f.x, sh_f.y, sh_f.z};
                sh.fuzz_weight = (sh_f.x > 0.0F || sh_f.y > 0.0F || sh_f.z > 0.0F) ? 1.0F : 0.0F;
            }
            const float roughness = mat.sheen.sheen_roughness_factor;
            if (auto tb = make_tex_binding(mat.sheen.sheen_roughness_texture, 3U,
                                           {1.0F, 1.0F, 1.0F, roughness}, ColorSpace::Linear)) {
                sh.fuzz_roughness = *tb;
            } else {
                sh.fuzz_roughness = roughness;
            }
        }
        if (mat.has_transmission) {
            const Vec4 tr_f{mat.transmission.transmission_factor, 1.0F, 1.0F, 1.0F};
            if (auto tb = make_tex_binding(mat.transmission.transmission_texture, 0U, tr_f, ColorSpace::Linear)) {
                sh.transmission_weight = *tb;
            } else {
                sh.transmission_weight = mat.transmission.transmission_factor;
            }
            sh.transmission_color = sh.base_color;
            sh.geometry_thin_walled = !mat.has_volume || (mat.volume.thickness_factor <= 0.0F);
        }
        if (mat.has_transmission && mat.has_volume && !sh.geometry_thin_walled) {
            const float distance = mat.volume.attenuation_distance;
            // cgltf represents glTF's default infinite attenuation distance as FLT_MAX.
            // Do not use attenuationColor as a surface tint in a non-absorbing medium.
            if (std::isfinite(distance) && distance > 0.0F && distance < std::numeric_limits<float>::max()) {
                const float* ac = mat.volume.attenuation_color;
                if (ac[0] < 1.0F || ac[1] < 1.0F || ac[2] < 1.0F) {
                    // OpenPBR's transmission_color denotes bulk absorption when depth is positive.
                    sh.transmission_color = Vec3{ac[0], ac[1], ac[2]};
                    sh.transmission_depth = distance;
                }
            }
        }
        if (mat.has_iridescence) {
            const Vec4 ir_f{mat.iridescence.iridescence_factor, 1.0F, 1.0F, 1.0F};
            if (auto tb = make_tex_binding(mat.iridescence.iridescence_texture, 0U, ir_f, ColorSpace::Linear)) {
                sh.thin_film_weight = *tb;
            } else {
                sh.thin_film_weight = mat.iridescence.iridescence_factor;
            }
            sh.thin_film_ior = mat.iridescence.iridescence_ior;
            const float min_um = std::max(mat.iridescence.iridescence_thickness_min, 0.0F) * 0.001F;
            const float max_um = std::max(mat.iridescence.iridescence_thickness_max, 0.0F) * 0.001F;
            const float span_um = std::max(max_um - min_um, 0.0F);
            if (auto tb = make_tex_binding(
                    mat.iridescence.iridescence_thickness_texture, 1U,
                    {span_um, span_um, span_um, 1.0F}, ColorSpace::Linear)) {
                sh.thin_film_thickness_min = min_um;
                sh.thin_film_thickness = *tb;
            } else {
                sh.thin_film_thickness_min = 0.0F;
                sh.thin_film_thickness = max_um;
            }
        }
        if (mat.has_anisotropy) {
            sh.specular_roughness_anisotropy = mat.anisotropy.anisotropy_strength;
            // glTF anisotropyRotation is in radians; OpenPBR adapter expects normalized turns [0, 1).
            sh.specular_anisotropy_rotation = mat.anisotropy.anisotropy_rotation * (1.0F / 6.28318530718F);
            if (auto tb = make_tex_binding(
                    mat.anisotropy.anisotropy_texture, 0U, {1.0F, 1.0F, 1.0F, 1.0F}, ColorSpace::Linear)) {
                sh.specular_anisotropy_map = *tb;
            }
        }
        if (mat.has_dispersion) {
            sh.transmission_dispersion_scale = 1.0F;
            sh.transmission_dispersion_abbe_number = mat.dispersion.dispersion > 0.0F
                ? (20.0F / mat.dispersion.dispersion)
                : 20.0F;
        }
        if (mat.has_diffuse_transmission) {
            const auto& dt = mat.diffuse_transmission;
            const Vec4 dt_w_f{1.0F, 1.0F, 1.0F, dt.diffuse_transmission_factor};
            if (auto tb = make_tex_binding(dt.diffuse_transmission_texture, 3U, dt_w_f, ColorSpace::Linear)) {
                sh.diffuse_transmission_weight = *tb;
            } else {
                sh.diffuse_transmission_weight = dt.diffuse_transmission_factor;
            }
            const Vec4 dt_c_f{
                dt.diffuse_transmission_color_factor[0],
                dt.diffuse_transmission_color_factor[1],
                dt.diffuse_transmission_color_factor[2],
                1.0F,
            };
            if (auto tb = make_tex_binding(dt.diffuse_transmission_color_texture, 0U, dt_c_f, ColorSpace::SRGB)) {
                sh.diffuse_transmission_color = *tb;
            } else {
                sh.diffuse_transmission_color = Vec3{dt_c_f.x, dt_c_f.y, dt_c_f.z};
            }
        }

        profile_by_mat[&mat] = create_profile_from_shader(std::move(sh));
    }

    // 3. Meshes -> MeshAsset + MeshSlices
    struct SkinVertexInfluences {
        std::uint16_t joints[8]{};
        float weights[8]{};
        std::uint8_t count{0U};
    };
    struct TangentRange { std::size_t first, count, uv_set, vertex_base, vertex_count; };
    struct MorphTargetData {
        std::vector<Vec3> position_deltas;
        std::vector<Vec3> normal_deltas;
        std::vector<Vec3> tangent_deltas;
        std::vector<Vec2> uv0_deltas;
        std::vector<Vec2> uv1_deltas;
        std::vector<Vec4> color_deltas;
    };
    struct BuiltMeshInfo {
        Id mesh_id{};
        std::vector<MeshSlice> slices;
        Vec3 bmin{1e30F, 1e30F, 1e30F};
        Vec3 bmax{-1e30F, -1e30F, -1e30F};
        MeshAsset base_mesh;
        bool has_source_normals{false};
        bool has_skin_weights{false};
        std::vector<SkinVertexInfluences> skin_influences;
        std::vector<TangentRange> tangent_ranges;
        std::vector<MorphTargetData> morph_targets;
        std::vector<float> default_morph_weights;
        bool pushed_unskinned{false};
    };
    auto apply_morph_targets = [](MeshAsset& ma, const BuiltMeshInfo& info, const std::vector<float>& weights) {
        const std::size_t vcount = ma.positions.size();
        const std::size_t tcount = std::min(info.morph_targets.size(), weights.size());
        bool touched_normals = false;
        bool touched_tangents = false;
        for (std::size_t ti = 0; ti < tcount; ++ti) {
            const float w = weights[ti];
            if (std::abs(w) <= 1.0e-7F) {
                continue;
            }
            const auto& mt = info.morph_targets[ti];
            if (mt.position_deltas.size() == vcount) {
                for (std::size_t v = 0; v < vcount; ++v) {
                    ma.positions[v].x += w * mt.position_deltas[v].x;
                    ma.positions[v].y += w * mt.position_deltas[v].y;
                    ma.positions[v].z += w * mt.position_deltas[v].z;
                }
            }
            if (mt.normal_deltas.size() == vcount && ma.normals.size() == vcount) {
                touched_normals = true;
                for (std::size_t v = 0; v < vcount; ++v) {
                    ma.normals[v].x += w * mt.normal_deltas[v].x;
                    ma.normals[v].y += w * mt.normal_deltas[v].y;
                    ma.normals[v].z += w * mt.normal_deltas[v].z;
                }
            }
            if (mt.tangent_deltas.size() == vcount && ma.tangents.size() == vcount) {
                touched_tangents = true;
                for (std::size_t v = 0; v < vcount; ++v) {
                    ma.tangents[v].x += w * mt.tangent_deltas[v].x;
                    ma.tangents[v].y += w * mt.tangent_deltas[v].y;
                    ma.tangents[v].z += w * mt.tangent_deltas[v].z;
                }
            }
            if (mt.uv0_deltas.size() == vcount && !ma.uv_sets.empty() && ma.uv_sets[0].size() == vcount) {
                for (std::size_t v = 0; v < vcount; ++v) {
                    ma.uv_sets[0][v].x += w * mt.uv0_deltas[v].x;
                    ma.uv_sets[0][v].y += w * mt.uv0_deltas[v].y;
                }
            }
            if (mt.uv1_deltas.size() == vcount && ma.uv_sets.size() > 1U && ma.uv_sets[1].size() == vcount) {
                for (std::size_t v = 0; v < vcount; ++v) {
                    ma.uv_sets[1][v].x += w * mt.uv1_deltas[v].x;
                    ma.uv_sets[1][v].y += w * mt.uv1_deltas[v].y;
                }
            }
            if (mt.color_deltas.size() == vcount) {
                if (ma.colors.empty()) {
                    ma.colors.resize(vcount, Vec4{1.0F, 1.0F, 1.0F, 1.0F});
                }
                for (std::size_t v = 0; v < vcount; ++v) {
                    ma.colors[v].x += w * mt.color_deltas[v].x;
                    ma.colors[v].y += w * mt.color_deltas[v].y;
                    ma.colors[v].z += w * mt.color_deltas[v].z;
                    ma.colors[v].w += w * mt.color_deltas[v].w;
                }
            }
        }
        if (touched_normals) {
            for (std::size_t v = 0; v < vcount; ++v) {
                ma.normals[v] = normalize_or(ma.normals[v], Vec3{0.0F, 1.0F, 0.0F});
            }
        }
        if (touched_tangents) {
            for (std::size_t v = 0; v < vcount; ++v) {
                const Vec3 t1 = normalize_or({ma.tangents[v].x, ma.tangents[v].y, ma.tangents[v].z}, Vec3{1.0F, 0.0F, 0.0F});
                ma.tangents[v] = Vec4{t1.x, t1.y, t1.z, ma.tangents[v].w};
            }
        }
    };
    std::unordered_map<const cgltf_mesh*, BuiltMeshInfo> mesh_map;
    Id next_mesh_id = 1;

    for (cgltf_size mi = 0; mi < data->meshes_count; ++mi) {
        const cgltf_mesh& cmesh = data->meshes[mi];
        MeshAsset ma{.id = next_mesh_id++};
        BuiltMeshInfo info{.mesh_id = ma.id};
        std::vector<TangentRange>& tangent_ranges = info.tangent_ranges;
        cgltf_size max_targets = 0;
        for (cgltf_size pi = 0; pi < cmesh.primitives_count; ++pi) {
            if (cmesh.primitives[pi].type == cgltf_primitive_type_triangles) {
                max_targets = std::max(max_targets, cmesh.primitives[pi].targets_count);
            }
        }
        info.morph_targets.resize(max_targets);
        info.default_morph_weights.assign(max_targets, 0.0F);
        for (cgltf_size wi = 0; wi < std::min<cgltf_size>(cmesh.weights_count, max_targets); ++wi) {
            info.default_morph_weights[wi] = cmesh.weights[wi];
        }

        for (cgltf_size pi = 0; pi < cmesh.primitives_count; ++pi) {
            const cgltf_primitive& prim = cmesh.primitives[pi];
            if (prim.type != cgltf_primitive_type_triangles) {
                continue;
            }
            const cgltf_accessor* pos_acc = cgltf_find_accessor(&prim, cgltf_attribute_type_position, 0);
            if (pos_acc == nullptr || pos_acc->count == 0) {
                continue;
            }
            const std::size_t vbase = ma.positions.size();
            const std::size_t vcount = pos_acc->count;

            std::vector<float> tmp3(vcount * 3U);
            cgltf_accessor_unpack_floats(pos_acc, tmp3.data(), tmp3.size());
            ma.positions.resize(vbase + vcount);
            for (std::size_t v = 0; v < vcount; ++v) {
                const Vec3 p{tmp3[v * 3U + 0U], tmp3[v * 3U + 1U], tmp3[v * 3U + 2U]};
                ma.positions[vbase + v] = p;
                info.bmin.x = std::min(info.bmin.x, p.x);
                info.bmin.y = std::min(info.bmin.y, p.y);
                info.bmin.z = std::min(info.bmin.z, p.z);
                info.bmax.x = std::max(info.bmax.x, p.x);
                info.bmax.y = std::max(info.bmax.y, p.y);
                info.bmax.z = std::max(info.bmax.z, p.z);
            }

            if (const cgltf_accessor* norm_acc = cgltf_find_accessor(&prim, cgltf_attribute_type_normal, 0)) {
                info.has_source_normals = true;
                cgltf_accessor_unpack_floats(norm_acc, tmp3.data(), tmp3.size());
                ma.normals.resize(vbase + vcount, Vec3{0.0F, 1.0F, 0.0F});
                for (std::size_t v = 0; v < vcount; ++v) {
                    ma.normals[vbase + v] = normalize_or({tmp3[v * 3U + 0U], tmp3[v * 3U + 1U], tmp3[v * 3U + 2U]}, {0.0F, 1.0F, 0.0F});
                }
            }
            if (const cgltf_accessor* tan_acc = cgltf_find_accessor(&prim, cgltf_attribute_type_tangent, 0)) {
                std::vector<float> tmp4(vcount * 4U);
                cgltf_accessor_unpack_floats(tan_acc, tmp4.data(), tmp4.size());
                ma.tangents.resize(vbase + vcount, Vec4{1.0F, 0.0F, 0.0F, 1.0F});
                for (std::size_t v = 0; v < vcount; ++v) {
                    ma.tangents[vbase + v] = Vec4{tmp4[v * 4U + 0U], tmp4[v * 4U + 1U], tmp4[v * 4U + 2U], tmp4[v * 4U + 3U]};
                }
            }
            for (cgltf_int uv_i = 0; uv_i < 2; ++uv_i) {
                if (const cgltf_accessor* uv_acc = cgltf_find_accessor(&prim, cgltf_attribute_type_texcoord, uv_i)) {
                    if (ma.uv_sets.size() <= static_cast<std::size_t>(uv_i)) {
                        ma.uv_sets.resize(static_cast<std::size_t>(uv_i) + 1U);
                    }
                    auto& dst_uv = ma.uv_sets[static_cast<std::size_t>(uv_i)];
                    dst_uv.resize(vbase + vcount, Vec2{0.0F, 0.0F});
                    std::vector<float> tmp2(vcount * 2U);
                    cgltf_accessor_unpack_floats(uv_acc, tmp2.data(), tmp2.size());
                    for (std::size_t v = 0; v < vcount; ++v) {
                        dst_uv[vbase + v] = Vec2{tmp2[v * 2U + 0U], tmp2[v * 2U + 1U]};
                    }
                }
            }
            if (const cgltf_accessor* col_acc = cgltf_find_accessor(&prim, cgltf_attribute_type_color, 0)) {
                ma.colors.resize(vbase + vcount, Vec4{1.0F, 1.0F, 1.0F, 1.0F});
                const std::size_t nc = cgltf_num_components(col_acc->type);
                std::vector<float> tmpc(vcount * nc);
                cgltf_accessor_unpack_floats(col_acc, tmpc.data(), tmpc.size());
                for (std::size_t v = 0; v < vcount; ++v) {
                    ma.colors[vbase + v] = Vec4{
                        tmpc[v * nc + 0U],
                        tmpc[v * nc + 1U],
                        tmpc[v * nc + 2U],
                        (nc >= 4U) ? tmpc[v * nc + 3U] : 1.0F,
                    };
                }
            }
            for (cgltf_int set_i = 0; set_i < 2; ++set_i) {
                const cgltf_accessor* j_acc = cgltf_find_accessor(&prim, cgltf_attribute_type_joints, set_i);
                const cgltf_accessor* w_acc = cgltf_find_accessor(&prim, cgltf_attribute_type_weights, set_i);
                if (j_acc != nullptr && w_acc != nullptr && j_acc->count == vcount && w_acc->count == vcount) {
                    info.has_skin_weights = true;
                    info.skin_influences.resize(vbase + vcount);
                    std::vector<float> tmp_w(vcount * 4U);
                    cgltf_accessor_unpack_floats(w_acc, tmp_w.data(), tmp_w.size());
                    for (std::size_t v = 0; v < vcount; ++v) {
                        cgltf_uint j4[4]{0, 0, 0, 0};
                        cgltf_accessor_read_uint(j_acc, v, j4, 4);
                        auto& inf = info.skin_influences[vbase + v];
                        const std::size_t base_k = static_cast<std::size_t>(set_i) * 4U;
                        for (std::size_t k = 0; k < 4U; ++k) {
                            inf.joints[base_k + k] = static_cast<std::uint16_t>(j4[k]);
                            inf.weights[base_k + k] = std::max(0.0F, tmp_w[v * 4U + k]);
                        }
                        inf.count = static_cast<std::uint8_t>(std::max<std::size_t>(inf.count, base_k + 4U));
                    }
                }
            }

            const std::uint32_t first_tri = static_cast<std::uint32_t>(ma.indices.size() / 3U);
            if (prim.indices != nullptr) {
                const std::size_t icount = prim.indices->count;
                ma.indices.reserve(ma.indices.size() + icount);
                for (std::size_t ii = 0; ii < icount; ++ii) {
                    ma.indices.push_back(static_cast<std::uint32_t>(vbase + cgltf_accessor_read_index(prim.indices, ii)));
                }
            } else {
                ma.indices.reserve(ma.indices.size() + vcount);
                for (std::size_t v = 0; v < vcount; ++v) {
                    ma.indices.push_back(static_cast<std::uint32_t>(vbase + v));
                }
            }
            const std::uint32_t tri_count = static_cast<std::uint32_t>(ma.indices.size() / 3U) - first_tri;
            if (tri_count > 0 && options.generate_tangents_if_missing && prim.material != nullptr &&
                prim.material->normal_texture.texture != nullptr &&
                cgltf_find_accessor(&prim, cgltf_attribute_type_tangent, 0) == nullptr) {
                const auto& normal = prim.material->normal_texture;
                const auto uv_set = normal.has_transform && normal.transform.has_texcoord ? normal.transform.texcoord : normal.texcoord;
                if (uv_set >= 0 && uv_set < 2 && cgltf_find_accessor(&prim, cgltf_attribute_type_texcoord, uv_set)) {
                    tangent_ranges.push_back({static_cast<std::size_t>(first_tri) * 3U, static_cast<std::size_t>(tri_count) * 3U,
                                              static_cast<std::size_t>(uv_set), vbase, vcount});
                }
            }
            if (tri_count > 0) {
                Id prof_id = default_profile_id;
                if (prim.material != nullptr) {
                    if (const auto it = profile_by_mat.find(prim.material); it != profile_by_mat.end()) {
                        prof_id = it->second;
                    }
                }
                info.slices.push_back(MeshSlice{.first_triangle = first_tri, .triangle_count = tri_count, .art_profile_id = prof_id});
            }

            for (cgltf_size ti = 0; ti < std::min(prim.targets_count, info.morph_targets.size()); ++ti) {
                const cgltf_morph_target& tgt = prim.targets[ti];
                auto& mt = info.morph_targets[ti];
                for (cgltf_size ai = 0; ai < tgt.attributes_count; ++ai) {
                    const cgltf_attribute& attr = tgt.attributes[ai];
                    const cgltf_accessor* acc = attr.data;
                    if (acc == nullptr || acc->count == 0) {
                        continue;
                    }
                    const std::size_t n_copy = std::min(vcount, static_cast<std::size_t>(acc->count));
                    if (attr.type == cgltf_attribute_type_position && attr.index == 0) {
                        mt.position_deltas.resize(vbase + vcount, Vec3{0.0F, 0.0F, 0.0F});
                        std::vector<float> tmp(acc->count * 3U);
                        cgltf_accessor_unpack_floats(acc, tmp.data(), tmp.size());
                        for (std::size_t v = 0; v < n_copy; ++v) {
                            mt.position_deltas[vbase + v] = Vec3{tmp[v * 3U + 0U], tmp[v * 3U + 1U], tmp[v * 3U + 2U]};
                        }
                    } else if (attr.type == cgltf_attribute_type_normal && attr.index == 0) {
                        mt.normal_deltas.resize(vbase + vcount, Vec3{0.0F, 0.0F, 0.0F});
                        std::vector<float> tmp(acc->count * 3U);
                        cgltf_accessor_unpack_floats(acc, tmp.data(), tmp.size());
                        for (std::size_t v = 0; v < n_copy; ++v) {
                            mt.normal_deltas[vbase + v] = Vec3{tmp[v * 3U + 0U], tmp[v * 3U + 1U], tmp[v * 3U + 2U]};
                        }
                    } else if (attr.type == cgltf_attribute_type_tangent && attr.index == 0) {
                        mt.tangent_deltas.resize(vbase + vcount, Vec3{0.0F, 0.0F, 0.0F});
                        std::vector<float> tmp(acc->count * 3U);
                        cgltf_accessor_unpack_floats(acc, tmp.data(), tmp.size());
                        for (std::size_t v = 0; v < n_copy; ++v) {
                            mt.tangent_deltas[vbase + v] = Vec3{tmp[v * 3U + 0U], tmp[v * 3U + 1U], tmp[v * 3U + 2U]};
                        }
                    } else if (attr.type == cgltf_attribute_type_texcoord && (attr.index == 0 || attr.index == 1)) {
                        auto& dst = (attr.index == 0) ? mt.uv0_deltas : mt.uv1_deltas;
                        dst.resize(vbase + vcount, Vec2{0.0F, 0.0F});
                        std::vector<float> tmp(acc->count * 2U);
                        cgltf_accessor_unpack_floats(acc, tmp.data(), tmp.size());
                        for (std::size_t v = 0; v < n_copy; ++v) {
                            dst[vbase + v] = Vec2{tmp[v * 2U + 0U], tmp[v * 2U + 1U]};
                        }
                    } else if (attr.type == cgltf_attribute_type_color && attr.index == 0) {
                        mt.color_deltas.resize(vbase + vcount, Vec4{0.0F, 0.0F, 0.0F, 0.0F});
                        const std::size_t nc = cgltf_num_components(acc->type);
                        std::vector<float> tmp(acc->count * nc);
                        cgltf_accessor_unpack_floats(acc, tmp.data(), tmp.size());
                        for (std::size_t v = 0; v < n_copy; ++v) {
                            mt.color_deltas[vbase + v] = Vec4{
                                tmp[v * nc + 0U],
                                tmp[v * nc + 1U],
                                tmp[v * nc + 2U],
                                (nc >= 4U) ? tmp[v * nc + 3U] : 0.0F,
                            };
                        }
                    }
                }
            }
        }

        if (ma.positions.empty() || ma.indices.empty()) {
            continue;
        }
        for (auto& mt : info.morph_targets) {
            if (!mt.position_deltas.empty()) mt.position_deltas.resize(ma.positions.size(), Vec3{0.0F, 0.0F, 0.0F});
            if (!mt.normal_deltas.empty()) mt.normal_deltas.resize(ma.positions.size(), Vec3{0.0F, 0.0F, 0.0F});
            if (!mt.tangent_deltas.empty()) mt.tangent_deltas.resize(ma.positions.size(), Vec3{0.0F, 0.0F, 0.0F});
            if (!mt.uv0_deltas.empty()) mt.uv0_deltas.resize(ma.positions.size(), Vec2{0.0F, 0.0F});
            if (!mt.uv1_deltas.empty()) mt.uv1_deltas.resize(ma.positions.size(), Vec2{0.0F, 0.0F});
            if (!mt.color_deltas.empty()) mt.color_deltas.resize(ma.positions.size(), Vec4{0.0F, 0.0F, 0.0F, 0.0F});
        }
        for (auto& uv_set : ma.uv_sets) {
            if (uv_set.size() < ma.positions.size()) {
                uv_set.resize(ma.positions.size(), Vec2{0.0F, 0.0F});
            }
        }
        if (info.has_skin_weights && info.skin_influences.size() < ma.positions.size()) {
            info.skin_influences.resize(ma.positions.size());
        }
        if (!ma.colors.empty()) ma.colors.resize(ma.positions.size(), Vec4{1.0F, 1.0F, 1.0F, 1.0F});
        if (!ma.tangents.empty()) ma.tangents.resize(ma.positions.size(), Vec4{1.0F, 0.0F, 0.0F, 1.0F});
        info.base_mesh = std::move(ma);
        mesh_map[&cmesh] = std::move(info);
    }

    // Precompute world-space joint matrices per glTF skin (Section 3.7.3)
    std::unordered_map<const cgltf_skin*, std::vector<Mat4>> skin_joint_mats_row_major;
    for (cgltf_size si = 0; si < data->skins_count; ++si) {
        const cgltf_skin& cskin = data->skins[si];
        std::vector<Mat4> joint_mats_row_major(cskin.joints_count, identity_mat4_row_major());
        for (cgltf_size ji = 0; ji < cskin.joints_count; ++ji) {
            cgltf_float j_col_major[16]{};
            cgltf_node_transform_world(cskin.joints[ji], j_col_major);
            const Mat4 j_world_row_major = transpose_col_major_to_row_major(j_col_major);
            Mat4 ibm_row_major = identity_mat4_row_major();
            if (cskin.inverse_bind_matrices != nullptr && ji < cskin.inverse_bind_matrices->count) {
                cgltf_float ibm_col_major[16]{};
                if (cgltf_accessor_read_float(cskin.inverse_bind_matrices, ji, ibm_col_major, 16)) {
                    ibm_row_major = transpose_col_major_to_row_major(ibm_col_major);
                }
            }
            joint_mats_row_major[ji] = mul_mat4_row_major(j_world_row_major, ibm_row_major);
        }
        skin_joint_mats_row_major[&cskin] = std::move(joint_mats_row_major);
    }

    // 4. Traverse nodes -> RenderInstances, Cameras, Lights
    Vec3 scene_min{1e30F, 1e30F, 1e30F};
    Vec3 scene_max{-1e30F, -1e30F, -1e30F};
    bool has_bounds = false;
    bool camera_loaded = false;
    Id next_inst_id = 1;
    Id next_light_id = 1;

    for (cgltf_size ni = 0; ni < data->nodes_count; ++ni) {
        const cgltf_node* node = &data->nodes[ni];
        cgltf_float mat_col_major[16]{};
        cgltf_node_transform_world(node, mat_col_major);
        const Mat4 world_mat_row_major = transpose_col_major_to_row_major(mat_col_major);

        if (node->mesh != nullptr) {
            if (const auto it = mesh_map.find(node->mesh); it != mesh_map.end()) {
                auto& info = it->second;
                std::vector<float> morph_weights = info.default_morph_weights;
                if (node->weights_count > 0 && !morph_weights.empty()) {
                    const std::size_t n = std::min<std::size_t>(node->weights_count, morph_weights.size());
                    for (std::size_t wi = 0; wi < n; ++wi) {
                        morph_weights[wi] = node->weights[wi];
                    }
                }
                if (const auto aw_it = animated_morph_weights.find(node); aw_it != animated_morph_weights.end() && !morph_weights.empty()) {
                    const std::size_t n = std::min(aw_it->second.size(), morph_weights.size());
                    for (std::size_t wi = 0; wi < n; ++wi) {
                        morph_weights[wi] = aw_it->second[wi];
                    }
                }
                bool has_nonzero_morph = false;
                for (float w : morph_weights) {
                    if (std::abs(w) > 1.0e-7F) {
                        has_nonzero_morph = true;
                        break;
                    }
                }

                if (node->skin != nullptr && info.has_skin_weights) {
                    const auto sit = skin_joint_mats_row_major.find(node->skin);
                    if (sit != skin_joint_mats_row_major.end() && !sit->second.empty()) {
                        const auto& jmats_row_major = sit->second;
                        MeshAsset skinned_ma = info.base_mesh;
                        skinned_ma.id = next_mesh_id++;
                        if (has_nonzero_morph) {
                            apply_morph_targets(skinned_ma, info, morph_weights);
                        }
                        Vec3 sbmin{1e30F, 1e30F, 1e30F};
                        Vec3 sbmax{-1e30F, -1e30F, -1e30F};
                        const std::size_t vcount = skinned_ma.positions.size();
                        for (std::size_t v = 0; v < vcount; ++v) {
                            const auto& inf = info.skin_influences[v];
                            float wsum = 0.0F;
                            for (std::uint8_t k = 0; k < inf.count; ++k) {
                                if (inf.joints[k] < jmats_row_major.size()) {
                                    wsum += inf.weights[k];
                                }
                            }
                            Mat4 m_skin_row_major = identity_mat4_row_major();
                            if (wsum > 1.0e-6F) {
                                m_skin_row_major = Mat4{};
                                const float inv_w = 1.0F / wsum;
                                for (std::uint8_t k = 0; k < inf.count; ++k) {
                                    const float wk = inf.weights[k] * inv_w;
                                    if (wk <= 0.0F || inf.joints[k] >= jmats_row_major.size()) {
                                        continue;
                                    }
                                    const auto& jm = jmats_row_major[inf.joints[k]];
                                    for (int elem = 0; elem < 16; ++elem) {
                                        m_skin_row_major.row_major_values[elem] += wk * jm.row_major_values[elem];
                                    }
                                }
                            }
                            const Vec3 p = xform_point(m_skin_row_major, skinned_ma.positions[v]);
                            skinned_ma.positions[v] = p;
                            sbmin.x = std::min(sbmin.x, p.x); sbmin.y = std::min(sbmin.y, p.y); sbmin.z = std::min(sbmin.z, p.z);
                            sbmax.x = std::max(sbmax.x, p.x); sbmax.y = std::max(sbmax.y, p.y); sbmax.z = std::max(sbmax.z, p.z);
                            if (info.has_source_normals && v < skinned_ma.normals.size()) {
                                skinned_ma.normals[v] = xform_normal_cofactor(m_skin_row_major, skinned_ma.normals[v]);
                            }
                            if (v < skinned_ma.tangents.size()) {
                                const Vec4 t0 = skinned_ma.tangents[v];
                                const Vec3 t1 = normalize_or(xform_dir(m_skin_row_major, {t0.x, t0.y, t0.z}), Vec3{1.0F, 0.0F, 0.0F});
                                skinned_ma.tangents[v] = Vec4{t1.x, t1.y, t1.z, t0.w};
                            }
                        }
                        if (!info.has_source_normals) {
                            generate_missing_normals(skinned_ma);
                        }
                        for (const auto& range : info.tangent_ranges) {
                            generate_missing_tangents(skinned_ma, range.first, range.count, range.uv_set, range.vertex_base, range.vertex_count);
                        }
                        const Id skinned_id = skinned_ma.id;
                        scene.resource_pool.meshes.push_back(std::move(skinned_ma));
                        // glTF 2.0 Section 3.7.3: world-space joint matrices already include skeleton root transform;
                        // skinned mesh node transform MUST be ignored.
                        scene.binding.instances.push_back(RenderInstance{
                            .id = next_inst_id++,
                            .target = MeshBinding{.mesh_id = skinned_id, .slices = info.slices},
                            .transform_row_major = identity_mat4_row_major(),
                        });
                        scene_min.x = std::min(scene_min.x, sbmin.x); scene_min.y = std::min(scene_min.y, sbmin.y); scene_min.z = std::min(scene_min.z, sbmin.z);
                        scene_max.x = std::max(scene_max.x, sbmax.x); scene_max.y = std::max(scene_max.y, sbmax.y); scene_max.z = std::max(scene_max.z, sbmax.z);
                        has_bounds = true;
                        continue;
                    }
                }
                if (has_nonzero_morph) {
                    MeshAsset morphed_ma = info.base_mesh;
                    morphed_ma.id = next_mesh_id++;
                    apply_morph_targets(morphed_ma, info, morph_weights);
                    if (!info.has_source_normals) {
                        generate_missing_normals(morphed_ma);
                    }
                    for (const auto& range : info.tangent_ranges) {
                        generate_missing_tangents(morphed_ma, range.first, range.count, range.uv_set, range.vertex_base, range.vertex_count);
                    }
                    Vec3 mbmin{1e30F, 1e30F, 1e30F};
                    Vec3 mbmax{-1e30F, -1e30F, -1e30F};
                    for (const auto& p : morphed_ma.positions) {
                        mbmin.x = std::min(mbmin.x, p.x); mbmin.y = std::min(mbmin.y, p.y); mbmin.z = std::min(mbmin.z, p.z);
                        mbmax.x = std::max(mbmax.x, p.x); mbmax.y = std::max(mbmax.y, p.y); mbmax.z = std::max(mbmax.z, p.z);
                    }
                    const Id morphed_id = morphed_ma.id;
                    scene.resource_pool.meshes.push_back(std::move(morphed_ma));
                    scene.binding.instances.push_back(RenderInstance{
                        .id = next_inst_id++,
                        .target = MeshBinding{.mesh_id = morphed_id, .slices = info.slices},
                        .transform_row_major = world_mat_row_major,
                    });
                    const Vec3 corners[2] = {mbmin, mbmax};
                    for (int ix = 0; ix < 2; ++ix) {
                        for (int iy = 0; iy < 2; ++iy) {
                            for (int iz = 0; iz < 2; ++iz) {
                                const Vec3 wp = xform_point(world_mat_row_major, Vec3{corners[ix].x, corners[iy].y, corners[iz].z});
                                scene_min.x = std::min(scene_min.x, wp.x); scene_min.y = std::min(scene_min.y, wp.y); scene_min.z = std::min(scene_min.z, wp.z);
                                scene_max.x = std::max(scene_max.x, wp.x); scene_max.y = std::max(scene_max.y, wp.y); scene_max.z = std::max(scene_max.z, wp.z);
                                has_bounds = true;
                            }
                        }
                    }
                    continue;
                }
                if (!info.pushed_unskinned) {
                    generate_missing_normals(info.base_mesh);
                    for (const auto& range : info.tangent_ranges) {
                        generate_missing_tangents(info.base_mesh, range.first, range.count, range.uv_set, range.vertex_base, range.vertex_count);
                    }
                    scene.resource_pool.meshes.push_back(info.base_mesh);
                    info.pushed_unskinned = true;
                }
                scene.binding.instances.push_back(RenderInstance{
                    .id = next_inst_id++,
                    .target = MeshBinding{.mesh_id = info.mesh_id, .slices = info.slices},
                    .transform_row_major = world_mat_row_major,
                });
                const Vec3 corners[2] = {info.bmin, info.bmax};
                for (int ix = 0; ix < 2; ++ix) {
                    for (int iy = 0; iy < 2; ++iy) {
                        for (int iz = 0; iz < 2; ++iz) {
                            const Vec3 wp = xform_point(world_mat_row_major, Vec3{corners[ix].x, corners[iy].y, corners[iz].z});
                            scene_min.x = std::min(scene_min.x, wp.x);
                            scene_min.y = std::min(scene_min.y, wp.y);
                            scene_min.z = std::min(scene_min.z, wp.z);
                            scene_max.x = std::max(scene_max.x, wp.x);
                            scene_max.y = std::max(scene_max.y, wp.y);
                            scene_max.z = std::max(scene_max.z, wp.z);
                            has_bounds = true;
                        }
                    }
                }
            }
        }

        if (options.load_cameras && !camera_loaded && node->camera != nullptr) {
            const Vec3 pos = xform_point(world_mat_row_major, Vec3{0.0F, 0.0F, 0.0F});
            const Vec3 fwd = normalize_or(xform_dir(world_mat_row_major, Vec3{0.0F, 0.0F, -1.0F}), Vec3{0.0F, 0.0F, -1.0F});
            const Vec3 up = normalize_or(xform_dir(world_mat_row_major, Vec3{0.0F, 1.0F, 0.0F}), Vec3{0.0F, 1.0F, 0.0F});
            auto& cam = scene.scene_settings.camera;
            cam.position = pos;
            cam.target = Vec3{pos.x + fwd.x, pos.y + fwd.y, pos.z + fwd.z};
            cam.up = up;
            if (node->camera->type == cgltf_camera_type_perspective) {
                cam.projection = CameraProjection::Perspective;
                cam.vertical_fov = node->camera->data.perspective.yfov * (180.0F / kPi);
                cam.near_clip = std::max(node->camera->data.perspective.znear, 1.0e-4F);
                if (node->camera->data.perspective.has_zfar) {
                    cam.far_clip = node->camera->data.perspective.zfar;
                }
            } else if (node->camera->type == cgltf_camera_type_orthographic) {
                cam.projection = CameraProjection::Orthographic;
                cam.orthographic_height = node->camera->data.orthographic.ymag * 2.0F;
                cam.near_clip = std::max(node->camera->data.orthographic.znear, 1.0e-4F);
                cam.far_clip = node->camera->data.orthographic.zfar;
            }
            camera_loaded = true;
        }

        if (options.load_lights && node->light != nullptr) {
            const cgltf_light& cl = *node->light;
            Light l{
                .id = next_light_id++,
                .transform_row_major = world_mat_row_major,
                .color = {cl.color[0], cl.color[1], cl.color[2]},
                // KHR_lights_punctual uses lux (directional) or candela (point/spot).
                // Match Blender's SPEC import; Vortex's point/spot inputs are per steradian.
                .intensity = cl.intensity / 683.0F,
            };
            if (cl.type == cgltf_light_type_directional) {
                l.shape = DirectionalLight{.angular_diameter = 0.0F};
            } else if (cl.type == cgltf_light_type_spot) {
                const float outer_deg = cl.spot_outer_cone_angle * (180.0F / kPi) * 2.0F;
                const float inner_deg = cl.spot_inner_cone_angle * (180.0F / kPi) * 2.0F;
                l.shape = SpotLight{
                    .outer_angle = outer_deg,
                    .inner_blend = outer_deg > 1.0e-3F ? std::clamp(1.0F - inner_deg / outer_deg, 0.0F, 1.0F) : 0.2F,
                };
            } else {
                l.shape = PointLight{};
            }
            scene.light_pool.lights.push_back(l);
        }
    }

    if (!camera_loaded && has_bounds) {
        const Vec3 center{
            0.5F * (scene_min.x + scene_max.x),
            0.5F * (scene_min.y + scene_max.y),
            0.5F * (scene_min.z + scene_max.z),
        };
        const Vec3 ext{scene_max.x - scene_min.x, scene_max.y - scene_min.y, scene_max.z - scene_min.z};
        const float radius = std::max(0.5F * std::sqrt(ext.x * ext.x + ext.y * ext.y + ext.z * ext.z), 1.0e-3F);
        scene.scene_settings.camera = {
            .position = {center.x + radius * 1.1F, center.y + radius * 0.55F, center.z + radius * 2.1F},
            .target = center,
            .vertical_fov = 40.0F,
        };
    }

    return scene;
}

} // namespace

SceneLoadResult load_gltf_file(std::string_view path, const GltfLoadOptions& options) {
    const std::string path_str(path);
    cgltf_options c_opts{};
    ScopedCgltf scoped{};
    const cgltf_result parse_res = cgltf_parse_file(&c_opts, path_str.c_str(), &scoped.data);
    if (parse_res != cgltf_result_success || scoped.data == nullptr) {
        return std::unexpected(Error{ErrorCode::InvalidScene, "failed to parse glTF 2.0 file"});
    }
    const cgltf_result buf_res = cgltf_load_buffers(&c_opts, scoped.data, path_str.c_str());
    if (buf_res != cgltf_result_success) {
        return std::unexpected(Error{ErrorCode::InvalidScene, "failed to load glTF 2.0 buffers"});
    }
    return convert_cgltf_to_scene(scoped.data, std::filesystem::path(path_str).parent_path(), options);
}

SceneLoadResult load_gltf_memory(
    std::span<const std::byte> bytes,
    std::string_view base_dir,
    const GltfLoadOptions& options) {
    if (bytes.empty()) {
        return std::unexpected(Error{ErrorCode::InvalidScene, "empty glTF 2.0 buffer"});
    }
    cgltf_options c_opts{};
    ScopedCgltf scoped{};
    const cgltf_result parse_res = cgltf_parse(&c_opts, bytes.data(), bytes.size(), &scoped.data);
    if (parse_res != cgltf_result_success || scoped.data == nullptr) {
        return std::unexpected(Error{ErrorCode::InvalidScene, "failed to parse glTF 2.0 memory buffer"});
    }
    const std::string base_str(base_dir);
    const std::string dummy_gltf = base_str.empty() ? std::string{} : (base_str + "/scene.gltf");
    const cgltf_result buf_res = cgltf_load_buffers(
        &c_opts, scoped.data, dummy_gltf.empty() ? nullptr : dummy_gltf.c_str());
    if (buf_res != cgltf_result_success) {
        return std::unexpected(Error{ErrorCode::InvalidScene, "failed to load glTF 2.0 memory buffers"});
    }
    return convert_cgltf_to_scene(scoped.data, std::filesystem::path(base_str), options);
}

} // namespace vortex
