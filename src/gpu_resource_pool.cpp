#include <vortex/gpu_scene.hpp>

#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>
#include <optix_stubs.h>

#if __has_include(<nanovdb/NanoVDB.h>)
#include <nanovdb/NanoVDB.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <cstdint>
#include <cstring>
#include <expected>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

import vortex;
#include "gpu_resource_pool.hpp"
#include "../device/volume_preprocess.hpp"

namespace vortex::internal {
namespace {

void check_cuda(const cudaError_t err, const char* expr) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(expr) + ": " + cudaGetErrorString(err));
    }
}

void check_optix(const OptixResult res, const char* expr) {
    if (res != OPTIX_SUCCESS) {
        throw std::runtime_error(std::string(expr) + " returned OptiX error " + std::to_string(res));
    }
}

std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

void hash_bytes(const void* data, const std::size_t size, std::uint64_t& h1, std::uint64_t& h2) noexcept {
    const auto* bytes = static_cast<const std::uint8_t*>(data);
    h1 = splitmix64(h1 ^ size);
    h2 = splitmix64(h2 + size);

    // Full-buffer 4-lane unrolled hashing: prevents collisions on sparse 2K/4K textures
    // (e.g. emissive/mask maps that are mostly black) while staying >20 GB/s.
    std::uint64_t a0 = h1;
    std::uint64_t a1 = h2;
    std::uint64_t a2 = h1 ^ 0x9E3779B97F4A7C15ULL;
    std::uint64_t a3 = h2 ^ 0xBF58476D1CE4E5B9ULL;
    std::size_t i = 0;
    while (i + 32U <= size) {
        std::uint64_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
        std::memcpy(&v0, bytes + i + 0U, 8);
        std::memcpy(&v1, bytes + i + 8U, 8);
        std::memcpy(&v2, bytes + i + 16U, 8);
        std::memcpy(&v3, bytes + i + 24U, 8);
        a0 = (a0 ^ v0) * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL;
        a1 = (a1 ^ v1) * 0xBF58476D1CE4E5B9ULL + 0x94D049BB133111EBULL;
        a2 = (a2 ^ v2) * 0x94D049BB133111EBULL + 0x9E3779B97F4A7C15ULL;
        a3 = (a3 ^ v3) * 0xD6E8FEB86659FD93ULL + 0xBF58476D1CE4E5B9ULL;
        a0 ^= a0 >> 31U;
        a1 ^= a1 >> 29U;
        a2 ^= a2 >> 33U;
        a3 ^= a3 >> 27U;
        i += 32U;
    }
    h1 = splitmix64(a0 ^ a1 ^ a2 ^ a3);
    h2 = splitmix64((a0 + a3) ^ (a1 + a2));
    while (i + 8U <= size) {
        std::uint64_t v = 0;
        std::memcpy(&v, bytes + i, 8);
        h1 = splitmix64(h1 ^ v);
        h2 = splitmix64(h2 + (v * 0x9E3779B97F4A7C15ULL));
        i += 8U;
    }
    if (i < size) {
        std::uint64_t tail = 0;
        std::memcpy(&tail, bytes + i, size - i);
        h1 = splitmix64(h1 ^ tail);
        h2 = splitmix64(h2 + tail);
    }
}

template <typename T>
void hash_vec(const std::vector<T>& vec, std::uint64_t& h1, std::uint64_t& h2) noexcept {
    const std::uint64_t count = vec.size();
    h1 = splitmix64(h1 ^ count);
    h2 = splitmix64(h2 + count);
    if (!vec.empty()) {
        hash_bytes(vec.data(), vec.size() * sizeof(T), h1, h2);
    }
}

ContentKey make_mesh_key(const LoweredMesh& m) noexcept {
    std::uint64_t h1 = 0x243F6A8885A308D3ULL;
    std::uint64_t h2 = 0x13198A2E03707344ULL;
    hash_vec(m.positions, h1, h2);
    hash_vec(m.normals, h1, h2);
    hash_vec(m.tangents, h1, h2);
    hash_vec(m.uv_data, h1, h2);
    hash_vec(m.colors, h1, h2);
    hash_vec(m.indices, h1, h2);
    const std::uint64_t bytes =
        m.positions.size() * sizeof(Vec3) +
        m.normals.size() * sizeof(Vec3) +
        m.tangents.size() * sizeof(Vec4) +
        m.uv_data.size() * sizeof(Vec2) +
        m.colors.size() * sizeof(Vec4) +
        m.indices.size() * sizeof(std::uint32_t);
    return ContentKey{
        .h1 = h1,
        .h2 = h2,
        .byte_size = bytes,
        .meta0 = static_cast<std::uint32_t>(m.positions.size()),
        .meta1 = static_cast<std::uint32_t>(m.indices.size()) ^ (m.uv_set_count << 24U),
    };
}

ContentKey make_texture_key(const LoweredTexture& t) noexcept {
    std::uint64_t h1 = 0xA4093822299F31D0ULL;
    std::uint64_t h2 = 0x082EFA98EC4E6C89ULL;
    const std::size_t psize = t.pixel_size();
    h1 = splitmix64(h1 ^ psize);
    h2 = splitmix64(h2 + psize);
    if (psize > 0U && t.pixel_data() != nullptr) {
        hash_bytes(t.pixel_data(), psize, h1, h2);
    }
    const std::uint32_t meta1 =
        (static_cast<std::uint32_t>(t.format) & 0xFFU) |
        ((static_cast<std::uint32_t>(t.color_space) & 0xFFU) << 8U) |
        ((static_cast<std::uint32_t>(t.wrap_u) & 0xFFU) << 16U) |
        ((static_cast<std::uint32_t>(t.wrap_v) & 0xFFU) << 20U) |
        ((static_cast<std::uint32_t>(t.filter) & 0xFU) << 24U);
    return ContentKey{
        .h1 = h1,
        .h2 = h2,
        .byte_size = psize,
        .meta0 = (t.width & 0xFFFFU) | ((t.height & 0xFFFFU) << 16U),
        .meta1 = meta1,
    };
}

cudaTextureAddressMode to_cuda_address_mode(const WrapMode mode) noexcept {
    switch (mode) {
        case WrapMode::Repeat: return cudaAddressModeWrap;
        case WrapMode::Clamp: return cudaAddressModeClamp;
        case WrapMode::Mirror: return cudaAddressModeMirror;
    }
    return cudaAddressModeWrap;
}

template <typename MapT>
std::uint64_t evict_expired(MapT& map, const std::uint64_t current_epoch, const std::uint64_t max_idle, std::uint64_t& total_bytes) {
    std::uint64_t evicted = 0;
    for (auto it = map.begin(); it != map.end();) {
        if ((current_epoch - it->second.last_used_epoch) >= max_idle) {
            total_bytes -= it->second.bytes;
            it = map.erase(it);
            ++evicted;
        } else {
            ++it;
        }
    }
    return evicted;
}

} // namespace

AsyncDeviceBuffer::AsyncDeviceBuffer(const std::size_t size_bytes, cudaStream_t stream) {
    allocate(size_bytes, stream);
}

AsyncDeviceBuffer::AsyncDeviceBuffer(AsyncDeviceBuffer&& other) noexcept
    : ptr_(other.ptr_), size_(other.size_), stream_(other.stream_) {
    other.ptr_ = 0;
    other.size_ = 0;
    other.stream_ = nullptr;
}

AsyncDeviceBuffer& AsyncDeviceBuffer::operator=(AsyncDeviceBuffer&& other) noexcept {
    if (this != &other) {
        free();
        ptr_ = other.ptr_;
        size_ = other.size_;
        stream_ = other.stream_;
        other.ptr_ = 0;
        other.size_ = 0;
        other.stream_ = nullptr;
    }
    return *this;
}

AsyncDeviceBuffer::~AsyncDeviceBuffer() {
    free();
}

void AsyncDeviceBuffer::allocate(const std::size_t size_bytes, cudaStream_t stream) {
    free();
    if (size_bytes == 0) {
        return;
    }
    void* raw = nullptr;
    check_cuda(cudaMallocAsync(&raw, size_bytes, stream), "cudaMallocAsync");
    ptr_ = reinterpret_cast<CUdeviceptr>(raw);
    size_ = size_bytes;
    stream_ = stream;
}

void AsyncDeviceBuffer::free() {
    if (ptr_ != 0) {
        cudaFreeAsync(reinterpret_cast<void*>(ptr_), stream_);
        ptr_ = 0;
        size_ = 0;
        stream_ = nullptr;
    }
}

TextureEntry::TextureEntry(TextureEntry&& other) noexcept
    : array(other.array), mip_array(other.mip_array), tex_obj(other.tex_obj), gpu_handle(other.gpu_handle),
      volume_majorants(std::move(other.volume_majorants)),
      volume_majorant_dim_x(other.volume_majorant_dim_x),
      volume_majorant_dim_y(other.volume_majorant_dim_y),
      volume_majorant_dim_z(other.volume_majorant_dim_z),
      volume_max_value(other.volume_max_value),
      bytes(other.bytes), last_used_epoch(other.last_used_epoch) {
    other.array = nullptr;
    other.mip_array = nullptr;
    other.tex_obj = 0;
    other.gpu_handle = {};
    other.volume_majorant_dim_x = 0;
    other.volume_majorant_dim_y = 0;
    other.volume_majorant_dim_z = 0;
    other.volume_max_value = 0.0F;
    other.bytes = 0;
    other.last_used_epoch = 0;
}

TextureEntry& TextureEntry::operator=(TextureEntry&& other) noexcept {
    if (this != &other) {
        destroy();
        array = other.array;
        mip_array = other.mip_array;
        tex_obj = other.tex_obj;
        gpu_handle = other.gpu_handle;
        volume_majorants = std::move(other.volume_majorants);
        volume_majorant_dim_x = other.volume_majorant_dim_x;
        volume_majorant_dim_y = other.volume_majorant_dim_y;
        volume_majorant_dim_z = other.volume_majorant_dim_z;
        volume_max_value = other.volume_max_value;
        bytes = other.bytes;
        last_used_epoch = other.last_used_epoch;
        other.array = nullptr;
        other.mip_array = nullptr;
        other.tex_obj = 0;
        other.gpu_handle = {};
        other.volume_majorant_dim_x = 0;
        other.volume_majorant_dim_y = 0;
        other.volume_majorant_dim_z = 0;
        other.volume_max_value = 0.0F;
        other.bytes = 0;
        other.last_used_epoch = 0;
    }
    return *this;
}

TextureEntry::~TextureEntry() {
    destroy();
}

void TextureEntry::destroy() {
    volume_majorants.free();
    volume_majorant_dim_x = 0;
    volume_majorant_dim_y = 0;
    volume_majorant_dim_z = 0;
    volume_max_value = 0.0F;
    if (tex_obj != 0) {
        cudaDestroyTextureObject(tex_obj);
        tex_obj = 0;
    }
    if (mip_array != nullptr) {
        cudaFreeMipmappedArray(mip_array);
        mip_array = nullptr;
    }
    if (array != nullptr) {
        cudaFreeArray(array);
        array = nullptr;
    }
}

GpuResourcePool::GpuResourcePool(
    OptixDeviceContext context,
    const std::uint64_t max_idle_epochs,
    const std::uint64_t max_cache_bytes)
    : context_(context),
      max_idle_epochs_(std::max<std::uint64_t>(1ULL, max_idle_epochs)),
      max_cache_bytes_(max_cache_bytes) {
    cudaMemPool_t mem_pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&mem_pool, 0) == cudaSuccess && mem_pool != nullptr) {
        std::uint64_t release_threshold = 64ULL * 1024ULL * 1024ULL;
        cudaMemPoolSetAttribute(mem_pool, cudaMemPoolAttrReleaseThreshold, &release_threshold);
    }
}

GpuResourcePool::~GpuResourcePool() {
    clear();
}

void GpuResourcePool::begin_epoch() {
    ++current_epoch_;
}

const MeshEntry& GpuResourcePool::acquire_mesh(const LoweredMesh& m, cudaStream_t stream) {
    const ContentKey key = make_mesh_key(m);
    if (auto it = meshes_.find(key); it != meshes_.end()) {
        it->second.last_used_epoch = current_epoch_;
        ++mesh_hits_;
        return it->second;
    }

    ++mesh_misses_;
    MeshEntry entry{};
    entry.positions.upload(m.positions, stream);
    entry.normals.upload(m.normals, stream);
    entry.tangents.upload(m.tangents, stream);
    entry.texcoords.upload(m.uv_data, stream);
    entry.colors.upload(m.colors, stream);
    entry.indices.upload(m.indices, stream);

    entry.gpu_mesh = gpu::GpuGeometryMesh{
        .positions_ptr = entry.positions.ptr(),
        .normals_ptr = entry.normals.ptr(),
        .tangents_ptr = entry.tangents.ptr(),
        .uv_sets_ptr = entry.texcoords.ptr(),
        .colors_ptr = entry.colors.ptr(),
        .indices_ptr = entry.indices.ptr(),
        .vertex_count = static_cast<std::uint32_t>(m.positions.size()),
        .normal_count = static_cast<std::uint32_t>(m.normals.size()),
        .tangent_count = static_cast<std::uint32_t>(m.tangents.size()),
        .uv_set_count = m.uv_set_count,
        .color_count = static_cast<std::uint32_t>(m.colors.size()),
        .triangle_count = static_cast<std::uint32_t>(m.indices.size() / 3),
    };

    const CUdeviceptr vertex_buffers[] = {entry.positions.ptr()};
    unsigned int flags[] = {OPTIX_GEOMETRY_FLAG_NONE};

    OptixBuildInput tri_input{};
    tri_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
    tri_input.triangleArray.vertexBuffers = vertex_buffers;
    tri_input.triangleArray.numVertices = static_cast<unsigned int>(m.positions.size());
    tri_input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
    tri_input.triangleArray.vertexStrideInBytes = sizeof(Vec3);
    tri_input.triangleArray.indexBuffer = entry.indices.ptr();
    tri_input.triangleArray.numIndexTriplets = static_cast<unsigned int>(m.indices.size() / 3);
    tri_input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
    tri_input.triangleArray.indexStrideInBytes = 3 * sizeof(std::uint32_t);
    tri_input.triangleArray.flags = flags;
    tri_input.triangleArray.numSbtRecords = 1;

    OptixAccelBuildOptions accel_opts{};
    accel_opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
    accel_opts.operation = OPTIX_BUILD_OPERATION_BUILD;
    accel_opts.motionOptions.numKeys = 1;

    OptixAccelBufferSizes sizes{};
    check_optix(optixAccelComputeMemoryUsage(context_, &accel_opts, &tri_input, 1, &sizes), "optixAccelComputeMemoryUsage");
    AsyncDeviceBuffer temp_buf(sizes.tempSizeInBytes, stream);
    entry.gas_buffer.allocate(sizes.outputSizeInBytes, stream);
    check_optix(
        optixAccelBuild(
            context_, reinterpret_cast<CUstream>(stream), &accel_opts, &tri_input, 1,
            temp_buf.ptr(), temp_buf.size(),
            entry.gas_buffer.ptr(), entry.gas_buffer.size(),
            &entry.gas_handle, nullptr, 0),
        "optixAccelBuild");

    entry.bytes =
        entry.positions.size() + entry.normals.size() + entry.tangents.size() +
        entry.texcoords.size() + entry.indices.size() + entry.gas_buffer.size();
    entry.last_used_epoch = current_epoch_;
    total_cached_bytes_ += entry.bytes;

    auto [inserted, _] = meshes_.emplace(key, std::move(entry));
    return inserted->second;
}

const TextureEntry& GpuResourcePool::acquire_texture(const LoweredTexture& tex, cudaStream_t stream) {
    const ContentKey key = make_texture_key(tex);
    if (auto it = textures_.find(key); it != textures_.end()) {
        it->second.last_used_epoch = current_epoch_;
        ++texture_hits_;
        return it->second;
    }

    ++texture_misses_;
    TextureEntry entry{};
    entry.last_used_epoch = current_epoch_;

    if (tex.width > 0 && tex.height > 0 && tex.pixel_size() > 0 && tex.pixel_data() != nullptr) {
        struct PixelFormatDesc {
            cudaChannelFormatDesc channel_desc;
            std::size_t pixel_bytes;
            cudaTextureReadMode read_mode;
            int srgb;
        };
        auto describe_format = [&]() -> PixelFormatDesc {
            const int use_srgb = (tex.color_space == ColorSpace::SRGB) ? 1 : 0;
            switch (tex.format) {
                case PixelFormat::RGBA8_UNorm:
                    return {cudaCreateChannelDesc<uchar4>(), sizeof(uchar4), cudaReadModeNormalizedFloat, use_srgb};
                case PixelFormat::RGBA8_SRGB:
                    return {cudaCreateChannelDesc<uchar4>(), sizeof(uchar4), cudaReadModeNormalizedFloat, 1};
                case PixelFormat::RGBA16F:
                    return {cudaCreateChannelDesc(16, 16, 16, 16, cudaChannelFormatKindFloat), 8U, cudaReadModeElementType, 0};
                case PixelFormat::RGBA32F:
                    return {cudaCreateChannelDesc<float4>(), sizeof(float4), cudaReadModeElementType, 0};
                case PixelFormat::R32F:
                    return {cudaCreateChannelDesc<float>(), sizeof(float), cudaReadModeElementType, 0};
                case PixelFormat::RG16F:
                    return {cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKindFloat), 4U, cudaReadModeElementType, 0};
            }
            return {cudaCreateChannelDesc<uchar4>(), sizeof(uchar4), cudaReadModeNormalizedFloat, 0};
        };

        const PixelFormatDesc fmt_desc = describe_format();
        const std::size_t expected_bytes = static_cast<std::size_t>(tex.width) * tex.height * fmt_desc.pixel_bytes;
        if (tex.pixel_size() < expected_bytes) {
            throw std::runtime_error("texture pixel buffer smaller than width * height * bpp");
        }

        const bool can_mip = (tex.filter != FilterMode::Nearest) && (tex.width > 1U || tex.height > 1U) &&
            (tex.format == PixelFormat::RGBA8_UNorm || tex.format == PixelFormat::RGBA8_SRGB ||
             tex.format == PixelFormat::RGBA32F || tex.format == PixelFormat::R32F);

        cudaResourceDesc res_desc{};
        cudaTextureDesc tex_desc{};
        tex_desc.addressMode[0] = to_cuda_address_mode(tex.wrap_u);
        tex_desc.addressMode[1] = to_cuda_address_mode(tex.wrap_v);
        tex_desc.filterMode = (tex.filter == FilterMode::Nearest) ? cudaFilterModePoint : cudaFilterModeLinear;
        tex_desc.readMode = fmt_desc.read_mode;
        tex_desc.normalizedCoords = 1;
        tex_desc.sRGB = fmt_desc.srgb;

        std::uint64_t total_mip_bytes = expected_bytes;
        if (can_mip) {
            std::uint32_t max_dim = std::max(tex.width, tex.height);
            std::uint32_t num_levels = 1U;
            while (max_dim > 1U) {
                max_dim >>= 1U;
                ++num_levels;
            }
            check_cuda(
                cudaMallocMipmappedArray(
                    &entry.mip_array, &fmt_desc.channel_desc,
                    make_cudaExtent(tex.width, tex.height, 0), num_levels),
                "cudaMallocMipmappedArray");

            cudaArray_t lvl0 = nullptr;
            check_cuda(cudaGetMipmappedArrayLevel(&lvl0, entry.mip_array, 0U), "cudaGetMipmappedArrayLevel(0)");
            const std::size_t pitch0 = static_cast<std::size_t>(tex.width) * fmt_desc.pixel_bytes;
            check_cuda(
                cudaMemcpy2DToArrayAsync(
                    lvl0, 0, 0, tex.pixel_data(), pitch0, pitch0, tex.height,
                    cudaMemcpyHostToDevice, stream),
                "cudaMemcpy2DToArrayAsync(mip0)");

            auto srgb_to_lin = [](const float c) -> float {
                return (c <= 0.04045F) ? (c / 12.92F) : std::pow((c + 0.055F) / 1.055F, 2.4F);
            };
            auto lin_to_srgb = [](const float c) -> float {
                const float v = std::clamp(c, 0.0F, 1.0F);
                return (v <= 0.0031308F) ? (v * 12.92F) : (1.055F * std::pow(v, 1.0F / 2.4F) - 0.055F);
            };

            std::vector<std::uint8_t> prev_buf(
                reinterpret_cast<const std::uint8_t*>(tex.pixel_data()),
                reinterpret_cast<const std::uint8_t*>(tex.pixel_data()) + expected_bytes);
            std::uint32_t pw = tex.width;
            std::uint32_t ph = tex.height;

            for (std::uint32_t lvl = 1U; lvl < num_levels; ++lvl) {
                const std::uint32_t nw = std::max(1U, pw >> 1U);
                const std::uint32_t nh = std::max(1U, ph >> 1U);
                std::vector<std::uint8_t> next_buf(static_cast<std::size_t>(nw) * nh * fmt_desc.pixel_bytes);

                if (tex.format == PixelFormat::RGBA8_UNorm || tex.format == PixelFormat::RGBA8_SRGB) {
                    const bool is_srgb = (fmt_desc.srgb != 0);
                    for (std::uint32_t y = 0; y < nh; ++y) {
                        const std::uint32_t y0 = std::min(y * 2U, ph - 1U);
                        const std::uint32_t y1 = std::min(y * 2U + 1U, ph - 1U);
                        for (std::uint32_t x = 0; x < nw; ++x) {
                            const std::uint32_t x0 = std::min(x * 2U, pw - 1U);
                            const std::uint32_t x1 = std::min(x * 2U + 1U, pw - 1U);
                            const std::size_t idx[4] = {
                                (static_cast<std::size_t>(y0) * pw + x0) * 4U,
                                (static_cast<std::size_t>(y0) * pw + x1) * 4U,
                                (static_cast<std::size_t>(y1) * pw + x0) * 4U,
                                (static_cast<std::size_t>(y1) * pw + x1) * 4U,
                            };
                            const std::size_t dst_i = (static_cast<std::size_t>(y) * nw + x) * 4U;
                            for (std::size_t c = 0; c < 4U; ++c) {
                                float sum = 0.0F;
                                for (const std::size_t si : idx) {
                                    const float v = static_cast<float>(prev_buf[si + c]) / 255.0F;
                                    sum += (is_srgb && c < 3U) ? srgb_to_lin(v) : v;
                                }
                                float avg = sum * 0.25F;
                                if (is_srgb && c < 3U) {
                                    avg = lin_to_srgb(avg);
                                }
                                next_buf[dst_i + c] = static_cast<std::uint8_t>(std::clamp(avg * 255.0F + 0.5F, 0.0F, 255.0F));
                            }
                        }
                    }
                } else {
                    const std::size_t ch = (tex.format == PixelFormat::RGBA32F) ? 4U : 1U;
                    const auto* src_f = reinterpret_cast<const float*>(prev_buf.data());
                    auto* dst_f = reinterpret_cast<float*>(next_buf.data());
                    for (std::uint32_t y = 0; y < nh; ++y) {
                        const std::uint32_t y0 = std::min(y * 2U, ph - 1U);
                        const std::uint32_t y1 = std::min(y * 2U + 1U, ph - 1U);
                        for (std::uint32_t x = 0; x < nw; ++x) {
                            const std::uint32_t x0 = std::min(x * 2U, pw - 1U);
                            const std::uint32_t x1 = std::min(x * 2U + 1U, pw - 1U);
                            const std::size_t idx[4] = {
                                (static_cast<std::size_t>(y0) * pw + x0) * ch,
                                (static_cast<std::size_t>(y0) * pw + x1) * ch,
                                (static_cast<std::size_t>(y1) * pw + x0) * ch,
                                (static_cast<std::size_t>(y1) * pw + x1) * ch,
                            };
                            const std::size_t dst_i = (static_cast<std::size_t>(y) * nw + x) * ch;
                            for (std::size_t c = 0; c < ch; ++c) {
                                dst_f[dst_i + c] = 0.25F * (
                                    src_f[idx[0] + c] + src_f[idx[1] + c] +
                                    src_f[idx[2] + c] + src_f[idx[3] + c]);
                            }
                        }
                    }
                }

                cudaArray_t lvl_arr = nullptr;
                check_cuda(cudaGetMipmappedArrayLevel(&lvl_arr, entry.mip_array, lvl), "cudaGetMipmappedArrayLevel");
                const std::size_t dst_pitch = static_cast<std::size_t>(nw) * fmt_desc.pixel_bytes;
                check_cuda(
                    cudaMemcpy2DToArray(
                        lvl_arr, 0, 0, next_buf.data(), dst_pitch, dst_pitch, nh,
                        cudaMemcpyHostToDevice),
                    "cudaMemcpy2DToArray(mip)");
                total_mip_bytes += next_buf.size();
                prev_buf = std::move(next_buf);
                pw = nw;
                ph = nh;
            }

            res_desc.resType = cudaResourceTypeMipmappedArray;
            res_desc.res.mipmap.mipmap = entry.mip_array;
            tex_desc.mipmapFilterMode = cudaFilterModeLinear;
            tex_desc.minMipmapLevelClamp = 0.0F;
            tex_desc.maxMipmapLevelClamp = static_cast<float>(num_levels - 1U);
            tex_desc.maxAnisotropy = 8;
        } else {
            check_cuda(cudaMallocArray(&entry.array, &fmt_desc.channel_desc, tex.width, tex.height), "cudaMallocArray");
            const std::size_t pitch = static_cast<std::size_t>(tex.width) * fmt_desc.pixel_bytes;
            check_cuda(
                cudaMemcpy2DToArrayAsync(
                    entry.array, 0, 0, tex.pixel_data(), pitch, pitch, tex.height,
                    cudaMemcpyHostToDevice, stream),
                "cudaMemcpy2DToArrayAsync");
            res_desc.resType = cudaResourceTypeArray;
            res_desc.res.array.array = entry.array;
        }

        check_cuda(cudaCreateTextureObject(&entry.tex_obj, &res_desc, &tex_desc, nullptr), "cudaCreateTextureObject");
        entry.bytes = total_mip_bytes;
        entry.gpu_handle = gpu::GpuTextureHandle{
            .cuda_texture_object = static_cast<std::uint64_t>(entry.tex_obj),
            .width = tex.width,
            .height = tex.height,
            .color_space = static_cast<std::uint32_t>(tex.color_space),
            .flags = 0U,
        };
    }

    total_cached_bytes_ += entry.bytes;
    auto [inserted, _] = textures_.emplace(key, std::move(entry));
    return inserted->second;
}

VolumeGpuView GpuResourcePool::acquire_volume(const VolumeAsset& vol, cudaStream_t stream) {
    std::uint64_t h1 = 0x517CC1B727220A95ULL;
    std::uint64_t h2 = 0x9E3779B97F4A7C15ULL;
    hash_vec(vol.data, h1, h2);
    const ContentKey key{h1, h2, vol.data.size(), static_cast<std::uint32_t>(vol.format),
                         vol.dim_x ^ (vol.dim_y << 10U) ^ (vol.dim_z << 20U)};

    if (vol.format == VolumeFormat::OpenVDB) {
        throw std::invalid_argument(
            "OpenVDB volume resources are not supported; convert the volume to NanoVDB or DenseGrid before rendering");
    }

    if (vol.format == VolumeFormat::DenseGrid) {
        if (vol.dim_x == 0U || vol.dim_y == 0U || vol.dim_z == 0U) {
            throw std::invalid_argument("DenseGrid volume has zero dimension");
        }
        const std::size_t voxel_count =
            static_cast<std::size_t>(vol.dim_x) * static_cast<std::size_t>(vol.dim_y) *
            static_cast<std::size_t>(vol.dim_z);
        if (voxel_count > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
            vol.data.size() < voxel_count * sizeof(float)) {
            throw std::invalid_argument("DenseGrid volume payload is smaller than dim_x * dim_y * dim_z floats");
        }
        if (auto it = dense_volumes_.find(key); it != dense_volumes_.end()) {
            it->second.last_used_epoch = current_epoch_;
            return VolumeGpuView{
                .data_ptr = static_cast<CUdeviceptr>(it->second.tex_obj),
                .majorant_ptr = it->second.volume_majorants.ptr(),
                .majorant_dim_x = it->second.volume_majorant_dim_x,
                .majorant_dim_y = it->second.volume_majorant_dim_y,
                .majorant_dim_z = it->second.volume_majorant_dim_z,
                .max_value = it->second.volume_max_value,
            };
        }

        TextureEntry entry{};
        const cudaChannelFormatDesc desc = cudaCreateChannelDesc<float>();
        const cudaExtent extent = make_cudaExtent(vol.dim_x, vol.dim_y, vol.dim_z);
        check_cuda(cudaMalloc3DArray(&entry.array, &desc, extent), "cudaMalloc3DArray(dense_volume)");

        cudaMemcpy3DParms copy_params{};
        copy_params.srcPtr = make_cudaPitchedPtr(
            const_cast<std::byte*>(vol.data.data()),
            static_cast<std::size_t>(vol.dim_x) * sizeof(float),
            vol.dim_x,
            vol.dim_y);
        copy_params.dstArray = entry.array;
        copy_params.extent = extent;
        copy_params.kind = cudaMemcpyHostToDevice;
        check_cuda(cudaMemcpy3DAsync(&copy_params, stream), "cudaMemcpy3DAsync(dense_volume)");

        cudaResourceDesc res_desc{};
        res_desc.resType = cudaResourceTypeArray;
        res_desc.res.array.array = entry.array;

        cudaTextureDesc tex_desc{};
        tex_desc.addressMode[0] = cudaAddressModeBorder;
        tex_desc.addressMode[1] = cudaAddressModeBorder;
        tex_desc.addressMode[2] = cudaAddressModeBorder;
        tex_desc.filterMode = cudaFilterModeLinear;
        tex_desc.readMode = cudaReadModeElementType;
        tex_desc.normalizedCoords = 1;
        check_cuda(cudaCreateTextureObject(&entry.tex_obj, &res_desc, &tex_desc, nullptr), "cudaCreateTextureObject(dense_volume)");

        // Build a conservative brick majorant grid on the GPU, dilating by one
        // neighbouring brick so trilinear reconstruction can never exceed a bound.
        constexpr std::uint32_t kBrickVoxels = 4U;
        const std::uint32_t bx = (vol.dim_x + kBrickVoxels - 1U) / kBrickVoxels;
        const std::uint32_t by = (vol.dim_y + kBrickVoxels - 1U) / kBrickVoxels;
        const std::uint32_t bz = (vol.dim_z + kBrickVoxels - 1U) / kBrickVoxels;
        const std::size_t brick_count = static_cast<std::size_t>(bx) * by * bz;
        entry.volume_majorants.allocate(brick_count * sizeof(float), stream);
        const float max_value = build_dense_volume_majorants_gpu(
            reinterpret_cast<const float*>(vol.data.data()),
            vol.dim_x, vol.dim_y, vol.dim_z,
            reinterpret_cast<float*>(entry.volume_majorants.ptr()),
            bx, by, bz, stream);
        entry.volume_majorant_dim_x = bx;
        entry.volume_majorant_dim_y = by;
        entry.volume_majorant_dim_z = bz;
        entry.volume_max_value = max_value;
        entry.bytes = vol.data.size() + brick_count * sizeof(float);
        entry.last_used_epoch = current_epoch_;
        total_cached_bytes_ += entry.bytes;
        auto [inserted, _] = dense_volumes_.emplace(key, std::move(entry));
        return VolumeGpuView{
            .data_ptr = static_cast<CUdeviceptr>(inserted->second.tex_obj),
            .majorant_ptr = inserted->second.volume_majorants.ptr(),
            .majorant_dim_x = inserted->second.volume_majorant_dim_x,
            .majorant_dim_y = inserted->second.volume_majorant_dim_y,
            .majorant_dim_z = inserted->second.volume_majorant_dim_z,
            .max_value = inserted->second.volume_max_value,
        };
    }

    if (auto it = volumes_.find(key); it != volumes_.end()) {
        it->second.last_used_epoch = current_epoch_;
        // Blob-backed NanoVDB volumes use the tree's global maximum as their
        // conservative majorant and are refined on device when possible.
        float max_value = 1.0F;
#if __has_include(<nanovdb/NanoVDB.h>)
        if (vol.format == VolumeFormat::NanoVDB && vol.data.size() >= sizeof(nanovdb::GridData)) {
            const auto* grid = reinterpret_cast<const nanovdb::FloatGrid*>(vol.data.data());
            if (grid->gridType() == nanovdb::GridType::Float) {
                const float m = std::max(grid->tree().root().maximum(), grid->tree().root().background());
                if (std::isfinite(m) && m > 0.0F) {
                    max_value = m;
                }
            }
        }
#endif
        return VolumeGpuView{.data_ptr = it->second.buffer.ptr(), .max_value = max_value};
    }
    BlobEntry entry{};
    entry.buffer.upload(vol.data, stream);
    entry.bytes = entry.buffer.size();
    entry.last_used_epoch = current_epoch_;
    total_cached_bytes_ += entry.bytes;
    float max_value = 1.0F;
#if __has_include(<nanovdb/NanoVDB.h>)
    if (vol.format == VolumeFormat::NanoVDB && vol.data.size() >= sizeof(nanovdb::GridData)) {
        const auto* grid = reinterpret_cast<const nanovdb::FloatGrid*>(vol.data.data());
        if (grid->gridType() == nanovdb::GridType::Float) {
            const float m = std::max(grid->tree().root().maximum(), grid->tree().root().background());
            if (std::isfinite(m) && m > 0.0F) {
                max_value = m;
            }
        }
    }
#endif
    auto [inserted, _] = volumes_.emplace(key, std::move(entry));
    return VolumeGpuView{.data_ptr = inserted->second.buffer.ptr(), .max_value = max_value};
}

CUdeviceptr GpuResourcePool::acquire_curve(const CurveAsset& curve, cudaStream_t stream) {
    std::uint64_t h1 = 0xD1B54A32D192ED03ULL;
    std::uint64_t h2 = 0x94D049BB133111EBULL;
    hash_vec(curve.control_points, h1, h2);
    hash_vec(curve.radii, h1, h2);
    const std::size_t bytes = curve.control_points.size() * sizeof(Vec3);
    const ContentKey key{h1, h2, bytes, static_cast<std::uint32_t>(curve.basis), 0U};

    if (auto it = curves_.find(key); it != curves_.end()) {
        it->second.last_used_epoch = current_epoch_;
        return it->second.buffer.ptr();
    }
    BlobEntry entry{};
    entry.buffer.upload(curve.control_points, stream);
    entry.bytes = entry.buffer.size();
    entry.last_used_epoch = current_epoch_;
    total_cached_bytes_ += entry.bytes;
    auto [inserted, _] = curves_.emplace(key, std::move(entry));
    return inserted->second.buffer.ptr();
}

CUdeviceptr GpuResourcePool::acquire_program(const ProgramAsset& prog, cudaStream_t stream) {
    std::uint64_t h1 = 0x3C6EF372FE94F82BULL;
    std::uint64_t h2 = 0xBB67AE8584CAA73BULL;
    hash_vec(prog.code, h1, h2);
    const ContentKey key{h1, h2, prog.code.size(), static_cast<std::uint32_t>(prog.kind), 0U};

    if (auto it = programs_.find(key); it != programs_.end()) {
        it->second.last_used_epoch = current_epoch_;
        return it->second.buffer.ptr();
    }
    BlobEntry entry{};
    entry.buffer.upload(prog.code, stream);
    entry.bytes = entry.buffer.size();
    entry.last_used_epoch = current_epoch_;
    total_cached_bytes_ += entry.bytes;
    auto [inserted, _] = programs_.emplace(key, std::move(entry));
    return inserted->second.buffer.ptr();
}

void GpuResourcePool::collect_garbage() {
    evicted_count_ += evict_expired(meshes_, current_epoch_, max_idle_epochs_, total_cached_bytes_);
    evicted_count_ += evict_expired(textures_, current_epoch_, max_idle_epochs_, total_cached_bytes_);
    evicted_count_ += evict_expired(dense_volumes_, current_epoch_, max_idle_epochs_, total_cached_bytes_);
    evicted_count_ += evict_expired(volumes_, current_epoch_, max_idle_epochs_, total_cached_bytes_);
    evicted_count_ += evict_expired(curves_, current_epoch_, max_idle_epochs_, total_cached_bytes_);
    evicted_count_ += evict_expired(programs_, current_epoch_, max_idle_epochs_, total_cached_bytes_);

    if (total_cached_bytes_ <= max_cache_bytes_) {
        return;
    }

    // Memory-budget LRU pass for entries not used in the current epoch.
    struct Candidate {
        enum class Kind : std::uint8_t { Mesh, Texture, Volume, DenseVolume, Curve, Program };
        Kind kind;
        ContentKey key;
        std::uint64_t epoch;
    };
    std::vector<Candidate> candidates;
    for (const auto& [k, v] : meshes_) {
        if (v.last_used_epoch < current_epoch_) candidates.push_back({Candidate::Kind::Mesh, k, v.last_used_epoch});
    }
    for (const auto& [k, v] : textures_) {
        if (v.last_used_epoch < current_epoch_) candidates.push_back({Candidate::Kind::Texture, k, v.last_used_epoch});
    }
    for (const auto& [k, v] : volumes_) {
        if (v.last_used_epoch < current_epoch_) candidates.push_back({Candidate::Kind::Volume, k, v.last_used_epoch});
    }
    for (const auto& [k, v] : dense_volumes_) {
        if (v.last_used_epoch < current_epoch_) candidates.push_back({Candidate::Kind::DenseVolume, k, v.last_used_epoch});
    }
    for (const auto& [k, v] : curves_) {
        if (v.last_used_epoch < current_epoch_) candidates.push_back({Candidate::Kind::Curve, k, v.last_used_epoch});
    }
    for (const auto& [k, v] : programs_) {
        if (v.last_used_epoch < current_epoch_) candidates.push_back({Candidate::Kind::Program, k, v.last_used_epoch});
    }

    std::sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
        return a.epoch < b.epoch;
    });

    for (const auto& c : candidates) {
        if (total_cached_bytes_ <= max_cache_bytes_) break;
        switch (c.kind) {
            case Candidate::Kind::Mesh:
                if (auto it = meshes_.find(c.key); it != meshes_.end()) {
                    total_cached_bytes_ -= it->second.bytes;
                    meshes_.erase(it);
                    ++evicted_count_;
                }
                break;
            case Candidate::Kind::Texture:
                if (auto it = textures_.find(c.key); it != textures_.end()) {
                    total_cached_bytes_ -= it->second.bytes;
                    textures_.erase(it);
                    ++evicted_count_;
                }
                break;
            case Candidate::Kind::Volume:
                if (auto it = volumes_.find(c.key); it != volumes_.end()) {
                    total_cached_bytes_ -= it->second.bytes;
                    volumes_.erase(it);
                    ++evicted_count_;
                }
                break;
            case Candidate::Kind::DenseVolume:
                if (auto it = dense_volumes_.find(c.key); it != dense_volumes_.end()) {
                    total_cached_bytes_ -= it->second.bytes;
                    dense_volumes_.erase(it);
                    ++evicted_count_;
                }
                break;
            case Candidate::Kind::Curve:
                if (auto it = curves_.find(c.key); it != curves_.end()) {
                    total_cached_bytes_ -= it->second.bytes;
                    curves_.erase(it);
                    ++evicted_count_;
                }
                break;
            case Candidate::Kind::Program:
                if (auto it = programs_.find(c.key); it != programs_.end()) {
                    total_cached_bytes_ -= it->second.bytes;
                    programs_.erase(it);
                    ++evicted_count_;
                }
                break;
        }
    }
}

void GpuResourcePool::clear() {
    meshes_.clear();
    textures_.clear();
    volumes_.clear();
    dense_volumes_.clear();
    curves_.clear();
    programs_.clear();
    total_cached_bytes_ = 0;
}

PoolStats GpuResourcePool::stats() const noexcept {
    return PoolStats{
        .current_epoch = current_epoch_,
        .cached_meshes = meshes_.size(),
        .cached_textures = textures_.size(),
        .cached_volumes = volumes_.size(),
        .cached_curves = curves_.size(),
        .cached_programs = programs_.size(),
        .total_cached_bytes = total_cached_bytes_,
        .mesh_hits = mesh_hits_,
        .mesh_misses = mesh_misses_,
        .texture_hits = texture_hits_,
        .texture_misses = texture_misses_,
        .evicted_count = evicted_count_,
    };
}

} // namespace vortex::internal
