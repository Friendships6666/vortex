#pragma once

#include "scene_lowering.hpp"

#include <vortex/gpu_scene.hpp>

#include <cuda.h>
#include <cuda_runtime.h>
#include <optix.h>

#include <cstddef>
#include <cstdint>
#include <unordered_map>

extern "C++" {
namespace vortex::internal {

struct ContentKey {
    std::uint64_t h1{};
    std::uint64_t h2{};
    std::uint64_t byte_size{};
    std::uint32_t meta0{};
    std::uint32_t meta1{};

    bool operator==(const ContentKey& other) const noexcept {
        return h1 == other.h1 && h2 == other.h2 && byte_size == other.byte_size &&
               meta0 == other.meta0 && meta1 == other.meta1;
    }
};

struct ContentKeyHash {
    std::size_t operator()(const ContentKey& k) const noexcept {
        std::size_t seed = static_cast<std::size_t>(k.h1 ^ (k.h2 * 0x9E3779B97F4A7C15ULL));
        seed ^= static_cast<std::size_t>(k.byte_size) + 0x9E3779B9U + (seed << 6U) + (seed >> 2U);
        seed ^= static_cast<std::size_t>(k.meta0) | (static_cast<std::size_t>(k.meta1) << 32U);
        return seed;
    }
};

class AsyncDeviceBuffer {
public:
    AsyncDeviceBuffer() = default;
    explicit AsyncDeviceBuffer(std::size_t size_bytes, cudaStream_t stream = nullptr);
    AsyncDeviceBuffer(const AsyncDeviceBuffer&) = delete;
    AsyncDeviceBuffer& operator=(const AsyncDeviceBuffer&) = delete;
    AsyncDeviceBuffer(AsyncDeviceBuffer&& other) noexcept;
    AsyncDeviceBuffer& operator=(AsyncDeviceBuffer&& other) noexcept;
    ~AsyncDeviceBuffer();

    void allocate(std::size_t size_bytes, cudaStream_t stream = nullptr);

    template <typename T>
    void upload(const std::vector<T>& data, cudaStream_t stream = nullptr) {
        if (data.empty()) {
            free();
            return;
        }
        allocate(data.size() * sizeof(T), stream);
        cudaMemcpyAsync(reinterpret_cast<void*>(ptr_), data.data(), size_, cudaMemcpyHostToDevice, stream);
    }

    template <typename T>
    void upload_one(const T& value, cudaStream_t stream = nullptr) {
        allocate(sizeof(T), stream);
        cudaMemcpyAsync(reinterpret_cast<void*>(ptr_), &value, sizeof(T), cudaMemcpyHostToDevice, stream);
    }

    void free();

    [[nodiscard]] CUdeviceptr ptr() const noexcept { return ptr_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }

private:
    CUdeviceptr ptr_{0};
    std::size_t size_{0};
    cudaStream_t stream_{nullptr};
};

struct MeshEntry {
    AsyncDeviceBuffer positions;
    AsyncDeviceBuffer normals;
    AsyncDeviceBuffer tangents;
    AsyncDeviceBuffer texcoords;
    AsyncDeviceBuffer colors;
    AsyncDeviceBuffer indices;
    AsyncDeviceBuffer gas_buffer;
    OptixTraversableHandle gas_handle{0};
    gpu::GpuGeometryMesh gpu_mesh{};
    std::uint64_t bytes{};
    std::uint64_t last_used_epoch{};
};

struct VolumeGpuView {
    CUdeviceptr data_ptr{0};
    CUdeviceptr majorant_ptr{0};
    std::uint32_t majorant_dim_x{0};
    std::uint32_t majorant_dim_y{0};
    std::uint32_t majorant_dim_z{0};
    float max_value{0.0F};
};

struct TextureEntry {
    cudaArray_t array{nullptr};
    cudaMipmappedArray_t mip_array{nullptr};
    cudaTextureObject_t tex_obj{0};
    gpu::GpuTextureHandle gpu_handle{};
    AsyncDeviceBuffer volume_majorants;
    std::uint32_t volume_majorant_dim_x{0};
    std::uint32_t volume_majorant_dim_y{0};
    std::uint32_t volume_majorant_dim_z{0};
    float volume_max_value{0.0F};
    std::uint64_t bytes{};
    std::uint64_t last_used_epoch{};

    TextureEntry() = default;
    TextureEntry(const TextureEntry&) = delete;
    TextureEntry& operator=(const TextureEntry&) = delete;
    TextureEntry(TextureEntry&& other) noexcept;
    TextureEntry& operator=(TextureEntry&& other) noexcept;
    ~TextureEntry();
    void destroy();
};

struct BlobEntry {
    AsyncDeviceBuffer buffer;
    std::uint64_t bytes{};
    std::uint64_t last_used_epoch{};
};

struct PoolStats {
    std::uint64_t current_epoch{};
    std::size_t cached_meshes{};
    std::size_t cached_textures{};
    std::size_t cached_volumes{};
    std::size_t cached_curves{};
    std::size_t cached_programs{};
    std::uint64_t total_cached_bytes{};
    std::uint64_t mesh_hits{};
    std::uint64_t mesh_misses{};
    std::uint64_t texture_hits{};
    std::uint64_t texture_misses{};
    std::uint64_t evicted_count{};
};

class GpuResourcePool {
public:
    GpuResourcePool(
        OptixDeviceContext context,
        std::uint64_t max_idle_epochs = 4,
        std::uint64_t max_cache_bytes = 512ULL * 1024ULL * 1024ULL);
    GpuResourcePool(const GpuResourcePool&) = delete;
    GpuResourcePool& operator=(const GpuResourcePool&) = delete;
    ~GpuResourcePool();

    void begin_epoch();

    [[nodiscard]] const MeshEntry& acquire_mesh(const LoweredMesh& mesh, cudaStream_t stream = nullptr);
    [[nodiscard]] const TextureEntry& acquire_texture(const LoweredTexture& tex, cudaStream_t stream = nullptr);
    [[nodiscard]] VolumeGpuView acquire_volume(const VolumeAsset& vol, cudaStream_t stream = nullptr);
    [[nodiscard]] CUdeviceptr acquire_curve(const CurveAsset& curve, cudaStream_t stream = nullptr);
    [[nodiscard]] CUdeviceptr acquire_program(const ProgramAsset& prog, cudaStream_t stream = nullptr);

    void collect_garbage();
    void clear();

    [[nodiscard]] PoolStats stats() const noexcept;

private:
    OptixDeviceContext context_{nullptr};
    std::uint64_t max_idle_epochs_{4};
    std::uint64_t max_cache_bytes_{512ULL * 1024ULL * 1024ULL};
    std::uint64_t current_epoch_{0};

    std::unordered_map<ContentKey, MeshEntry, ContentKeyHash> meshes_;
    std::unordered_map<ContentKey, TextureEntry, ContentKeyHash> textures_;
    std::unordered_map<ContentKey, BlobEntry, ContentKeyHash> volumes_;
    std::unordered_map<ContentKey, TextureEntry, ContentKeyHash> dense_volumes_;
    std::unordered_map<ContentKey, BlobEntry, ContentKeyHash> curves_;
    std::unordered_map<ContentKey, BlobEntry, ContentKeyHash> programs_;

    std::uint64_t total_cached_bytes_{0};
    std::uint64_t mesh_hits_{0};
    std::uint64_t mesh_misses_{0};
    std::uint64_t texture_hits_{0};
    std::uint64_t texture_misses_{0};
    std::uint64_t evicted_count_{0};
};

} // namespace vortex::internal
}
