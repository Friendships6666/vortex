#pragma once

#include <vortex/core.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace vortex {

struct CudaEventSemaphore {
    void* cuda_event{nullptr};
};

struct VulkanExternalSemaphore {
    int fd{-1};
    bool is_timeline{false};
    std::uint64_t timeline_value{0};
};

struct SyncFdSemaphore {
    int sync_fd{-1};
};

using SemaphoreHandle = std::variant<CudaEventSemaphore, VulkanExternalSemaphore, SyncFdSemaphore>;

struct RenderSync {
    std::vector<SemaphoreHandle> wait_semaphores;
    std::vector<SemaphoreHandle> signal_semaphores;
};

struct ExternalImageTarget {
    int memory_fd{-1};
    std::uint64_t allocation_size{};
    std::uint64_t offset{};
    std::uint32_t width{};
    std::uint32_t height{};
    PixelFormat format{PixelFormat::RGBA8_UNorm};
};

struct RenderSettings {
    std::uint32_t width{1024};
    std::uint32_t height{768};
    std::uint32_t spp{64};
    std::uint32_t max_bounces{4};
    std::optional<ExternalImageTarget> external_target{};
};

struct GpuImageHandle {
    std::uint64_t device_ptr{};
    std::uint64_t cuda_mipmapped_array{};
    std::uint64_t size_bytes{};
    std::uint32_t width{};
    std::uint32_t height{};
    std::uint32_t row_pitch_bytes{};
    PixelFormat format{PixelFormat::RGBA8_UNorm};
    int memory_fd{-1};
};

class RenderReceipt {
public:
    RenderReceipt() = default;

    [[nodiscard]] const GpuImageHandle& image() const noexcept;
    [[nodiscard]] void* completion_event() const noexcept;
    [[nodiscard]] bool is_ready() const;
    void wait() const;

private:
    friend class OptixRenderer;
    struct State;
    std::shared_ptr<State> state_;
};

class OptixRenderer {
public:
    explicit OptixRenderer(std::string optix_ir_path = {});
    OptixRenderer(const OptixRenderer&) = delete;
    OptixRenderer& operator=(const OptixRenderer&) = delete;
    ~OptixRenderer();

    [[nodiscard]] Result<RenderReceipt> render_async(
        const SceneData& scene,
        const RenderSettings& settings,
        const RenderSync& sync = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace vortex
