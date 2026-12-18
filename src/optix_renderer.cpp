module;

#include <vortex/postprocess.hpp>
#include <vortex/gpu_scene.hpp>

#include <cuda.h>
#include <cuda_runtime.h>

#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <expected>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <variant>
#include <vector>

module vortex;

#include "scene_lowering.hpp"
#include "gpu_resource_pool.hpp"

namespace vortex {
namespace {

std::vector<double> make_hdri_cdf(const internal::LoweredTexture& tex, gpu::GpuEnvironment& env) {
    if (tex.format != PixelFormat::RGBA32F || tex.color_space != ColorSpace::Linear ||
        !tex.width || !tex.height || tex.pixel_size() / 16 / tex.width < tex.height) return {};
    const auto w = std::min(tex.width, 1024U);
    const auto h = std::min(tex.height, 512U);
    std::vector<double> cdf(static_cast<std::size_t>(w) * h + 1);
    for (std::uint32_t y = 0; y < tex.height; ++y) {
        const double lat_weight = std::sin(std::numbers::pi * (y + 0.5) / tex.height);
        const auto row = static_cast<std::uint64_t>(y) * h / tex.height * w;
        for (std::uint32_t x = 0; x < tex.width; ++x) {
            float rgb[3];
            std::memcpy(rgb, tex.pixel_data() + (static_cast<std::size_t>(y) * tex.width + x) * 16, sizeof(rgb));
            const double lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
            if (std::isfinite(lum) && lum > 0.0) {
                cdf[row + static_cast<std::uint64_t>(x) * w / tex.width + 1] += lum * lat_weight;
            }
        }
    }
    for (std::size_t i = 1; i < cdf.size(); ++i) cdf[i] += cdf[i - 1];
    const double total = cdf.back();
    if (!(total > 0.0) || !std::isfinite(total)) return {};
    // Filtered texture lookups can be nonzero outside the occupied texel bins.
    // Mix in a uniform solid-angle distribution to keep all directions sampleable.
    constexpr double uniform_weight = 0.02;
    const double theta_step = std::numbers::pi / h;
    double top_cos = 1.0;
    for (std::uint32_t y = 0; y < h; ++y) {
        const double bottom_cos = std::cos((y + 1) * theta_step);
        const double row_mass = (top_cos - bottom_cos) * 0.5;
        const double row_start = (1.0 - top_cos) * 0.5;
        const auto offset = static_cast<std::size_t>(y) * w;
        for (std::uint32_t x = 1; x <= w; ++x) {
            const double uniform_cdf = row_start + row_mass * x / w;
            auto& entry = cdf[offset + x];
            entry = (1.0 - uniform_weight) * (entry / total) + uniform_weight * uniform_cdf;
        }
        top_cos = bottom_cos;
    }
    cdf.back() = 1.0;
    env.hdri_cdf_width = w;
    env.hdri_cdf_height = h;
    return cdf;
}

void cuda_check(const cudaError_t error, const char* expression) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(expression) + ": " + cudaGetErrorString(error));
    }
}

void driver_check(const CUresult error, const char* expression) {
    if (error != CUDA_SUCCESS) {
        const char* name = nullptr;
        cuGetErrorName(error, &name);
        throw std::runtime_error(std::string(expression) + ": " + (name != nullptr ? name : "CUDA driver error"));
    }
}

void optix_check(const OptixResult result, const char* expression) {
    if (result != OPTIX_SUCCESS) {
        throw std::runtime_error(std::string(expression) + " returned OptiX error " + std::to_string(result));
    }
}

#define VORTEX_CUDA_CHECK(expression) cuda_check((expression), #expression)
#define VORTEX_DRIVER_CHECK(expression) driver_check((expression), #expression)
#define VORTEX_OPTIX_CHECK(expression) optix_check((expression), #expression)

void optix_log(unsigned int level, const char* tag, const char* message, void*) {
    if (level <= 2U) {
        std::cerr << "[OptiX " << level << "] " << tag << ": " << message << '\n';
    }
}

std::string read_binary_file(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("unable to read OptiX IR: " + path);
    }
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

template <typename T>
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE]{};
    T data{};
};

struct EmptyRecord {};

cudaExternalSemaphore_t import_external_semaphore(int fd, bool is_timeline) {
    cudaExternalSemaphoreHandleDesc desc{};
    desc.type = is_timeline
        ? cudaExternalSemaphoreHandleTypeTimelineSemaphoreFd
        : cudaExternalSemaphoreHandleTypeOpaqueFd;
    desc.handle.fd = fd;
    cudaExternalSemaphore_t sem = nullptr;
    VORTEX_CUDA_CHECK(cudaImportExternalSemaphore(&sem, &desc));
    return sem;
}

float halton_seq(std::uint32_t index, std::uint32_t base) {
    float f = 1.0F;
    float r = 0.0F;
    while (index > 0U) {
        f /= static_cast<float>(base);
        r += f * static_cast<float>(index % base);
        index /= base;
    }
    return r;
}

std::uint64_t fnv1a_mix(std::uint64_t h, std::uint64_t v) noexcept {
    h ^= v;
    h *= 1099511628211ULL;
    return h;
}

std::uint64_t compute_scene_continuity_hash(const SceneData& scene) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    h = fnv1a_mix(h, scene.resource_pool.meshes.size());
    for (const auto& m : scene.resource_pool.meshes) {
        h = fnv1a_mix(h, m.id);
        h = fnv1a_mix(h, m.positions.size());
        h = fnv1a_mix(h, m.indices.size());
    }
    h = fnv1a_mix(h, scene.resource_pool.textures.size());
    for (const auto& t : scene.resource_pool.textures) {
        h = fnv1a_mix(h, t.id);
        h = fnv1a_mix(h, t.width);
        h = fnv1a_mix(h, t.height);
    }
    h = fnv1a_mix(h, scene.binding.instances.size());
    for (const auto& inst : scene.binding.instances) {
        h = fnv1a_mix(h, inst.id);
        h = fnv1a_mix(h, inst.object_id_aov);
        h = fnv1a_mix(h, inst.target.index());
        if (const auto* mb = std::get_if<MeshBinding>(&inst.target)) {
            h = fnv1a_mix(h, mb->mesh_id);
            h = fnv1a_mix(h, mb->slices.size());
            for (const auto& s : mb->slices) {
                h = fnv1a_mix(h, s.art_profile_id);
            }
        }
    }
    h = fnv1a_mix(h, scene.light_pool.lights.size());
    for (const auto& l : scene.light_pool.lights) {
        h = fnv1a_mix(h, l.id);
        h = fnv1a_mix(h, l.shape.index());
    }
    h = fnv1a_mix(h, static_cast<std::uint64_t>(scene.scene_settings.environment.kind));
    h = fnv1a_mix(h, scene.scene_settings.environment.hdri.texture_id);
    h = fnv1a_mix(h, static_cast<std::uint64_t>(scene.scene_settings.integrator.kind));
    h = fnv1a_mix(h, static_cast<std::uint64_t>(scene.scene_settings.dlss.mode));
    h = fnv1a_mix(h, static_cast<std::uint64_t>(scene.scene_settings.dlss.quality));
    return h;
}

bool is_camera_cut(const gpu::GpuCamera& prev, const gpu::GpuCamera& curr) noexcept {
    const float dx = curr.position[0] - prev.position[0];
    const float dy = curr.position[1] - prev.position[1];
    const float dz = curr.position[2] - prev.position[2];
    const float dist_sq = dx * dx + dy * dy + dz * dz;
    if (dist_sq > 4.0F) { // > 2m teleport in a single frame
        return true;
    }
    const float fwd_dot =
        curr.forward[0] * prev.forward[0] +
        curr.forward[1] * prev.forward[1] +
        curr.forward[2] * prev.forward[2];
    if (fwd_dot < 0.7071F) { // > 45 deg sudden camera rotation
        return true;
    }
    const float fov_ratio = std::abs(curr.tan_half_fov_y - prev.tan_half_fov_y) /
                            std::max(prev.tan_half_fov_y, 1.0e-4F);
    return fov_ratio > 0.25F;
}

template <typename T>
std::uint64_t hash_pod_vec(std::uint64_t h, const std::vector<T>& v) noexcept {
    h = fnv1a_mix(h, v.size());
    if (!v.empty()) {
        const auto* ptr = reinterpret_cast<const std::uint8_t*>(v.data());
        const std::size_t nbytes = v.size() * sizeof(T);
        std::size_t i = 0;
        while (i + 8 <= nbytes) {
            std::uint64_t w = 0;
            std::memcpy(&w, ptr + i, 8);
            h = fnv1a_mix(h, w);
            i += 8;
        }
        if (i < nbytes) {
            std::uint64_t tail = 0;
            std::memcpy(&tail, ptr + i, nbytes - i);
            h = fnv1a_mix(h, tail);
        }
    }
    return h;
}

} // namespace

struct RenderReceipt::State {
    GpuImageHandle image{};
    cudaEvent_t completion_event{nullptr};
    internal::AsyncDeviceBuffer output_buf;
    std::vector<cudaExternalSemaphore_t> imported_semaphores;
    cudaExternalMemory_t imported_ext_memory{nullptr};
    cudaMipmappedArray_t mapped_mip_array{nullptr};

    ~State() {
        if (completion_event != nullptr) {
            cudaEventSynchronize(completion_event);
            cudaEventDestroy(completion_event);
            completion_event = nullptr;
        }
        if (mapped_mip_array != nullptr) {
            cudaFreeMipmappedArray(mapped_mip_array);
            mapped_mip_array = nullptr;
        }
        if (imported_ext_memory != nullptr) {
            cudaDestroyExternalMemory(imported_ext_memory);
            imported_ext_memory = nullptr;
        }
        for (cudaExternalSemaphore_t sem : imported_semaphores) {
            if (sem != nullptr) {
                cudaDestroyExternalSemaphore(sem);
            }
        }
    }
};

const GpuImageHandle& RenderReceipt::image() const noexcept {
    static const GpuImageHandle kEmpty{};
    return state_ ? state_->image : kEmpty;
}

void* RenderReceipt::completion_event() const noexcept {
    return state_ ? static_cast<void*>(state_->completion_event) : nullptr;
}

bool RenderReceipt::is_ready() const {
    if (!state_ || state_->completion_event == nullptr) {
        return true;
    }
    const cudaError_t err = cudaEventQuery(state_->completion_event);
    if (err == cudaSuccess) {
        return true;
    }
    if (err == cudaErrorNotReady) {
        return false;
    }
    VORTEX_CUDA_CHECK(err);
    return false;
}

void RenderReceipt::wait() const {
    if (state_ && state_->completion_event != nullptr) {
        VORTEX_CUDA_CHECK(cudaEventSynchronize(state_->completion_event));
    }
}

StatusResult RenderReceipt::copy_to_host(void* dst, std::size_t size_bytes) const {
    if (!state_ || state_->image.device_ptr == 0ULL) {
        return std::unexpected(Error{ErrorCode::InvalidScene, "render receipt has no device image"});
    }
    if (dst == nullptr || size_bytes < state_->image.size_bytes) {
        return std::unexpected(Error{ErrorCode::InvalidScene, "destination buffer is null or too small"});
    }
    wait();
    const cudaError_t err = cudaMemcpy(
        dst,
        reinterpret_cast<const void*>(state_->image.device_ptr),
        state_->image.size_bytes,
        cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        return std::unexpected(Error{ErrorCode::InvalidScene, cudaGetErrorString(err)});
    }
    return {};
}

struct OptixRenderer::Impl {
    std::string ir_path;
    cudaStream_t stream{nullptr};
    OptixDeviceContext context{nullptr};
    std::unique_ptr<internal::GpuResourcePool> resource_pool;
    OptixModule module{nullptr};
    OptixProgramGroup raygen{nullptr};
    OptixProgramGroup miss_radiance{nullptr};
    OptixProgramGroup miss_shadow{nullptr};
    OptixProgramGroup hitgroup{nullptr};
    OptixPipeline pipeline{nullptr};

    // Temporal / DLSS persistent state across frames
    std::uint32_t frame_index{0};
    bool has_prev_frame{false};
    gpu::GpuCamera prev_camera{};
    std::uint32_t prev_display_width{0};
    std::uint32_t prev_display_height{0};
    std::uint32_t prev_render_width{0};
    std::uint32_t prev_render_height{0};
    std::uint64_t prev_scene_hash{0};
    internal::AsyncDeviceBuffer prev_history_hdr;
    internal::AsyncDeviceBuffer nrc_hash_buf;
    internal::AsyncDeviceBuffer ws_guide_buf;
    internal::AsyncDeviceBuffer ws_guide_train_buf;

    // Persistent OptiX Denoiser cache (avoids recreating denoiser + setup every frame)
    OptixDenoiser cached_denoiser{nullptr};
    std::uint32_t cached_den_w{0};
    std::uint32_t cached_den_h{0};
    OptixDenoiserModelKind cached_den_model{OPTIX_DENOISER_MODEL_KIND_HDR};
    bool cached_den_albedo{false};
    bool cached_den_normal{false};
    internal::AsyncDeviceBuffer cached_den_state_buf;
    internal::AsyncDeviceBuffer cached_den_scratch_buf;
    internal::AsyncDeviceBuffer cached_den_intensity_buf;

    // Persistent SBT cache
    OptixShaderBindingTable cached_sbt{};
    internal::AsyncDeviceBuffer cached_sbt_rg;
    internal::AsyncDeviceBuffer cached_sbt_ms;
    internal::AsyncDeviceBuffer cached_sbt_hg;

    // Persistent IAS (TLAS) cache
    std::uint64_t cached_ias_hash{0};
    OptixTraversableHandle cached_ias_handle{0};
    internal::AsyncDeviceBuffer cached_ias_instances_buf;
    internal::AsyncDeviceBuffer cached_ias_temp_buf;
    internal::AsyncDeviceBuffer cached_ias_buf;

    // Persistent scene-table cache
    std::uint64_t cached_tables_hash{0};
    internal::AsyncDeviceBuffer ws_buf_meshes;
    internal::AsyncDeviceBuffer ws_buf_slices;
    internal::AsyncDeviceBuffer ws_buf_instances;
    internal::AsyncDeviceBuffer ws_buf_profiles;
    internal::AsyncDeviceBuffer ws_buf_headers;
    internal::AsyncDeviceBuffer ws_buf_openpbr;
    internal::AsyncDeviceBuffer ws_buf_anime;
    internal::AsyncDeviceBuffer ws_buf_mix;
    internal::AsyncDeviceBuffer ws_buf_textures;
    internal::AsyncDeviceBuffer ws_buf_lights;
    internal::AsyncDeviceBuffer ws_buf_volume_arts;
    internal::AsyncDeviceBuffer ws_buf_volume_instances;

    // Persistent render workspace buffers
    internal::AsyncDeviceBuffer ws_accum_buf;
    internal::AsyncDeviceBuffer ws_albedo_buf;
    internal::AsyncDeviceBuffer ws_normal_buf;
    internal::AsyncDeviceBuffer ws_denoised_buf;
    internal::AsyncDeviceBuffer ws_params_buf;

    explicit Impl(std::string path) : ir_path(std::move(path)) {
        if (ir_path.empty()) {
#ifdef VORTEX_RENDER_IR_PATH
            ir_path = VORTEX_RENDER_IR_PATH;
#else
            throw std::runtime_error("VORTEX_RENDER_IR_PATH is not defined");
#endif
        }

        VORTEX_CUDA_CHECK(cudaFree(nullptr));
        CUcontext current_context = nullptr;
        VORTEX_DRIVER_CHECK(cuCtxGetCurrent(&current_context));
        if (current_context == nullptr) {
            throw std::runtime_error("CUDA current context was not created");
        }

        VORTEX_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        VORTEX_OPTIX_CHECK(optixInit());
        OptixDeviceContextOptions context_options{};
        context_options.logCallbackFunction = optix_log;
        context_options.logCallbackLevel = 2;
        VORTEX_OPTIX_CHECK(optixDeviceContextCreate(current_context, &context_options, &context));

        resource_pool = std::make_unique<internal::GpuResourcePool>(context);

        const std::string optix_ir = read_binary_file(ir_path);
        OptixModuleCompileOptions module_options{};
        module_options.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
        module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
        module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

        OptixPipelineCompileOptions pipeline_options{};
        pipeline_options.usesMotionBlur = 0;
        pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
        pipeline_options.numPayloadValues = 11;
        pipeline_options.numAttributeValues = 2;
        pipeline_options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
        pipeline_options.pipelineLaunchParamsVariableName = "params";
        pipeline_options.pipelineLaunchParamsSizeInBytes = sizeof(gpu::LaunchParams);

        char log[8192];
        std::size_t log_size = sizeof(log);
        VORTEX_OPTIX_CHECK(optixModuleCreate(
            context, &module_options, &pipeline_options,
            optix_ir.data(), optix_ir.size(), log, &log_size, &module));

        OptixProgramGroupOptions pg_options{};

        OptixProgramGroupDesc rg_desc{};
        rg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        rg_desc.raygen.module = module;
        rg_desc.raygen.entryFunctionName = "__raygen__rg";
        log_size = sizeof(log);
        VORTEX_OPTIX_CHECK(optixProgramGroupCreate(context, &rg_desc, 1, &pg_options, log, &log_size, &raygen));

        OptixProgramGroupDesc ms_rad_desc{};
        ms_rad_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        ms_rad_desc.miss.module = module;
        ms_rad_desc.miss.entryFunctionName = "__miss__ms";
        log_size = sizeof(log);
        VORTEX_OPTIX_CHECK(optixProgramGroupCreate(context, &ms_rad_desc, 1, &pg_options, log, &log_size, &miss_radiance));

        OptixProgramGroupDesc ms_shd_desc{};
        ms_shd_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        ms_shd_desc.miss.module = module;
        ms_shd_desc.miss.entryFunctionName = "__miss__shadow";
        log_size = sizeof(log);
        VORTEX_OPTIX_CHECK(optixProgramGroupCreate(context, &ms_shd_desc, 1, &pg_options, log, &log_size, &miss_shadow));

        OptixProgramGroupDesc hg_desc{};
        hg_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        hg_desc.hitgroup.moduleCH = module;
        hg_desc.hitgroup.entryFunctionNameCH = "__closesthit__ch";
        log_size = sizeof(log);
        VORTEX_OPTIX_CHECK(optixProgramGroupCreate(context, &hg_desc, 1, &pg_options, log, &log_size, &hitgroup));

        const OptixProgramGroup groups[] = {raygen, miss_radiance, miss_shadow, hitgroup};
        OptixPipelineLinkOptions link_options{};
        link_options.maxTraceDepth = 1;
        log_size = sizeof(log);
        VORTEX_OPTIX_CHECK(optixPipelineCreate(
            context, &pipeline_options, &link_options, groups, 4, log, &log_size, &pipeline));
        VORTEX_OPTIX_CHECK(optixPipelineSetStackSizeFromCallDepths(pipeline, 1, 0, 0, 0, 2));

        SbtRecord<EmptyRecord> rg_rec{};
        SbtRecord<EmptyRecord> ms_recs[2]{};
        SbtRecord<EmptyRecord> hg_rec{};
        VORTEX_OPTIX_CHECK(optixSbtRecordPackHeader(raygen, &rg_rec));
        VORTEX_OPTIX_CHECK(optixSbtRecordPackHeader(miss_radiance, &ms_recs[0]));
        VORTEX_OPTIX_CHECK(optixSbtRecordPackHeader(miss_shadow, &ms_recs[1]));
        VORTEX_OPTIX_CHECK(optixSbtRecordPackHeader(hitgroup, &hg_rec));

        cached_sbt_rg.upload_one(rg_rec, stream);
        cached_sbt_ms.allocate(sizeof(ms_recs), stream);
        VORTEX_CUDA_CHECK(cudaMemcpyAsync(
            reinterpret_cast<void*>(cached_sbt_ms.ptr()), ms_recs, sizeof(ms_recs), cudaMemcpyHostToDevice, stream));
        cached_sbt_hg.upload_one(hg_rec, stream);

        cached_sbt.raygenRecord = cached_sbt_rg.ptr();
        cached_sbt.missRecordBase = cached_sbt_ms.ptr();
        cached_sbt.missRecordStrideInBytes = sizeof(SbtRecord<EmptyRecord>);
        cached_sbt.missRecordCount = 2;
        cached_sbt.hitgroupRecordBase = cached_sbt_hg.ptr();
        cached_sbt.hitgroupRecordStrideInBytes = sizeof(SbtRecord<EmptyRecord>);
        cached_sbt.hitgroupRecordCount = 1;
    }

    ~Impl() {
        if (stream != nullptr) {
            cudaStreamSynchronize(stream);
        }
        if (cached_denoiser != nullptr) {
            optixDenoiserDestroy(cached_denoiser);
            cached_denoiser = nullptr;
        }
        resource_pool.reset();
        if (pipeline != nullptr) optixPipelineDestroy(pipeline);
        if (hitgroup != nullptr) optixProgramGroupDestroy(hitgroup);
        if (miss_shadow != nullptr) optixProgramGroupDestroy(miss_shadow);
        if (miss_radiance != nullptr) optixProgramGroupDestroy(miss_radiance);
        if (raygen != nullptr) optixProgramGroupDestroy(raygen);
        if (module != nullptr) optixModuleDestroy(module);
        if (context != nullptr) optixDeviceContextDestroy(context);
        if (stream != nullptr) cudaStreamDestroy(stream);
    }
};

OptixRenderer::OptixRenderer(std::string optix_ir_path)
    : impl_(std::make_unique<Impl>(std::move(optix_ir_path))) {}

OptixRenderer::~OptixRenderer() = default;

RenderResult OptixRenderer::render_async(
    const SceneData& scene,
    const RenderSync& sync) {
    const RenderSettings& settings = scene.render_settings;
    const auto& dlss_cfg = scene.scene_settings.dlss;
    const bool use_dlss = dlss_cfg.enabled && dlss_cfg.mode != DlssMode::Off;
    if (use_dlss && dlss_cfg.controls.require_vulkan_interop && !settings.external_target.has_value()) {
        return std::unexpected(Error{
            ErrorCode::InvalidScene,
            "DLSS require_vulkan_interop is enabled but RenderSettings::external_target is not provided"});
    }

    const std::uint32_t display_w = settings.width;
    const std::uint32_t display_h = settings.height;
    const auto dlss_res = internal::compute_dlss_render_resolution(display_w, display_h, dlss_cfg);
    const std::uint32_t render_w = dlss_res.render_width;
    const std::uint32_t render_h = dlss_res.render_height;

    auto lowered_res = internal::lower_scene(scene, render_w, render_h);
    if (!lowered_res) {
        return std::unexpected(lowered_res.error());
    }
    internal::LoweredScene lowered = std::move(*lowered_res);

    if (lowered.instances.empty() && lowered.volume_instances.empty()) {
        return std::unexpected(Error{ErrorCode::InvalidScene, "scene must contain at least one render or volume instance"});
    }

    const std::uint64_t scene_hash = compute_scene_continuity_hash(scene);
    const bool res_changed = !impl_->has_prev_frame ||
        impl_->prev_display_width != display_w ||
        impl_->prev_display_height != display_h ||
        impl_->prev_render_width != render_w ||
        impl_->prev_render_height != render_h;
    const bool scene_changed = !impl_->has_prev_frame || (scene_hash != impl_->prev_scene_hash);
    const bool camera_cut = !impl_->has_prev_frame || is_camera_cut(impl_->prev_camera, lowered.camera);
    const bool reset_history = !use_dlss || res_changed || scene_changed || camera_cut;
    if (reset_history) {
        impl_->frame_index = 0;
    }

    if (use_dlss && dlss_cfg.temporal.enable_subpixel_jitter) {
        const std::uint32_t jitter_phase = (impl_->frame_index % 16U) + 1U;
        lowered.dlss.jitter_x = halton_seq(jitter_phase, 2U) - 0.5F;
        lowered.dlss.jitter_y = halton_seq(jitter_phase, 3U) - 0.5F;
    }
    const gpu::GpuCamera prev_camera = reset_history ? lowered.camera : impl_->prev_camera;

    auto state = std::make_shared<RenderReceipt::State>();
    VORTEX_CUDA_CHECK(cudaEventCreateWithFlags(&state->completion_event, cudaEventDisableTiming));

    cudaStream_t stream = impl_->stream;
    const CUstream cu_stream = reinterpret_cast<CUstream>(stream);

    // 1. Wait on caller-provided semaphores (CUDA events, Vulkan external FDs, sync FDs)
    for (const auto& sem : sync.wait_semaphores) {
        std::visit([&](const auto& s) {
            using T = std::decay_t<decltype(s)>;
            if constexpr (std::is_same_v<T, CudaEventSemaphore>) {
                if (s.cuda_event != nullptr) {
                    VORTEX_CUDA_CHECK(cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(s.cuda_event), 0));
                }
            } else if constexpr (std::is_same_v<T, VulkanExternalSemaphore>) {
                if (s.fd >= 0) {
                    cudaExternalSemaphore_t ext = import_external_semaphore(s.fd, s.is_timeline);
                    state->imported_semaphores.push_back(ext);
                    cudaExternalSemaphoreWaitParams wait_params{};
                    if (s.is_timeline) {
                        wait_params.params.fence.value = s.timeline_value;
                    }
                    VORTEX_CUDA_CHECK(cudaWaitExternalSemaphoresAsync(&ext, &wait_params, 1, stream));
                }
            } else if constexpr (std::is_same_v<T, SyncFdSemaphore>) {
                if (s.sync_fd >= 0) {
                    cudaExternalSemaphore_t ext = import_external_semaphore(s.sync_fd, false);
                    state->imported_semaphores.push_back(ext);
                    cudaExternalSemaphoreWaitParams wait_params{};
                    VORTEX_CUDA_CHECK(cudaWaitExternalSemaphoresAsync(&ext, &wait_params, 1, stream));
                }
            }
        }, sem);
    }

    // 2. Acquire pooled GPU resources for this epoch
    impl_->resource_pool->begin_epoch();

    std::vector<gpu::GpuGeometryMesh> gpu_meshes(lowered.meshes.size());
    std::vector<OptixTraversableHandle> gas_handles(lowered.meshes.size());
    for (std::size_t i = 0; i < lowered.meshes.size(); ++i) {
        const auto& entry = impl_->resource_pool->acquire_mesh(lowered.meshes[i], stream);
        gpu_meshes[i] = entry.gpu_mesh;
        gas_handles[i] = entry.gas_handle;
    }

    std::vector<gpu::GpuTextureHandle> gpu_textures(lowered.textures.size());
    for (std::size_t i = 0; i < lowered.textures.size(); ++i) {
        const auto& entry = impl_->resource_pool->acquire_texture(lowered.textures[i], stream);
        gpu_textures[i] = entry.gpu_handle;
    }

    std::vector<internal::VolumeGpuView> vol_views;
    vol_views.reserve(scene.resource_pool.volumes.size());
    for (const auto& vol : scene.resource_pool.volumes) {
        vol_views.push_back(impl_->resource_pool->acquire_volume(vol, stream));
    }
    for (std::size_t i = 0; i < lowered.volume_arts.size(); ++i) {
        auto& gva = lowered.volume_arts[i];
        const std::uint32_t ridx = lowered.volume_art_resource_indices[i];
        if (ridx < vol_views.size()) {
            const auto& view = vol_views[ridx];
            gva.device_ptr = static_cast<std::uint64_t>(view.data_ptr);
            gva.majorant_ptr = static_cast<std::uint64_t>(view.majorant_ptr);
            gva.majorant_dim_x = view.majorant_dim_x;
            gva.majorant_dim_y = view.majorant_dim_y;
            gva.majorant_dim_z = view.majorant_dim_z;
            gva.max_density = std::max(view.max_value, 1.0e-6F);
        } else {
            gva.max_density = 1.0F;
        }
        const std::uint32_t tidx = lowered.volume_art_temp_resource_indices[i];
        if (tidx < vol_views.size()) {
            const auto& temp_view = vol_views[tidx];
            gva.temperature_device_ptr = static_cast<std::uint64_t>(temp_view.data_ptr);
            const auto& temp_asset = scene.resource_pool.volumes[tidx];
            gva.temperature_format = static_cast<std::uint32_t>(temp_asset.format);
            gva.temperature_bounds_min[0] = temp_asset.bounds_min.x;
            gva.temperature_bounds_min[1] = temp_asset.bounds_min.y;
            gva.temperature_bounds_min[2] = temp_asset.bounds_min.z;
            gva.temperature_bounds_max[0] = temp_asset.bounds_max.x;
            gva.temperature_bounds_max[1] = temp_asset.bounds_max.y;
            gva.temperature_bounds_max[2] = temp_asset.bounds_max.z;
        }
    }
    for (const auto& curve : scene.resource_pool.curves) {
        (void)impl_->resource_pool->acquire_curve(curve, stream);
    }
    for (const auto& prog : scene.resource_pool.programs) {
        (void)impl_->resource_pool->acquire_program(prog, stream);
    }

    // 3. Cached IAS (TLAS) build on stream (handle empty mesh instance list gracefully for volume-only scenes)
    OptixTraversableHandle ias_handle = impl_->cached_ias_handle;
    if (!lowered.instances.empty()) {
        std::vector<OptixInstance> instances(lowered.instances.size());
        for (std::size_t i = 0; i < lowered.instances.size(); ++i) {
            const auto& inst_data = lowered.instances[i];
            OptixInstance inst{};
            std::memcpy(inst.transform, inst_data.transform_row_major, sizeof(float) * 12);
            inst.instanceId = static_cast<unsigned int>(i);
            inst.sbtOffset = 0;
            inst.visibilityMask = (inst_data.cast_shadow != 0U) ? 0xFFU : 0x02U;
            inst.flags = OPTIX_INSTANCE_FLAG_NONE;
            inst.traversableHandle = gas_handles[inst_data.mesh_index];
            instances[i] = inst;
        }

        const std::uint64_t ias_hash = hash_pod_vec(0x9E3779B97F4A7C15ULL, instances);
        if (impl_->cached_ias_handle == 0ULL || ias_hash != impl_->cached_ias_hash) {
            impl_->cached_ias_instances_buf.upload(instances, stream);

            OptixBuildInput ias_input{};
            ias_input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
            ias_input.instanceArray.instances = impl_->cached_ias_instances_buf.ptr();
            ias_input.instanceArray.numInstances = static_cast<unsigned int>(instances.size());

            OptixAccelBuildOptions ias_opts{};
            ias_opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE;
            ias_opts.operation = OPTIX_BUILD_OPERATION_BUILD;
            ias_opts.motionOptions.numKeys = 1;

            OptixAccelBufferSizes ias_sizes{};
            VORTEX_OPTIX_CHECK(optixAccelComputeMemoryUsage(impl_->context, &ias_opts, &ias_input, 1, &ias_sizes));
            if (impl_->cached_ias_temp_buf.size() < ias_sizes.tempSizeInBytes) {
                impl_->cached_ias_temp_buf.allocate(ias_sizes.tempSizeInBytes, stream);
            }
            if (impl_->cached_ias_buf.size() < ias_sizes.outputSizeInBytes) {
                impl_->cached_ias_buf.allocate(ias_sizes.outputSizeInBytes, stream);
            }
            VORTEX_OPTIX_CHECK(optixAccelBuild(
                impl_->context, cu_stream, &ias_opts, &ias_input, 1,
                impl_->cached_ias_temp_buf.ptr(), ias_sizes.tempSizeInBytes,
                impl_->cached_ias_buf.ptr(), ias_sizes.outputSizeInBytes,
                &impl_->cached_ias_handle, nullptr, 0));
            impl_->cached_ias_hash = ias_hash;
            ias_handle = impl_->cached_ias_handle;
        }
    } else {
        ias_handle = 0ULL;
    }

    // 4. Cached scene-table uploads (skip re-uploading unchanged GPU tables)
    std::uint64_t tables_hash = 0xD1B54A32D192ED03ULL;
    tables_hash = hash_pod_vec(tables_hash, gpu_meshes);
    tables_hash = hash_pod_vec(tables_hash, lowered.slices);
    tables_hash = hash_pod_vec(tables_hash, lowered.instances);
    tables_hash = hash_pod_vec(tables_hash, lowered.art_profiles);
    tables_hash = hash_pod_vec(tables_hash, lowered.shader_headers);
    tables_hash = hash_pod_vec(tables_hash, lowered.openpbr_shaders);
    tables_hash = hash_pod_vec(tables_hash, lowered.anime_shaders);
    tables_hash = hash_pod_vec(tables_hash, lowered.masked_mix_shaders);
    tables_hash = hash_pod_vec(tables_hash, gpu_textures);
    tables_hash = hash_pod_vec(tables_hash, lowered.lights);
    tables_hash = hash_pod_vec(tables_hash, lowered.volume_arts);
    tables_hash = hash_pod_vec(tables_hash, lowered.volume_instances);
    if (tables_hash != impl_->cached_tables_hash) {
        impl_->ws_buf_meshes.upload(gpu_meshes, stream);
        impl_->ws_buf_slices.upload(lowered.slices, stream);
        impl_->ws_buf_instances.upload(lowered.instances, stream);
        impl_->ws_buf_profiles.upload(lowered.art_profiles, stream);
        impl_->ws_buf_headers.upload(lowered.shader_headers, stream);
        impl_->ws_buf_openpbr.upload(lowered.openpbr_shaders, stream);
        impl_->ws_buf_anime.upload(lowered.anime_shaders, stream);
        impl_->ws_buf_mix.upload(lowered.masked_mix_shaders, stream);
        impl_->ws_buf_textures.upload(gpu_textures, stream);
        impl_->ws_buf_lights.upload(lowered.lights, stream);
        impl_->ws_buf_volume_arts.upload(lowered.volume_arts, stream);
        impl_->ws_buf_volume_instances.upload(lowered.volume_instances, stream);
        impl_->cached_tables_hash = tables_hash;
    }

    const auto& denoiser_cfg = scene.scene_settings.denoiser;
    const auto& ai_gen_cfg = scene.scene_settings.ai_gen;
    const bool use_ai_gen = ai_gen_cfg.enabled && ai_gen_cfg.mode != AiGenMode::Off;
    const bool use_optix_denoiser = denoiser_cfg.enabled && denoiser_cfg.backend == DenoiserBackend::OptiX;
    const bool use_dlss_denoiser = use_dlss && (
        dlss_cfg.mode == DlssMode::RayReconstruction ||
        dlss_cfg.mode == DlssMode::NeuralRendering ||
        dlss_cfg.mode == DlssMode::GuidedNeural3D ||
        dlss_cfg.mode == DlssMode::MultiFrameGen);
    const bool run_denoiser = use_optix_denoiser || use_dlss_denoiser;
    const bool postprocess_writes_rgba8 = run_denoiser || use_dlss || use_ai_gen;

    const std::size_t render_pixel_count = static_cast<std::size_t>(render_w) * render_h;
    const std::size_t display_pixel_count = static_cast<std::size_t>(display_w) * display_h;

    state->output_buf.allocate(display_pixel_count * sizeof(std::uint32_t), stream);
    const std::size_t accum_bytes = render_pixel_count * sizeof(float4);
    if (impl_->ws_accum_buf.size() < accum_bytes) {
        impl_->ws_accum_buf.allocate(accum_bytes, stream);
    }
    if (run_denoiser) {
        if (impl_->ws_albedo_buf.size() < accum_bytes) {
            impl_->ws_albedo_buf.allocate(accum_bytes, stream);
        }
        if (impl_->ws_normal_buf.size() < accum_bytes) {
            impl_->ws_normal_buf.allocate(accum_bytes, stream);
        }
    }

    const bool need_diff_albedo = (use_dlss && dlss_cfg.ray_recon_guides.output_diffuse_albedo) || use_ai_gen;
    const bool need_nrm_rough = (use_dlss && dlss_cfg.ray_recon_guides.output_normals_roughness) || use_ai_gen;
    const bool need_hit_dist = (use_dlss && dlss_cfg.ray_recon_guides.output_specular_hit_dist) || use_ai_gen;

    internal::AsyncDeviceBuffer diff_albedo_buf(need_diff_albedo ? render_pixel_count * sizeof(float4) : 0, stream);
    internal::AsyncDeviceBuffer spec_albedo_buf(
        (use_dlss && dlss_cfg.ray_recon_guides.output_specular_albedo) ? render_pixel_count * sizeof(float4) : 0, stream);
    internal::AsyncDeviceBuffer nrm_rough_buf(need_nrm_rough ? render_pixel_count * sizeof(float4) : 0, stream);
    internal::AsyncDeviceBuffer hit_dist_buf(need_hit_dist ? render_pixel_count * sizeof(float) : 0, stream);
    internal::AsyncDeviceBuffer motion_vec_buf(
        (use_dlss && dlss_cfg.ray_recon_guides.output_motion_vectors) ? render_pixel_count * sizeof(float2) : 0, stream);
    internal::AsyncDeviceBuffer object_id_buf(
        (use_dlss && (dlss_cfg.guided_neural_3d.use_object_id_semantics ||
                      !dlss_cfg.guided_neural_3d.bypass_object_ids.empty()))
            ? render_pixel_count * sizeof(std::uint32_t)
            : 0,
        stream);

    constexpr std::uint32_t kNrcHashSize = 65536U;
    if (lowered.integrator.enable_nrc != 0U) {
        if (impl_->nrc_hash_buf.size() != kNrcHashSize * sizeof(float4)) {
            impl_->nrc_hash_buf.allocate(kNrcHashSize * sizeof(float4), stream);
            VORTEX_CUDA_CHECK(cudaMemsetAsync(
                reinterpret_cast<void*>(impl_->nrc_hash_buf.ptr()), 0, impl_->nrc_hash_buf.size(), stream));
        } else if (reset_history) {
            VORTEX_CUDA_CHECK(cudaMemsetAsync(
                reinterpret_cast<void*>(impl_->nrc_hash_buf.ptr()), 0, impl_->nrc_hash_buf.size(), stream));
        }
    }

    constexpr std::uint32_t kGuideGridSize = 32768U;
    const bool use_path_guiding =
        (lowered.integrator.enable_path_guiding != 0U && lowered.integrator.kind == gpu::GpuIntegratorKind::PathTracing);
    float guide_cell_size = 0.35F;
    if (use_path_guiding) {
        const std::size_t guide_bytes = static_cast<std::size_t>(kGuideGridSize) * sizeof(gpu::GpuPathGuideCell);
        if (impl_->ws_guide_buf.size() != guide_bytes) {
            impl_->ws_guide_buf.allocate(guide_bytes, stream);
        }
        if (impl_->ws_guide_train_buf.size() != guide_bytes) {
            impl_->ws_guide_train_buf.allocate(guide_bytes, stream);
        }
        VORTEX_CUDA_CHECK(cudaMemsetAsync(
            reinterpret_cast<void*>(impl_->ws_guide_buf.ptr()), 0, guide_bytes, stream));
        VORTEX_CUDA_CHECK(cudaMemsetAsync(
            reinterpret_cast<void*>(impl_->ws_guide_train_buf.ptr()), 0, guide_bytes, stream));

        std::vector<std::array<float, 6>> mesh_aabbs(lowered.meshes.size(), {1.0e30F, 1.0e30F, 1.0e30F, -1.0e30F, -1.0e30F, -1.0e30F});
        std::vector<bool> mesh_has_pts(lowered.meshes.size(), false);
        for (std::size_t mi = 0; mi < lowered.meshes.size(); ++mi) {
            for (const auto& p : lowered.meshes[mi].positions) {
                mesh_aabbs[mi][0] = std::min(mesh_aabbs[mi][0], p.x);
                mesh_aabbs[mi][1] = std::min(mesh_aabbs[mi][1], p.y);
                mesh_aabbs[mi][2] = std::min(mesh_aabbs[mi][2], p.z);
                mesh_aabbs[mi][3] = std::max(mesh_aabbs[mi][3], p.x);
                mesh_aabbs[mi][4] = std::max(mesh_aabbs[mi][4], p.y);
                mesh_aabbs[mi][5] = std::max(mesh_aabbs[mi][5], p.z);
                mesh_has_pts[mi] = true;
            }
        }
        float bmin[3]{1.0e30F, 1.0e30F, 1.0e30F};
        float bmax[3]{-1.0e30F, -1.0e30F, -1.0e30F};
        bool has_bounds = false;
        for (const auto& inst : lowered.instances) {
            if (inst.mesh_index >= lowered.meshes.size() || !mesh_has_pts[inst.mesh_index]) continue;
            const auto& aabb = mesh_aabbs[inst.mesh_index];
            const float* m = inst.transform_row_major;
            for (int corner = 0; corner < 8; ++corner) {
                const float lx = (corner & 1) ? aabb[3] : aabb[0];
                const float ly = (corner & 2) ? aabb[4] : aabb[1];
                const float lz = (corner & 4) ? aabb[5] : aabb[2];
                const float wx = m[0] * lx + m[1] * ly + m[2] * lz + m[3];
                const float wy = m[4] * lx + m[5] * ly + m[6] * lz + m[7];
                const float wz = m[8] * lx + m[9] * ly + m[10] * lz + m[11];
                bmin[0] = std::min(bmin[0], wx); bmax[0] = std::max(bmax[0], wx);
                bmin[1] = std::min(bmin[1], wy); bmax[1] = std::max(bmax[1], wy);
                bmin[2] = std::min(bmin[2], wz); bmax[2] = std::max(bmax[2], wz);
                has_bounds = true;
            }
        }
        if (has_bounds) {
            const float dx = bmax[0] - bmin[0];
            const float dy = bmax[1] - bmin[1];
            const float dz = bmax[2] - bmin[2];
            const float diag = std::sqrt(dx * dx + dy * dy + dz * dz);
            guide_cell_size = std::clamp(diag * 0.035F, 0.08F, 2.5F);
        }
    }

    gpu::LaunchParams params{};
    params.traversable = ias_handle;
    params.output_rgba8 = postprocess_writes_rgba8 ? 0ULL : state->output_buf.ptr();
    params.accum_buffer = impl_->ws_accum_buf.ptr();
    params.albedo_buffer = run_denoiser ? impl_->ws_albedo_buf.ptr() : 0ULL;
    params.normal_buffer = run_denoiser ? impl_->ws_normal_buf.ptr() : 0ULL;
    params.diffuse_albedo_buffer = diff_albedo_buf.ptr();
    params.specular_albedo_buffer = spec_albedo_buf.ptr();
    params.normal_roughness_buffer = nrm_rough_buf.ptr();
    params.specular_hit_dist_buffer = hit_dist_buf.ptr();
    params.motion_vector_buffer = motion_vec_buf.ptr();
    params.object_id_buffer = object_id_buf.ptr();
    params.nrc_hash_table = (lowered.integrator.enable_nrc != 0U) ? impl_->nrc_hash_buf.ptr() : 0ULL;
    params.nrc_hash_size = (lowered.integrator.enable_nrc != 0U) ? kNrcHashSize : 0U;
    params.path_guide_cells = use_path_guiding ? impl_->ws_guide_buf.ptr() : 0ULL;
    params.path_guide_train_cells = use_path_guiding ? impl_->ws_guide_train_buf.ptr() : 0ULL;
    params.path_guide_size = use_path_guiding ? kGuideGridSize : 0U;
    params.path_guide_cell_size = guide_cell_size;
    params.path_guide_pass = 0U;
    params.path_guide_final_pass = 1U;
    params.sample_offset = 0U;
    params.width = render_w;
    params.height = render_h;
    params.spp = settings.spp > 0 ? settings.spp : scene.scene_settings.integrator.samples_per_pixel;
    params.frame_index = impl_->frame_index;
    auto environment = lowered.environment;
    internal::AsyncDeviceBuffer hdri_cdf_buffer;
    if (environment.hdri_enable_mis && !environment.atmo_enabled && lowered.volume_instances.empty() &&
        lowered.integrator.kind == gpu::GpuIntegratorKind::PathTracing && lowered.integrator.clamp_indirect == 0.0f &&
        lowered.integrator.clamp_direct == 0.0f && !lowered.integrator.enable_nrc) {
        std::vector<double> cdf;
        if (environment.kind == gpu::GpuEnvironmentKind::ConstantColor && environment.intensity > 0.0f &&
            std::max({environment.background_color[0] * environment.tint[0],
                      environment.background_color[1] * environment.tint[1],
                      environment.background_color[2] * environment.tint[2]}) > 0.0f) {
            // One cell spanning the whole sphere gives a uniform solid-angle PDF.
            environment.hdri_cdf_width = 1;
            environment.hdri_cdf_height = 1;
            cdf = {0.0, 1.0};
        } else if (environment.kind == gpu::GpuEnvironmentKind::HdriMap && environment.hdri_texture_index < lowered.textures.size() &&
                   environment.hdri_uv_offset[0] == 0.0f && environment.hdri_uv_offset[1] == 0.0f) {
            cdf = make_hdri_cdf(lowered.textures[environment.hdri_texture_index], environment);
        }
        if (!cdf.empty()) {
            hdri_cdf_buffer.allocate(cdf.size() * sizeof(double), stream);
            VORTEX_CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<void*>(hdri_cdf_buffer.ptr()), cdf.data(),
                                             cdf.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
            VORTEX_CUDA_CHECK(cudaStreamSynchronize(stream));
            environment.hdri_cdf = hdri_cdf_buffer.ptr();
        }
    }
    internal::AsyncDeviceBuffer emissive_tris_buf;
    internal::AsyncDeviceBuffer emissive_cdf_buf;
    if (!lowered.emissive_tris.empty()) {
        emissive_tris_buf.upload(lowered.emissive_tris, stream);
        emissive_cdf_buf.upload(lowered.emissive_cdf, stream);
    }
    internal::AsyncDeviceBuffer light_tree_nodes_buf;
    internal::AsyncDeviceBuffer light_tree_indices_buf;
    if (!lowered.light_tree_nodes.empty()) {
        light_tree_nodes_buf.upload(lowered.light_tree_nodes, stream);
        light_tree_indices_buf.upload(lowered.light_tree_indices, stream);
    }

    std::uint32_t openpbr_feature_mask = 0U;
    for (const auto& sh : lowered.openpbr_shaders) {
        const bool sheen_or_coat =
            sh.coat_weight > 0.0F || sh.fuzz_weight > 0.0F ||
            sh.coat_weight_tex.texture_index != 0xFFFFFFFFU ||
            sh.fuzz_weight_tex.texture_index != 0xFFFFFFFFU;
        const bool dispersion =
            (sh.transmission_dispersion_scale > 0.0F && sh.transmission_weight > 0.0F) ||
            sh.thin_film_weight > 0.0F ||
            sh.thin_film_weight_tex.texture_index != 0xFFFFFFFFU;
        const bool metallic =
            sh.base_metalness > 0.0F || sh.base_metalness_tex.texture_index != 0xFFFFFFFFU;
        // EnableTranslucency also gates the dielectric microfacet multiple-scattering
        // lobe, so keep it enabled unless the scene truly has no dielectric specular.
        const bool translucency =
            sh.subsurface_weight > 0.0F || sh.transmission_weight > 0.0F ||
            sh.diffuse_transmission_weight > 0.0F ||
            sh.transmission_weight_tex.texture_index != 0xFFFFFFFFU ||
            sh.diffuse_transmission_weight_tex.texture_index != 0xFFFFFFFFU;
        if (sheen_or_coat) openpbr_feature_mask |= 1U;
        if (dispersion) openpbr_feature_mask |= 2U;
        if (translucency) openpbr_feature_mask |= 4U;
        if (metallic) openpbr_feature_mask |= 8U;
    }
    params.scene = gpu::GpuScene{
        .meshes = impl_->ws_buf_meshes.ptr(),
        .mesh_count = static_cast<std::uint32_t>(gpu_meshes.size()),
        .slices = impl_->ws_buf_slices.ptr(),
        .slice_count = static_cast<std::uint32_t>(lowered.slices.size()),
        .instances = impl_->ws_buf_instances.ptr(),
        .instance_count = static_cast<std::uint32_t>(lowered.instances.size()),
        .art_profiles = impl_->ws_buf_profiles.ptr(),
        .art_profile_count = static_cast<std::uint32_t>(lowered.art_profiles.size()),
        .shader_headers = impl_->ws_buf_headers.ptr(),
        .shader_header_count = static_cast<std::uint32_t>(lowered.shader_headers.size()),
        .openpbr_shaders = impl_->ws_buf_openpbr.ptr(),
        .openpbr_shader_count = static_cast<std::uint32_t>(lowered.openpbr_shaders.size()),
        .openpbr_feature_mask = openpbr_feature_mask,
        .anime_shaders = impl_->ws_buf_anime.ptr(),
        .anime_shader_count = static_cast<std::uint32_t>(lowered.anime_shaders.size()),
        .masked_mix_shaders = impl_->ws_buf_mix.ptr(),
        .masked_mix_shader_count = static_cast<std::uint32_t>(lowered.masked_mix_shaders.size()),
        .textures = impl_->ws_buf_textures.ptr(),
        .texture_count = static_cast<std::uint32_t>(gpu_textures.size()),
        .lights = impl_->ws_buf_lights.ptr(),
        .light_count = static_cast<std::uint32_t>(lowered.lights.size()),
        .emissive_tris = emissive_tris_buf.ptr(),
        .emissive_cdf = emissive_cdf_buf.ptr(),
        .emissive_tri_count = static_cast<std::uint32_t>(lowered.emissive_tris.size()),
        .emissive_total_power = lowered.emissive_total_power,
        .light_tree_nodes = light_tree_nodes_buf.ptr(),
        .light_tree_indices = light_tree_indices_buf.ptr(),
        .light_tree_node_count = static_cast<std::uint32_t>(lowered.light_tree_nodes.size()),
        .volume_arts = impl_->ws_buf_volume_arts.ptr(),
        .volume_art_count = static_cast<std::uint32_t>(lowered.volume_arts.size()),
        .volume_instances = impl_->ws_buf_volume_instances.ptr(),
        .volume_instance_count = static_cast<std::uint32_t>(lowered.volume_instances.size()),
        .camera = lowered.camera,
        .prev_camera = prev_camera,
        .environment = environment,
        .integrator = lowered.integrator,
        .dlss = lowered.dlss,
        .ai_gen = lowered.ai_gen,
        .anti_aliasing = lowered.anti_aliasing,
    };

    // 5. Async OptiX ray-tracing launch (progressive 4-pass online Path Guiding when enabled)
    const std::uint32_t total_spp = std::max(params.spp, 1U);
    if (use_path_guiding && total_spp >= 16U) {
        const std::uint32_t p0 = std::max(4U, total_spp / 8U);
        const std::uint32_t p1 = std::max(4U, total_spp / 4U);
        const std::uint32_t p2 = std::max(4U, total_spp / 4U);
        const std::uint32_t p3 = (total_spp > p0 + p1 + p2) ? (total_spp - p0 - p1 - p2) : 0U;
        const std::uint32_t pass_spps[4] = {p0, p1, p2, p3};
        const std::uint64_t final_rgba8 = params.output_rgba8;
        std::uint32_t offset = 0U;
        for (std::uint32_t pass = 0U; pass < 4U; ++pass) {
            if (pass_spps[pass] == 0U) continue;
            const bool is_last = (offset + pass_spps[pass] >= total_spp);
            params.spp = pass_spps[pass];
            params.sample_offset = offset;
            params.path_guide_pass = pass;
            params.path_guide_final_pass = is_last ? 1U : 0U;
            params.output_rgba8 = is_last ? final_rgba8 : 0ULL;
            impl_->ws_params_buf.upload_one(params, stream);
            VORTEX_OPTIX_CHECK(optixLaunch(
                impl_->pipeline, cu_stream, impl_->ws_params_buf.ptr(), sizeof(params), &impl_->cached_sbt,
                render_w, render_h, 1));
            if (!is_last) {
                const std::size_t guide_bytes = static_cast<std::size_t>(kGuideGridSize) * sizeof(gpu::GpuPathGuideCell);
                VORTEX_CUDA_CHECK(cudaMemcpyAsync(
                    reinterpret_cast<void*>(impl_->ws_guide_buf.ptr()),
                    reinterpret_cast<const void*>(impl_->ws_guide_train_buf.ptr()),
                    guide_bytes, cudaMemcpyDeviceToDevice, stream));
            }
            offset += pass_spps[pass];
        }
    } else {
        impl_->ws_params_buf.upload_one(params, stream);
        VORTEX_OPTIX_CHECK(optixLaunch(
            impl_->pipeline, cu_stream, impl_->ws_params_buf.ptr(), sizeof(params), &impl_->cached_sbt,
            render_w, render_h, 1));
    }

    // 6. Optional async OptiX AI Denoiser + DLSS Reconstruction / Upscaling + CUDA tonemap pass
    float avg_luminance = 0.18F;
    if (run_denoiser) {
        const bool guide_albedo = use_optix_denoiser ? denoiser_cfg.guides.use_albedo : true;
        const bool guide_normal = use_optix_denoiser ? denoiser_cfg.guides.use_normal : true;
        const OptixDenoiserModelKind model_kind =
            (use_optix_denoiser && denoiser_cfg.optix.model_kind == OptixModelKind::Ldr)
                ? OPTIX_DENOISER_MODEL_KIND_LDR
                : OPTIX_DENOISER_MODEL_KIND_HDR;
        const bool need_den_setup =
            impl_->cached_denoiser == nullptr ||
            impl_->cached_den_w != render_w ||
            impl_->cached_den_h != render_h ||
            impl_->cached_den_model != model_kind ||
            impl_->cached_den_albedo != guide_albedo ||
            impl_->cached_den_normal != guide_normal;

        if (need_den_setup) {
            if (impl_->cached_denoiser != nullptr) {
                optixDenoiserDestroy(impl_->cached_denoiser);
                impl_->cached_denoiser = nullptr;
            }
            OptixDenoiserOptions den_opts{};
            den_opts.guideAlbedo = guide_albedo ? 1U : 0U;
            den_opts.guideNormal = guide_normal ? 1U : 0U;
            den_opts.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;

            VORTEX_OPTIX_CHECK(optixDenoiserCreate(impl_->context, model_kind, &den_opts, &impl_->cached_denoiser));

            OptixDenoiserSizes den_sizes{};
            VORTEX_OPTIX_CHECK(optixDenoiserComputeMemoryResources(impl_->cached_denoiser, render_w, render_h, &den_sizes));

            impl_->cached_den_state_buf.allocate(den_sizes.stateSizeInBytes, stream);
            const std::size_t scratch_bytes = std::max(
                den_sizes.withoutOverlapScratchSizeInBytes,
                den_sizes.withOverlapScratchSizeInBytes);
            impl_->cached_den_scratch_buf.allocate(scratch_bytes, stream);
            if (impl_->cached_den_intensity_buf.size() < sizeof(float)) {
                impl_->cached_den_intensity_buf.allocate(sizeof(float), stream);
            }

            VORTEX_OPTIX_CHECK(optixDenoiserSetup(
                impl_->cached_denoiser, cu_stream, render_w, render_h,
                impl_->cached_den_state_buf.ptr(), impl_->cached_den_state_buf.size(),
                impl_->cached_den_scratch_buf.ptr(), impl_->cached_den_scratch_buf.size()));

            impl_->cached_den_w = render_w;
            impl_->cached_den_h = render_h;
            impl_->cached_den_model = model_kind;
            impl_->cached_den_albedo = guide_albedo;
            impl_->cached_den_normal = guide_normal;
        }

        if (impl_->ws_denoised_buf.size() < accum_bytes) {
            impl_->ws_denoised_buf.allocate(accum_bytes, stream);
        }

        auto make_image2d = [&](CUdeviceptr ptr) {
            OptixImage2D img{};
            img.data = ptr;
            img.width = render_w;
            img.height = render_h;
            img.rowStrideInBytes = render_w * static_cast<unsigned int>(sizeof(float4));
            img.pixelStrideInBytes = static_cast<unsigned int>(sizeof(float4));
            img.format = OPTIX_PIXEL_FORMAT_FLOAT4;
            return img;
        };

        const OptixImage2D beauty_img = make_image2d(impl_->ws_accum_buf.ptr());
        const OptixImage2D albedo_img = make_image2d(impl_->ws_albedo_buf.ptr());
        const OptixImage2D normal_img = make_image2d(impl_->ws_normal_buf.ptr());
        const OptixImage2D output_img = make_image2d(impl_->ws_denoised_buf.ptr());

        VORTEX_OPTIX_CHECK(optixDenoiserComputeIntensity(
            impl_->cached_denoiser, cu_stream, &beauty_img, impl_->cached_den_intensity_buf.ptr(),
            impl_->cached_den_scratch_buf.ptr(), impl_->cached_den_scratch_buf.size()));

        OptixDenoiserGuideLayer guide_layer{};
        if (guide_albedo) {
            guide_layer.albedo = albedo_img;
        }
        if (guide_normal) {
            guide_layer.normal = normal_img;
        }

        OptixDenoiserLayer layer{};
        layer.input = beauty_img;
        layer.output = output_img;

        OptixDenoiserParams den_params{};
        den_params.hdrIntensity = impl_->cached_den_intensity_buf.ptr();
        den_params.blendFactor = use_optix_denoiser
            ? (1.0F - std::clamp(denoiser_cfg.blend_factor, 0.0F, 1.0F))
            : 0.0F;

        VORTEX_OPTIX_CHECK(optixDenoiserInvoke(
            impl_->cached_denoiser, cu_stream, &den_params,
            impl_->cached_den_state_buf.ptr(), impl_->cached_den_state_buf.size(),
            &guide_layer, &layer, 1, 0, 0,
            impl_->cached_den_scratch_buf.ptr(), impl_->cached_den_scratch_buf.size()));
    }

    if (use_dlss) {
        const auto* hdr_src = reinterpret_cast<const float4*>(
            run_denoiser ? impl_->ws_denoised_buf.ptr() : impl_->ws_accum_buf.ptr());
        internal::AsyncDeviceBuffer display_hdr_buf(display_pixel_count * sizeof(float4), stream);

        if (reset_history || impl_->prev_history_hdr.size() != display_pixel_count * sizeof(float4)) {
            impl_->prev_history_hdr.allocate(display_pixel_count * sizeof(float4), stream);
        }

        internal::AsyncDeviceBuffer bypass_ids_buf;
        if (!dlss_cfg.guided_neural_3d.bypass_object_ids.empty()) {
            bypass_ids_buf.upload(dlss_cfg.guided_neural_3d.bypass_object_ids, stream);
        }

        vortex::device::DlssPostParams dlss_post{};
        dlss_post.render_width = render_w;
        dlss_post.render_height = render_h;
        dlss_post.display_width = display_w;
        dlss_post.display_height = display_h;
        dlss_post.mode = lowered.dlss.mode;
        dlss_post.model_preset = lowered.dlss.model_preset;
        dlss_post.auto_exposure = lowered.dlss.auto_exposure;
        dlss_post.pre_exposure = lowered.dlss.pre_exposure;
        dlss_post.avg_luminance = avg_luminance;
        dlss_post.neural_strength = lowered.dlss.neural_strength;
        dlss_post.lock_geometry_edges = lowered.dlss.lock_geometry_edges;
        dlss_post.feed_material_buffers = lowered.dlss.feed_material_buffers;
        dlss_post.temporal_consistency = lowered.dlss.temporal_consistency;
        dlss_post.precision = lowered.dlss.precision;
        dlss_post.has_history = reset_history ? 0U : 1U;
        dlss_post.jitter_x = lowered.dlss.jitter_x;
        dlss_post.jitter_y = lowered.dlss.jitter_y;
        dlss_post.motion_vector_scale_x = lowered.dlss.motion_vector_scale[0];
        dlss_post.motion_vector_scale_y = lowered.dlss.motion_vector_scale[1];
        dlss_post.dlss5_style = lowered.dlss.dlss5_style;
        dlss_post.structure_intensity = lowered.dlss.structure_intensity;
        dlss_post.tone_intensity = lowered.dlss.tone_intensity;
        dlss_post.skin_intensity = lowered.dlss.skin_intensity;
        dlss_post.automask_weight = lowered.dlss.automask_weight;
        dlss_post.noise_injection_strength = lowered.dlss.noise_injection_strength;
        dlss_post.artistic_intent_lock = lowered.dlss.artistic_intent_lock;
        dlss_post.contact_shadow_boost = lowered.dlss.contact_shadow_boost;
        dlss_post.micro_detail_synthesis = lowered.dlss.micro_detail_synthesis;
        dlss_post.enable_semantic_ai_mask = lowered.dlss.enable_semantic_ai_mask;
        dlss_post.use_object_id_semantics = lowered.dlss.use_object_id_semantics;
        dlss_post.semantic_preservation = lowered.dlss.semantic_preservation;
        dlss_post.frame_index = impl_->frame_index;
        if (lowered.dlss.engine_mask_texture_index < gpu_textures.size()) {
            dlss_post.engine_mask_tex = gpu_textures[lowered.dlss.engine_mask_texture_index].cuda_texture_object;
        }
        dlss_post.bypass_object_ids = reinterpret_cast<const std::uint32_t*>(bypass_ids_buf.ptr());
        dlss_post.bypass_object_count = static_cast<std::uint32_t>(dlss_cfg.guided_neural_3d.bypass_object_ids.size());

        vortex::device::launch_dlss_reconstruct_hdr(
            hdr_src,
            reset_history ? nullptr : reinterpret_cast<const float4*>(impl_->prev_history_hdr.ptr()),
            reinterpret_cast<const float4*>(diff_albedo_buf.ptr()),
            reinterpret_cast<const float4*>(spec_albedo_buf.ptr()),
            reinterpret_cast<const float4*>(nrm_rough_buf.ptr()),
            reinterpret_cast<const float*>(hit_dist_buf.ptr()),
            reinterpret_cast<const float2*>(motion_vec_buf.ptr()),
            reinterpret_cast<const std::uint32_t*>(object_id_buf.ptr()),
            reinterpret_cast<float4*>(display_hdr_buf.ptr()),
            dlss_post,
            stream);
        VORTEX_CUDA_CHECK(cudaGetLastError());

        // Optional Multi-Frame Generation (MFG) intermediate frame synthesis
        internal::AsyncDeviceBuffer mfg_hdr_buf;
        CUdeviceptr final_hdr_ptr = display_hdr_buf.ptr();
        const bool use_mfg =
            (dlss_cfg.mode == DlssMode::MultiFrameGen || dlss_cfg.frame_gen.mode != MultiFrameGenMode::Off) &&
            dlss_cfg.frame_gen.frame_sub_index > 0U && !reset_history;
        if (use_mfg) {
            std::uint32_t mult = 2U;
            switch (dlss_cfg.frame_gen.mode) {
            case MultiFrameGenMode::X2: mult = 2U; break;
            case MultiFrameGenMode::X3: mult = 3U; break;
            case MultiFrameGenMode::X4: mult = 4U; break;
            case MultiFrameGenMode::X6: mult = 6U; break;
            case MultiFrameGenMode::Dynamic: mult = std::clamp(dlss_cfg.frame_gen.target_fps / 30U, 2U, 6U); break;
            default: mult = 2U; break;
            }
            const float interp_t = std::clamp(
                static_cast<float>(dlss_cfg.frame_gen.frame_sub_index) / static_cast<float>(mult),
                0.05F, 0.95F);
            mfg_hdr_buf.allocate(display_pixel_count * sizeof(float4), stream);
            vortex::device::launch_dlss_mfg_interpolate_hdr(
                reinterpret_cast<const float4*>(impl_->prev_history_hdr.ptr()),
                reinterpret_cast<const float4*>(display_hdr_buf.ptr()),
                reinterpret_cast<const float2*>(motion_vec_buf.ptr()),
                render_w, render_h, display_w, display_h,
                interp_t,
                dlss_cfg.frame_gen.enable_optical_flow,
                reinterpret_cast<float4*>(mfg_hdr_buf.ptr()),
                stream);
            VORTEX_CUDA_CHECK(cudaGetLastError());
            final_hdr_ptr = mfg_hdr_buf.ptr();
        }

        // Always store the native/upscaled display_hdr_buf into prev_history_hdr (not the interpolated frame)
        VORTEX_CUDA_CHECK(cudaMemcpyAsync(
            reinterpret_cast<void*>(impl_->prev_history_hdr.ptr()),
            reinterpret_cast<const void*>(display_hdr_buf.ptr()),
            display_pixel_count * sizeof(float4),
            cudaMemcpyDeviceToDevice,
            stream));

        impl_->prev_camera = lowered.camera;
        impl_->prev_display_width = display_w;
        impl_->prev_display_height = display_h;
        impl_->prev_render_width = render_w;
        impl_->prev_render_height = render_h;
        impl_->prev_scene_hash = scene_hash;
        impl_->has_prev_frame = true;
        impl_->frame_index += 1U;

        internal::AsyncDeviceBuffer ai_gen_hdr_buf;
        if (use_ai_gen) {
            ai_gen_hdr_buf.allocate(display_pixel_count * sizeof(float4), stream);
            vortex::device::AiGenPostParams ai_post{};
            ai_post.render_width = render_w;
            ai_post.render_height = render_h;
            ai_post.display_width = display_w;
            ai_post.display_height = display_h;
            ai_post.mode = lowered.ai_gen.mode;
            ai_post.denoise_strength = lowered.ai_gen.denoise_strength;
            ai_post.guidance_scale = lowered.ai_gen.guidance_scale;
            ai_post.depth_control_weight = lowered.ai_gen.depth_control_weight;
            ai_post.normal_control_weight = lowered.ai_gen.normal_control_weight;
            ai_post.albedo_control_weight = lowered.ai_gen.albedo_control_weight;
            ai_post.style_tint_r = lowered.ai_gen.style_tint[0];
            ai_post.style_tint_g = lowered.ai_gen.style_tint[1];
            ai_post.style_tint_b = lowered.ai_gen.style_tint[2];
            ai_post.style_contrast = lowered.ai_gen.style_contrast;
            ai_post.seed = lowered.ai_gen.seed;

            vortex::device::launch_ai_gen_postprocess_hdr(
                reinterpret_cast<const float4*>(final_hdr_ptr),
                reinterpret_cast<const float4*>(diff_albedo_buf.ptr()),
                reinterpret_cast<const float4*>(nrm_rough_buf.ptr()),
                reinterpret_cast<const float*>(hit_dist_buf.ptr()),
                reinterpret_cast<float4*>(ai_gen_hdr_buf.ptr()),
                ai_post,
                stream);
            VORTEX_CUDA_CHECK(cudaGetLastError());
            final_hdr_ptr = ai_gen_hdr_buf.ptr();
        }

        vortex::device::launch_tonemap_rgba8(
            reinterpret_cast<const float4*>(final_hdr_ptr),
            reinterpret_cast<std::uint32_t*>(state->output_buf.ptr()),
            display_w, display_h, stream,
            dlss_cfg.controls.show_debug_watermark,
            lowered.dlss.mode,
            render_w, render_h);
        VORTEX_CUDA_CHECK(cudaGetLastError());
    } else if (use_ai_gen) {
        const auto* hdr_src = reinterpret_cast<const float4*>(
            run_denoiser ? impl_->ws_denoised_buf.ptr() : impl_->ws_accum_buf.ptr());
        internal::AsyncDeviceBuffer ai_gen_hdr_buf(display_pixel_count * sizeof(float4), stream);
        vortex::device::AiGenPostParams ai_post{};
        ai_post.render_width = render_w;
        ai_post.render_height = render_h;
        ai_post.display_width = display_w;
        ai_post.display_height = display_h;
        ai_post.mode = lowered.ai_gen.mode;
        ai_post.denoise_strength = lowered.ai_gen.denoise_strength;
        ai_post.guidance_scale = lowered.ai_gen.guidance_scale;
        ai_post.depth_control_weight = lowered.ai_gen.depth_control_weight;
        ai_post.normal_control_weight = lowered.ai_gen.normal_control_weight;
        ai_post.albedo_control_weight = lowered.ai_gen.albedo_control_weight;
        ai_post.style_tint_r = lowered.ai_gen.style_tint[0];
        ai_post.style_tint_g = lowered.ai_gen.style_tint[1];
        ai_post.style_tint_b = lowered.ai_gen.style_tint[2];
        ai_post.style_contrast = lowered.ai_gen.style_contrast;
        ai_post.seed = lowered.ai_gen.seed;

        vortex::device::launch_ai_gen_postprocess_hdr(
            hdr_src,
            reinterpret_cast<const float4*>(diff_albedo_buf.ptr()),
            reinterpret_cast<const float4*>(nrm_rough_buf.ptr()),
            reinterpret_cast<const float*>(hit_dist_buf.ptr()),
            reinterpret_cast<float4*>(ai_gen_hdr_buf.ptr()),
            ai_post,
            stream);
        VORTEX_CUDA_CHECK(cudaGetLastError());

        vortex::device::launch_tonemap_rgba8(
            reinterpret_cast<const float4*>(ai_gen_hdr_buf.ptr()),
            reinterpret_cast<std::uint32_t*>(state->output_buf.ptr()),
            display_w, display_h, stream);
        VORTEX_CUDA_CHECK(cudaGetLastError());
    } else if (run_denoiser) {
        vortex::device::launch_tonemap_rgba8(
            reinterpret_cast<const float4*>(impl_->ws_denoised_buf.ptr()),
            reinterpret_cast<std::uint32_t*>(state->output_buf.ptr()),
            display_w, display_h, stream);
        VORTEX_CUDA_CHECK(cudaGetLastError());
    }

    // 7. Populate GPU image handle (internal device_ptr or imported external VkImage memory)
    state->image = GpuImageHandle{
        .device_ptr = state->output_buf.ptr(),
        .cuda_mipmapped_array = 0ULL,
        .size_bytes = state->output_buf.size(),
        .width = settings.width,
        .height = settings.height,
        .row_pitch_bytes = settings.width * static_cast<std::uint32_t>(sizeof(std::uint32_t)),
        .format = PixelFormat::RGBA8_UNorm,
        .memory_fd = -1,
    };

    if (settings.external_target.has_value()) {
        const auto& ext = *settings.external_target;
        cudaExternalMemoryHandleDesc mem_desc{};
        mem_desc.type = cudaExternalMemoryHandleTypeOpaqueFd;
        mem_desc.handle.fd = ext.memory_fd;
        mem_desc.size = ext.allocation_size;
        VORTEX_CUDA_CHECK(cudaImportExternalMemory(&state->imported_ext_memory, &mem_desc));

        cudaExternalMemoryMipmappedArrayDesc mip_desc{};
        mip_desc.offset = ext.offset;
        mip_desc.formatDesc = cudaCreateChannelDesc<uchar4>();
        mip_desc.extent = make_cudaExtent(ext.width, ext.height, 0);
        mip_desc.numLevels = 1;
        VORTEX_CUDA_CHECK(cudaExternalMemoryGetMappedMipmappedArray(
            &state->mapped_mip_array, state->imported_ext_memory, &mip_desc));

        cudaArray_t level0 = nullptr;
        VORTEX_CUDA_CHECK(cudaGetMipmappedArrayLevel(&level0, state->mapped_mip_array, 0));
        const std::size_t pitch = static_cast<std::size_t>(settings.width) * sizeof(std::uint32_t);
        VORTEX_CUDA_CHECK(cudaMemcpy2DToArrayAsync(
            level0, 0, 0, reinterpret_cast<const void*>(state->output_buf.ptr()),
            pitch, pitch, settings.height, cudaMemcpyDeviceToDevice, stream));

        state->image.cuda_mipmapped_array = reinterpret_cast<std::uint64_t>(state->mapped_mip_array);
        state->image.width = ext.width;
        state->image.height = ext.height;
        state->image.format = ext.format;
        state->image.memory_fd = ext.memory_fd;
    }

    // 8. Signal caller-provided semaphores + record completion event (non-blocking)
    for (const auto& sem : sync.signal_semaphores) {
        std::visit([&](const auto& s) {
            using T = std::decay_t<decltype(s)>;
            if constexpr (std::is_same_v<T, CudaEventSemaphore>) {
                if (s.cuda_event != nullptr) {
                    VORTEX_CUDA_CHECK(cudaEventRecord(static_cast<cudaEvent_t>(s.cuda_event), stream));
                }
            } else if constexpr (std::is_same_v<T, VulkanExternalSemaphore>) {
                if (s.fd >= 0) {
                    cudaExternalSemaphore_t ext = import_external_semaphore(s.fd, s.is_timeline);
                    state->imported_semaphores.push_back(ext);
                    cudaExternalSemaphoreSignalParams sig_params{};
                    if (s.is_timeline) {
                        sig_params.params.fence.value = s.timeline_value;
                    }
                    VORTEX_CUDA_CHECK(cudaSignalExternalSemaphoresAsync(&ext, &sig_params, 1, stream));
                }
            } else if constexpr (std::is_same_v<T, SyncFdSemaphore>) {
                if (s.sync_fd >= 0) {
                    cudaExternalSemaphore_t ext = import_external_semaphore(s.sync_fd, false);
                    state->imported_semaphores.push_back(ext);
                    cudaExternalSemaphoreSignalParams sig_params{};
                    VORTEX_CUDA_CHECK(cudaSignalExternalSemaphoresAsync(&ext, &sig_params, 1, stream));
                }
            }
        }, sem);
    }

    VORTEX_CUDA_CHECK(cudaEventRecord(state->completion_event, stream));

    // Note: EpochGC runs after recording stream work; linear buffers use cudaFreeAsync
    // on `stream` so they remain valid for all queued work.
    impl_->resource_pool->collect_garbage();

    RenderReceipt receipt;
    receipt.state_ = std::move(state);
    return receipt;
}

} // namespace vortex
