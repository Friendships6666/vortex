#include <cuda.h>
#include <cuda_runtime.h>

#include <optix.h>
#include <optix_function_table_definition.h>
#include <optix_stubs.h>

#include <vortex/triangle_launch.hpp>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void cuda_check(const cudaError_t error, const char* expression) {
    if (error != cudaSuccess) throw std::runtime_error(std::string(expression) + ": " + cudaGetErrorString(error));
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

#define CUDA_CHECK(expression) cuda_check((expression), #expression)
#define DRIVER_CHECK(expression) driver_check((expression), #expression)
#define OPTIX_CHECK(expression) optix_check((expression), #expression)

void optix_log(unsigned int level, const char* tag, const char* message, void*) {
    std::cerr << "[OptiX " << level << "] " << tag << ": " << message << '\n';
}

std::string read_file(const char* path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error(std::string("unable to read PTX: ") + path);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

CUdeviceptr device_alloc(const std::size_t size) {
    void* pointer = nullptr;
    CUDA_CHECK(cudaMalloc(&pointer, size));
    return reinterpret_cast<CUdeviceptr>(pointer);
}

void device_free(const CUdeviceptr pointer) {
    if (pointer != 0) CUDA_CHECK(cudaFree(reinterpret_cast<void*>(pointer)));
}

template <typename T>
struct alignas(OPTIX_SBT_RECORD_ALIGNMENT) SbtRecord {
    char header[OPTIX_SBT_RECORD_HEADER_SIZE];
    T data{};
};

struct EmptyRecord {};

} // namespace

int main(int argc, char** argv) {
    const char* output_path = argc > 1 ? argv[1] : "vortex_triangle.png";
    const char* ir_path = argc > 2 ? argv[2] : VORTEX_TRIANGLE_IR_PATH;

    try {
        constexpr unsigned int width = 512;
        constexpr unsigned int height = 512;

        CUDA_CHECK(cudaFree(nullptr));
        CUcontext current_context = nullptr;
        DRIVER_CHECK(cuCtxGetCurrent(&current_context));
        if (current_context == nullptr) throw std::runtime_error("CUDA current context was not created");

        OPTIX_CHECK(optixInit());
        OptixDeviceContextOptions context_options{};
        context_options.logCallbackFunction = optix_log;
        context_options.logCallbackLevel = 3;
        OptixDeviceContext context = nullptr;
        OPTIX_CHECK(optixDeviceContextCreate(current_context, &context_options, &context));

        const std::string optix_ir = read_file(ir_path);
        OptixModuleCompileOptions module_options{};
        module_options.maxRegisterCount = OPTIX_COMPILE_DEFAULT_MAX_REGISTER_COUNT;
        module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_DEFAULT;
        module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_MINIMAL;

        OptixPipelineCompileOptions pipeline_options{};
        pipeline_options.usesMotionBlur = 0;
        pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
        pipeline_options.numPayloadValues = 3;
        pipeline_options.numAttributeValues = 2;
        pipeline_options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
        pipeline_options.pipelineLaunchParamsVariableName = "params";
        pipeline_options.pipelineLaunchParamsSizeInBytes = sizeof(vortex::device::LaunchParams);

        char log[8192];
        size_t log_size = sizeof(log);
        OptixModule module = nullptr;
        OPTIX_CHECK(optixModuleCreate(
            context, &module_options, &pipeline_options,
            optix_ir.data(), optix_ir.size(), log, &log_size, &module));

        OptixProgramGroupOptions program_options{};
        OptixProgramGroupDesc raygen_desc{};
        raygen_desc.kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
        raygen_desc.raygen.module = module;
        raygen_desc.raygen.entryFunctionName = "__raygen__rg";
        OptixProgramGroup raygen = nullptr;
        log_size = sizeof(log);
        OPTIX_CHECK(optixProgramGroupCreate(context, &raygen_desc, 1, &program_options, log, &log_size, &raygen));

        OptixProgramGroupDesc miss_desc{};
        miss_desc.kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
        miss_desc.miss.module = module;
        miss_desc.miss.entryFunctionName = "__miss__ms";
        OptixProgramGroup miss = nullptr;
        log_size = sizeof(log);
        OPTIX_CHECK(optixProgramGroupCreate(context, &miss_desc, 1, &program_options, log, &log_size, &miss));

        OptixProgramGroupDesc hit_desc{};
        hit_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
        hit_desc.hitgroup.moduleCH = module;
        hit_desc.hitgroup.entryFunctionNameCH = "__closesthit__ch";
        OptixProgramGroup hit = nullptr;
        log_size = sizeof(log);
        OPTIX_CHECK(optixProgramGroupCreate(context, &hit_desc, 1, &program_options, log, &log_size, &hit));

        const OptixProgramGroup groups[] = {raygen, miss, hit};
        OptixPipelineLinkOptions link_options{};
        link_options.maxTraceDepth = 1;
        OptixPipeline pipeline = nullptr;
        log_size = sizeof(log);
        OPTIX_CHECK(optixPipelineCreate(context, &pipeline_options, &link_options, groups, 3, log, &log_size, &pipeline));
        OPTIX_CHECK(optixPipelineSetStackSizeFromCallDepths(pipeline, 1, 0, 0, 0, 1));

        const float3 vertices[] = {
            make_float3(-0.9F, -0.75F, 0.0F),
            make_float3(0.9F, -0.75F, 0.0F),
            make_float3(0.0F, 0.9F, 0.0F),
        };
        const CUdeviceptr vertex_buffer = device_alloc(sizeof(vertices));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(vertex_buffer), vertices, sizeof(vertices), cudaMemcpyHostToDevice));
        const CUdeviceptr vertex_buffers[] = {vertex_buffer};
        unsigned int flags[] = {OPTIX_GEOMETRY_FLAG_NONE};

        OptixBuildInput triangle_input{};
        triangle_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
        triangle_input.triangleArray.vertexBuffers = vertex_buffers;
        triangle_input.triangleArray.numVertices = 3;
        triangle_input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
        triangle_input.triangleArray.vertexStrideInBytes = sizeof(float3);
        triangle_input.triangleArray.indexBuffer = 0;
        triangle_input.triangleArray.numIndexTriplets = 0;
        triangle_input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_NONE;
        triangle_input.triangleArray.flags = flags;
        triangle_input.triangleArray.numSbtRecords = 1;

        OptixAccelBuildOptions accel_options{};
        accel_options.buildFlags = OPTIX_BUILD_FLAG_NONE;
        accel_options.operation = OPTIX_BUILD_OPERATION_BUILD;
        accel_options.motionOptions.numKeys = 1;
        OptixAccelBufferSizes accel_sizes{};
        OPTIX_CHECK(optixAccelComputeMemoryUsage(context, &accel_options, &triangle_input, 1, &accel_sizes));
        const CUdeviceptr temp_buffer = device_alloc(accel_sizes.tempSizeInBytes);
        const CUdeviceptr gas_buffer = device_alloc(accel_sizes.outputSizeInBytes);
        OptixTraversableHandle gas = 0;
        OPTIX_CHECK(optixAccelBuild(
            context, 0, &accel_options, &triangle_input, 1,
            temp_buffer, accel_sizes.tempSizeInBytes,
            gas_buffer, accel_sizes.outputSizeInBytes,
            &gas, nullptr, 0));
        CUDA_CHECK(cudaDeviceSynchronize());

        SbtRecord<EmptyRecord> raygen_record{};
        SbtRecord<EmptyRecord> miss_record{};
        SbtRecord<EmptyRecord> hit_record{};
        OPTIX_CHECK(optixSbtRecordPackHeader(raygen, &raygen_record));
        OPTIX_CHECK(optixSbtRecordPackHeader(miss, &miss_record));
        OPTIX_CHECK(optixSbtRecordPackHeader(hit, &hit_record));
        const CUdeviceptr raygen_buffer = device_alloc(sizeof(raygen_record));
        const CUdeviceptr miss_buffer = device_alloc(sizeof(miss_record));
        const CUdeviceptr hit_buffer = device_alloc(sizeof(hit_record));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(raygen_buffer), &raygen_record, sizeof(raygen_record), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(miss_buffer), &miss_record, sizeof(miss_record), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(hit_buffer), &hit_record, sizeof(hit_record), cudaMemcpyHostToDevice));

        OptixShaderBindingTable sbt{};
        sbt.raygenRecord = raygen_buffer;
        sbt.missRecordBase = miss_buffer;
        sbt.missRecordStrideInBytes = sizeof(miss_record);
        sbt.missRecordCount = 1;
        sbt.hitgroupRecordBase = hit_buffer;
        sbt.hitgroupRecordStrideInBytes = sizeof(hit_record);
        sbt.hitgroupRecordCount = 1;

        const CUdeviceptr output_buffer = device_alloc(static_cast<std::size_t>(width) * height * sizeof(std::uint32_t));
        vortex::device::LaunchParams params{
            .traversable = gas,
            .output = output_buffer,
            .width = width,
            .height = height,
            .base_color = {0.82F, 0.28F, 0.08F},
            .roughness = 0.45F,
        };
        const CUdeviceptr params_buffer = device_alloc(sizeof(params));
        CUDA_CHECK(cudaMemcpy(reinterpret_cast<void*>(params_buffer), &params, sizeof(params), cudaMemcpyHostToDevice));

        OPTIX_CHECK(optixLaunch(pipeline, 0, params_buffer, sizeof(params), &sbt, width, height, 1));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<std::uint32_t> pixels(static_cast<std::size_t>(width) * height);
        CUDA_CHECK(cudaMemcpy(pixels.data(), reinterpret_cast<void*>(output_buffer), pixels.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost));
        if (stbi_write_png(output_path, width, height, 4, pixels.data(), width * static_cast<int>(sizeof(std::uint32_t))) == 0) {
            throw std::runtime_error(std::string("unable to write PNG: ") + output_path);
        }

        device_free(params_buffer);
        device_free(output_buffer);
        device_free(hit_buffer);
        device_free(miss_buffer);
        device_free(raygen_buffer);
        device_free(gas_buffer);
        device_free(temp_buffer);
        device_free(vertex_buffer);
        OPTIX_CHECK(optixPipelineDestroy(pipeline));
        OPTIX_CHECK(optixProgramGroupDestroy(hit));
        OPTIX_CHECK(optixProgramGroupDestroy(miss));
        OPTIX_CHECK(optixProgramGroupDestroy(raygen));
        OPTIX_CHECK(optixModuleDestroy(module));
        OPTIX_CHECK(optixDeviceContextDestroy(context));
        std::cout << "wrote " << output_path << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "vortex_render: " << error.what() << '\n';
        return 1;
    }
}
