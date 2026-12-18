cmake_minimum_required(VERSION 3.28)
project(Vortex LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 23)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)
set(VORTEX_CUDA_ARCHITECTURES "120" CACHE STRING "CUDA architectures for Vortex")
set(CMAKE_CUDA_ARCHITECTURES ${VORTEX_CUDA_ARCHITECTURES})

find_package(CUDAToolkit REQUIRED)

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/optix-dev/include/optix.h")
    set(VORTEX_OPTIX_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/third_party/optix-dev/include CACHE PATH "OptiX include directory")
else()
    set(VORTEX_OPTIX_INCLUDE_DIR ${CMAKE_SOURCE_DIR}/third_party/optix-dev/include CACHE PATH "OptiX include directory")
endif()
set(VORTEX_RENDER_IR ${CMAKE_CURRENT_BINARY_DIR}/vortex_render.optixir)

find_path(VORTEX_NANOVDB_INCLUDE_DIR nanovdb/NanoVDB.h HINTS /usr/include /usr/local/include)
set(VORTEX_NANOVDB_OPTIX_FLAGS "")
if(VORTEX_NANOVDB_INCLUDE_DIR)
    message(STATUS "Vortex: found NanoVDB at ${VORTEX_NANOVDB_INCLUDE_DIR}")
    set(VORTEX_NANOVDB_OPTIX_FLAGS -DVORTEX_HAS_NANOVDB=1 -I${VORTEX_NANOVDB_INCLUDE_DIR})
endif()

add_custom_command(
    OUTPUT ${VORTEX_RENDER_IR}
    COMMAND ${CMAKE_CUDA_COMPILER}
        --optix-ir --std=c++23 -arch=sm_${VORTEX_CUDA_ARCHITECTURES}
        --expt-relaxed-constexpr
        --use_fast_math
        -O3
        $<$<NOT:$<CONFIG:Debug>>:-DNDEBUG>
        ${VORTEX_NANOVDB_OPTIX_FLAGS}
        -I${VORTEX_OPTIX_INCLUDE_DIR}
        -I${CMAKE_CURRENT_SOURCE_DIR}/include
        -I${CMAKE_CURRENT_SOURCE_DIR}/third_party/openpbr-bsdf
        -I${CMAKE_CURRENT_SOURCE_DIR}/device
        -o ${VORTEX_RENDER_IR}
        ${CMAKE_CURRENT_SOURCE_DIR}/device/render.cu
    DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/device/render.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/device/samplers.cuh
        ${CMAKE_CURRENT_SOURCE_DIR}/device/path_guiding.cuh
        ${CMAKE_CURRENT_SOURCE_DIR}/device/shader_eval.cuh
        ${CMAKE_CURRENT_SOURCE_DIR}/device/surface_closure.cuh
        ${CMAKE_CURRENT_SOURCE_DIR}/device/light_sampling.cuh
        ${CMAKE_CURRENT_SOURCE_DIR}/device/volume.cuh
        ${CMAKE_CURRENT_SOURCE_DIR}/device/volume_field.cuh
        ${CMAKE_CURRENT_SOURCE_DIR}/device/volume_transport.cuh
        ${CMAKE_CURRENT_SOURCE_DIR}/device/openpbr_adapter.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/device/openpbr_vec_cuda.hpp
        ${CMAKE_CURRENT_SOURCE_DIR}/include/vortex/gpu_scene.hpp
    VERBATIM
)
add_custom_target(vortex_render_ir DEPENDS ${VORTEX_RENDER_IR})

# GPU-only analytic regression test for the device volume transport math.
add_executable(vortex_volume_transport_gpu_test tests/volume_transport_gpu_test.cu)
target_include_directories(vortex_volume_transport_gpu_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/device
)
target_compile_options(vortex_volume_transport_gpu_test PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-O2>
)
add_test(NAME vortex_volume_transport_gpu COMMAND vortex_volume_transport_gpu_test)

option(VORTEX_BUILD_TESTS "Build smoke tests" ON)

add_library(vortex_core STATIC
    src/renderer.cpp
    src/scene_lowering.cpp
    src/gltf_loader.cpp
    third_party/mikktspace/mikktspace.c
)
target_sources(vortex_core
    PUBLIC
        FILE_SET CXX_MODULES
        BASE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/modules
        FILES ${CMAKE_CURRENT_SOURCE_DIR}/modules/vortex.cppm
)
target_include_directories(vortex_core PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/cgltf
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/mikktspace
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
)
target_compile_features(vortex_core PUBLIC cxx_std_23)
target_compile_options(vortex_core PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)

find_path(VORTEX_WEBP_INCLUDE_DIR webp/decode.h)
find_library(VORTEX_WEBP_LIBRARY webp)
if (VORTEX_WEBP_INCLUDE_DIR AND VORTEX_WEBP_LIBRARY)
    target_include_directories(vortex_core PRIVATE ${VORTEX_WEBP_INCLUDE_DIR})
    target_compile_definitions(vortex_core PRIVATE VORTEX_HAS_WEBP=1)
    target_link_libraries(vortex_core PRIVATE ${VORTEX_WEBP_LIBRARY})
endif()

add_library(vortex::core ALIAS vortex_core)

add_library(vortex_optix STATIC
    src/optix_renderer.cpp
    src/gpu_resource_pool.cpp
    device/postprocess.cu
    device/volume_preprocess.cu
)
add_dependencies(vortex_optix vortex_render_ir)
target_include_directories(vortex_optix PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${VORTEX_OPTIX_INCLUDE_DIR}
)
target_compile_definitions(vortex_optix PRIVATE
    VORTEX_RENDER_IR_PATH=\"${VORTEX_RENDER_IR}\"
)
target_compile_options(vortex_optix PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3>
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
)
target_link_libraries(vortex_optix
    PUBLIC
        vortex::core
    PRIVATE
        CUDA::cudart_static
        CUDA::cuda_driver
        ${CMAKE_DL_LIBS}
)

add_library(vortex::vortex ALIAS vortex_optix)

# Downstream user executable: imports ONLY `import vortex;` with ZERO NVIDIA SDK headers
add_executable(vortex_openpbr tests/openpbr_demo.cpp)
target_include_directories(vortex_openpbr PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
)
target_link_libraries(vortex_openpbr PRIVATE vortex::vortex)
target_compile_options(vortex_openpbr PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)

add_executable(vortex_real_textures tests/real_textures_test.cpp)
target_include_directories(vortex_real_textures PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
)
target_link_libraries(vortex_real_textures PRIVATE vortex::vortex)
target_compile_options(vortex_real_textures PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)

if(VORTEX_BUILD_TESTS)
    enable_testing()

    add_executable(vortex_smoke tests/smoke.cpp)
    target_include_directories(vortex_smoke PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
    )
    target_link_libraries(vortex_smoke PRIVATE vortex::core)
    target_compile_options(vortex_smoke PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)
    add_test(NAME vortex_smoke COMMAND vortex_smoke)

    add_executable(vortex_pool_gc tests/pool_gc_test.cpp)
    target_include_directories(vortex_pool_gc PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${VORTEX_OPTIX_INCLUDE_DIR}
    )
    target_link_libraries(vortex_pool_gc PRIVATE vortex::vortex CUDA::cudart_static CUDA::cuda_driver)
    target_compile_options(vortex_pool_gc PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)
    add_test(NAME vortex_pool_gc COMMAND vortex_pool_gc)

    add_executable(vortex_async_render tests/async_render_test.cpp)
    target_link_libraries(vortex_async_render PRIVATE vortex::vortex)
    target_compile_options(vortex_async_render PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)
    add_test(NAME vortex_async_render COMMAND vortex_async_render)

    add_executable(vortex_dlss tests/dlss_test.cpp)
    target_include_directories(vortex_dlss PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(vortex_dlss PRIVATE vortex::vortex)
    target_compile_options(vortex_dlss PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)
    add_test(NAME vortex_dlss COMMAND vortex_dlss)

    add_executable(vortex_camera tests/camera_test.cpp)
    target_include_directories(vortex_camera PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(vortex_camera PRIVATE vortex::vortex)
    target_compile_options(vortex_camera PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)
    add_test(NAME vortex_camera COMMAND vortex_camera)

    add_executable(vortex_lights tests/lights_test.cpp)
    target_include_directories(vortex_lights PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(vortex_lights PRIVATE vortex::vortex)
    target_compile_options(vortex_lights PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)
    add_test(NAME vortex_lights COMMAND vortex_lights)

    add_executable(vortex_anime tests/anime_test.cpp)
    target_include_directories(vortex_anime PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(vortex_anime PRIVATE vortex::vortex)
    target_compile_options(vortex_anime PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)
    add_test(NAME vortex_anime COMMAND vortex_anime)

    add_executable(vortex_volume tests/volume_test.cpp)
    target_include_directories(vortex_volume PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
        ${VORTEX_NANOVDB_INCLUDE_DIR}
    )
    target_link_libraries(vortex_volume PRIVATE vortex::vortex)
    target_compile_options(vortex_volume PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)
    add_test(NAME vortex_volume COMMAND vortex_volume)

    add_executable(vortex_gltf tests/gltf_test.cpp)
    target_include_directories(vortex_gltf PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(vortex_gltf PRIVATE vortex::vortex)
    target_compile_options(vortex_gltf PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)
    add_test(NAME vortex_gltf COMMAND vortex_gltf)

    add_executable(vortex_bench tests/bench_vortex.cpp)
    target_include_directories(vortex_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(vortex_bench PRIVATE vortex::vortex)
    target_compile_options(vortex_bench PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)

    add_executable(vortex_gltf_render tests/gltf_render_cli.cpp)
    target_include_directories(vortex_gltf_render PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
    )
    target_link_libraries(vortex_gltf_render PRIVATE vortex::vortex)
    target_compile_options(vortex_gltf_render PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers -O3)
endif()
