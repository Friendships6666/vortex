#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace vortex::device {

struct DlssPostParams {
    std::uint32_t render_width{0};
    std::uint32_t render_height{0};
    std::uint32_t display_width{0};
    std::uint32_t display_height{0};
    std::uint32_t mode{0};         // 0=Off, 1=SuperResolution, 2=RayReconstruction, 3=NeuralRendering, 4=GuidedNeural3D, 5=MultiFrameGen
    std::uint32_t model_preset{0}; // 0=Default, 1..8=A..K, 9=L, 10=M, 11=TransformerGen2
    std::uint32_t auto_exposure{1};
    float pre_exposure{1.0F};
    float avg_luminance{0.18F};
    float neural_strength{1.0F};
    std::uint32_t lock_geometry_edges{1};
    std::uint32_t feed_material_buffers{1};
    std::uint32_t temporal_consistency{1};
    std::uint32_t precision{0}; // 0=FP16, 1=BF16, 2=FP8, 3=INT8, 4=FP4
    std::uint32_t has_history{0};
    float jitter_x{0.0F};
    float jitter_y{0.0F};
    float motion_vector_scale_x{1.0F};
    float motion_vector_scale_y{1.0F};

    // DLSS 5 3D-Guided Neural Rendering (4-Layer Control + Residual Synthesis)
    std::uint32_t dlss5_style{0}; // 0=Default, 1=Cinema, 2=Natural
    float structure_intensity{0.65F};
    float tone_intensity{0.25F};
    float skin_intensity{0.35F};
    float automask_weight{0.85F};
    float noise_injection_strength{0.15F};
    float artistic_intent_lock{0.85F};
    float contact_shadow_boost{0.35F};
    float micro_detail_synthesis{0.45F};
    std::uint32_t enable_semantic_ai_mask{1};
    std::uint32_t use_object_id_semantics{1};
    float semantic_preservation{0.9F};
    std::uint32_t frame_index{0};
    std::uint64_t engine_mask_tex{0};
    const std::uint32_t* bypass_object_ids{nullptr};
    std::uint32_t bypass_object_count{0};
};

struct AiGenPostParams {
    std::uint32_t render_width{0};
    std::uint32_t render_height{0};
    std::uint32_t display_width{0};
    std::uint32_t display_height{0};
    std::uint32_t mode{0}; // 0=Off, 1=ControlNet3D, 2=StyleTransfer, 3=NeuralUpscaleRepaint
    float denoise_strength{0.35F};
    float guidance_scale{5.0F};
    float depth_control_weight{0.8F};
    float normal_control_weight{0.8F};
    float albedo_control_weight{0.6F};
    float style_tint_r{1.0F};
    float style_tint_g{1.0F};
    float style_tint_b{1.0F};
    float style_contrast{1.0F};
    std::uint32_t seed{42U};
};

void launch_dlss_reconstruct_hdr(
    const float4* curr_hdr,
    const float4* prev_history_hdr,
    const float4* diffuse_albedo,
    const float4* specular_albedo,
    const float4* normal_roughness,
    const float* specular_hit_dist,
    const float2* motion_vectors,
    const std::uint32_t* object_ids,
    float4* display_hdr_output,
    const DlssPostParams& params,
    cudaStream_t stream = nullptr);

void launch_dlss_mfg_interpolate_hdr(
    const float4* prev_display_hdr,
    const float4* curr_display_hdr,
    const float2* motion_vectors,
    std::uint32_t render_width,
    std::uint32_t render_height,
    std::uint32_t display_width,
    std::uint32_t display_height,
    float interp_t,
    bool enable_optical_flow,
    float4* output_hdr,
    cudaStream_t stream = nullptr);

void launch_ai_gen_postprocess_hdr(
    const float4* display_hdr_in,
    const float4* diffuse_albedo,
    const float4* normal_roughness,
    const float* specular_hit_dist,
    float4* display_hdr_out,
    const AiGenPostParams& params,
    cudaStream_t stream = nullptr);

void launch_tonemap_rgba8(
    const float4* hdr_input,
    std::uint32_t* rgba8_output,
    std::uint32_t width,
    std::uint32_t height,
    cudaStream_t stream = nullptr,
    bool show_debug_watermark = false,
    std::uint32_t dlss_mode = 0,
    std::uint32_t render_width = 0,
    std::uint32_t render_height = 0);

} // namespace vortex::device
