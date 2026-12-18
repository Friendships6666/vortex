#pragma once

#include <cstdint>

namespace vortex::gpu {

enum class GpuShaderKind : std::uint32_t {
    OpenPbr = 0,
    Anime = 1,
    MaskedMix = 2,
    Custom = 3,
};

struct GpuShaderHeader {
    GpuShaderKind kind{GpuShaderKind::OpenPbr};
    std::uint32_t parameter_offset{};
    std::uint32_t flags{};
};

struct GpuTextureHandle {
    std::uint64_t cuda_texture_object{};
    std::uint32_t width{};
    std::uint32_t height{};
    std::uint32_t color_space{};
    std::uint32_t flags{};
};

struct GpuTextureBinding {
    std::uint32_t texture_index{0xFFFFFFFFU};
    std::uint32_t uv_set{};
    std::uint32_t channel{};
    float uv_scale[2]{1.0F, 1.0F};
    float uv_offset[2]{0.0F, 0.0F};
    float uv_rotation{};
    float factor[4]{1.0F, 1.0F, 1.0F, 1.0F};
};

struct GpuOpenPbrShader {
    // Base layer
    float base_weight{1.0F};
    float base_color[3]{0.8F, 0.8F, 0.8F};
    float base_diffuse_roughness{0.0F};
    float base_metalness{0.0F};

    // Subsurface
    float subsurface_weight{0.0F};
    float subsurface_color[3]{0.8F, 0.8F, 0.8F};
    float subsurface_radius{1.0F};
    float subsurface_radius_scale[3]{1.0F, 0.5F, 0.25F};
    float subsurface_scatter_anisotropy{0.0F};

    // Specular
    float specular_weight{1.0F};
    float specular_color[3]{1.0F, 1.0F, 1.0F};
    float specular_roughness{0.3F};
    float specular_roughness_anisotropy{0.0F};
    float specular_ior{1.5F};
    float specular_anisotropy_rotation{0.0F};

    // Coat
    float coat_weight{0.0F};
    float coat_color[3]{1.0F, 1.0F, 1.0F};
    float coat_roughness{0.0F};
    float coat_roughness_anisotropy{0.0F};
    float coat_ior{1.6F};
    float coat_darkening{1.0F};
    float coat_anisotropy_rotation{0.0F};

    // Fuzz
    float fuzz_weight{0.0F};
    float fuzz_color[3]{1.0F, 1.0F, 1.0F};
    float fuzz_roughness{0.5F};

    // Transmission / volume
    float transmission_weight{0.0F};
    float transmission_color[3]{1.0F, 1.0F, 1.0F};
    float transmission_depth{0.0F};
    float transmission_scatter[3]{0.0F, 0.0F, 0.0F};
    float transmission_scatter_anisotropy{0.0F};
    float transmission_dispersion_scale{0.0F};
    float transmission_dispersion_abbe_number{20.0F};

    // Thin-film
    float thin_film_weight{0.0F};
    float thin_film_thickness{0.5F};
    float thin_film_thickness_min{0.0F};
    float thin_film_ior{1.4F};

    // Emission
    float emission_luminance{0.0F};
    float emission_color[3]{1.0F, 1.0F, 1.0F};

    // Geometry & glTF 2.0 surface controls
    float geometry_opacity{1.0F};
    std::uint32_t geometry_thin_walled{0U};
    float normal_scale{1.0F};
    float coat_normal_scale{1.0F};
    float occlusion_strength{1.0F};
    std::uint32_t alpha_mode{0U}; // 0=Opaque, 1=Mask, 2=Blend
    float alpha_cutoff{0.5F};
    std::uint32_t double_sided{0U};
    std::uint32_t unlit{0U};

    // Diffuse transmission (KHR_materials_diffuse_transmission)
    float diffuse_transmission_weight{0.0F};
    float diffuse_transmission_color[3]{1.0F, 1.0F, 1.0F};

    // Texture bindings (key channels)
    GpuTextureBinding base_weight_tex{};
    GpuTextureBinding base_color_tex{};
    GpuTextureBinding base_metalness_tex{};
    GpuTextureBinding specular_weight_tex{};
    GpuTextureBinding specular_color_tex{};
    GpuTextureBinding specular_roughness_tex{};
    GpuTextureBinding coat_weight_tex{};
    GpuTextureBinding coat_roughness_tex{};
    GpuTextureBinding fuzz_weight_tex{};
    GpuTextureBinding fuzz_color_tex{};
    GpuTextureBinding fuzz_roughness_tex{};
    GpuTextureBinding transmission_weight_tex{};
    GpuTextureBinding transmission_color_tex{};
    GpuTextureBinding thin_film_weight_tex{};
    GpuTextureBinding thin_film_thickness_tex{};
    GpuTextureBinding emission_color_tex{};
    GpuTextureBinding normal_map_tex{};
    GpuTextureBinding coat_normal_map_tex{};
    GpuTextureBinding occlusion_map_tex{};
    GpuTextureBinding diffuse_transmission_weight_tex{};
    GpuTextureBinding diffuse_transmission_color_tex{};
    GpuTextureBinding specular_anisotropy_tex{};
};

struct GpuAnimeShader {
    float base_color[3]{1.0F, 1.0F, 1.0F};
    float shadow_color[3]{0.42F, 0.38F, 0.52F};
    float deep_shadow_color[3]{0.22F, 0.19F, 0.30F};
    float threshold{0.5F};
    float shadow_softness{0.04F};
    float deep_shadow_threshold{0.22F};
    float opacity{1.0F};

    // SSS Terminator
    float sss_color[3]{1.0F, 0.35F, 0.22F};
    float sss_width{0.12F};
    float sss_intensity{0.35F};

    // Hybrid PBR Metal & Stylized Specular / Hair Angel Ring
    float metalness{0.0F};
    float roughness{0.35F};
    float specular_color[3]{1.0F, 1.0F, 1.0F};
    float specular_intensity{0.45F};
    float specular_size{0.18F};
    float specular_softness{0.05F};
    std::uint32_t enable_hair_angel_ring{0U};
    float hair_ring_shift{0.15F};
    float hair_ring_width{0.18F};

    // Fresnel Rim & Ink Outline
    float rim_color[3]{0.75F, 0.88F, 1.0F};
    float rim_intensity{0.65F};
    float rim_power{3.5F};
    float rim_threshold{0.45F};
    float rim_softness{0.08F};
    float rim_light_mask{0.6F};
    float outline_color[3]{0.08F, 0.06F, 0.10F};
    float outline_width{0.18F};

    // Emission, MatCap & GI Balance
    float emission_color[3]{0.0F, 0.0F, 0.0F};
    float emission_intensity{0.0F};
    float matcap_intensity{0.0F};
    float gi_receive_strength{0.35F};
    std::uint32_t alpha_mode{0U};
    float alpha_cutoff{0.5F};
    std::uint32_t double_sided{0U};

    // Texture Bindings
    GpuTextureBinding base_color_tex{};
    GpuTextureBinding shadow_color_tex{};
    GpuTextureBinding deep_shadow_color_tex{};
    GpuTextureBinding threshold_tex{};
    GpuTextureBinding metalness_tex{};
    GpuTextureBinding roughness_tex{};
    GpuTextureBinding emission_color_tex{};
    GpuTextureBinding ramp_tex{};
    GpuTextureBinding sdf_face_shadow_tex{};
    GpuTextureBinding matcap_tex{};
    GpuTextureBinding normal_map_tex{};
};

struct GpuMaskedMixShader {
    std::uint32_t surface_a_header_idx{0xFFFFFFFFU};
    std::uint32_t surface_b_header_idx{0xFFFFFFFFU};
    float mask{0.5F};
};

enum class GpuVolumeKind : std::uint32_t {
    Homogeneous = 0U,
    Heterogeneous = 1U,
};

struct GpuVolumeArt {
    GpuVolumeKind kind{GpuVolumeKind::Homogeneous};
    std::uint32_t format{0U}; // 0=NanoVDB, 1=DenseGrid, 2=OpenVDB
    float scatter_color[3]{1.0F, 1.0F, 1.0F};
    float absorption_color[3]{0.0F, 0.0F, 0.0F};
    float density{1.0F};
    float anisotropy_g{0.0F};
    float bounds_min[3]{-1.0F, -1.0F, -1.0F};
    float bounds_max[3]{1.0F, 1.0F, 1.0F};
    float voxel_size[3]{0.05F, 0.05F, 0.05F};
    std::uint64_t device_ptr{0ULL};
    std::uint64_t data_bytes{0ULL};

    // Prepared conservative acceleration data (populated by the GPU resource pool).
    // max_density is the validated maximum of the normalized grid field before
    // material density and procedural modulation. majorant_ptr stores per-brick
    // upper bounds (already padded) in row-major (z,y,x) order.
    float max_density{1.0F};
    std::uint64_t majorant_ptr{0ULL};
    std::uint32_t majorant_dim_x{0U};
    std::uint32_t majorant_dim_y{0U};
    std::uint32_t majorant_dim_z{0U};
    float majorant_padding{1.05F};

    // Fire / Blackbody Emission
    float emission_intensity{0.0F};
    float emission_color[3]{1.0F, 0.45F, 0.10F};
    std::uint32_t use_blackbody_temperature{0U};
    float temperature_scale{2800.0F};
    float temperature_offset{800.0F};
    std::uint64_t temperature_device_ptr{0ULL};
    std::uint32_t temperature_format{0U};
    float temperature_bounds_min[3]{-1.0F, -1.0F, -1.0F};
    float temperature_bounds_max[3]{1.0F, 1.0F, 1.0F};

    // Procedural Mist / Smoke / Cloud Detail & Multi-Scatter
    float noise_strength{0.0F};
    float noise_scale{2.0F};
    std::uint32_t noise_octaves{3U};
    float height_falloff{0.0F};
    float base_height{0.0F};
    float multi_scatter_boost{0.25F};
    float phase_rayleigh_weight{0.0F};
};

struct GpuVolumeInstance {
    std::uint32_t volume_art_idx{0xFFFFFFFFU};
    std::uint32_t cast_shadow{1U};
    std::uint32_t visible_to_volume{1U};
    float bounds_min[3]{-1.0F, -1.0F, -1.0F};
    float bounds_max[3]{1.0F, 1.0F, 1.0F};
    float inv_transform_row_major[12]{
        1.0F, 0.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F, 0.0F,
        0.0F, 0.0F, 1.0F, 0.0F,
    };
};

struct GpuArtProfile {
    std::uint32_t surface_header_idx{0xFFFFFFFFU};
    std::uint32_t volume_idx{0xFFFFFFFFU};
    std::uint32_t modifier_idx{0xFFFFFFFFU};
};

struct GpuMeshSlice {
    std::uint32_t first_triangle{};
    std::uint32_t triangle_count{};
    std::uint32_t art_profile_idx{0xFFFFFFFFU};
};

struct GpuGeometryMesh {
    std::uint64_t positions_ptr{};
    std::uint64_t normals_ptr{};
    std::uint64_t tangents_ptr{};
    std::uint64_t uv_sets_ptr{};
    std::uint64_t colors_ptr{};
    std::uint64_t indices_ptr{};
    std::uint32_t vertex_count{};
    std::uint32_t normal_count{};
    std::uint32_t tangent_count{};
    std::uint32_t uv_set_count{};
    std::uint32_t color_count{};
    std::uint32_t triangle_count{};
};

struct GpuRenderInstance {
    std::uint32_t mesh_index{};
    std::uint32_t slice_offset{};
    std::uint32_t slice_count{};
    std::uint32_t object_id_aov{};
    std::uint32_t cast_shadow{1U};
    std::uint32_t visible_to_camera{1U};
    float transform_row_major[16]{
        1.0F, 0.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F, 0.0F,
        0.0F, 0.0F, 1.0F, 0.0F,
        0.0F, 0.0F, 0.0F, 1.0F,
    };
};

enum class GpuLightKind : std::uint32_t {
    Point = 0,
    Spot = 1,
    Directional = 2,
    Area = 3,
    Laser = 4,
};

enum class GpuAreaLightShape : std::uint32_t {
    Rectangle = 0U,
    Disk = 1U,
    Sphere = 2U,
    Cylinder = 3U,
};

enum class GpuCameraProjection : std::uint32_t {
    Perspective = 0U,
    Orthographic = 1U,
    Equirectangular = 2U,
    Fisheye = 3U,
};

enum class GpuEnvironmentKind : std::uint32_t {
    ConstantColor = 0U,
    HdriMap = 1U,
    PhysicalSky = 2U,
    Procedural = 3U,
};

enum class GpuIntegratorKind : std::uint32_t {
    PathTracing = 0U,
    DirectLighting = 1U,
    DebugAlbedo = 2U,
    DebugNormal = 3U,
    DebugHeatmap = 4U,
};

enum class GpuSamplerKind : std::uint32_t {
    Pcg = 0U,
    Sobol = 1U,
    Halton = 2U,
};

enum class GpuAlphaMode : std::uint32_t {
    Opaque = 0U,
    Mask = 1U,
    Blend = 2U,
};

enum class GpuLobeKind : std::uint32_t {
    Diffuse = 0U,
    Glossy = 1U,
};

struct GpuLight {
    GpuLightKind kind{GpuLightKind::Point};
    float position[3]{};
    float direction[3]{0.0F, -1.0F, 0.0F};
    float right[3]{1.0F, 0.0F, 0.0F};
    float up[3]{0.0F, 1.0F, 0.0F};
    float color[3]{1.0F, 1.0F, 1.0F};
    float intensity{1.0F};
    float radius{};
    float outer_angle{45.0F};
    float inner_blend{0.2F};
    GpuAreaLightShape area_shape{GpuAreaLightShape::Rectangle};
    float size_xy[2]{1.0F, 1.0F};
    float spread_angle_rad{3.14159265F};
    float angular_diameter_rad{0.00925F};
    float divergence_rad{0.0F};
    std::uint32_t texture_index{0xFFFFFFFFU};
    std::uint32_t cast_shadow{1U};
    std::uint32_t visible_to_diffuse{1U};
    std::uint32_t visible_to_glossy{1U};
    std::uint32_t motion_enabled{0U};
    float end_position[3]{};
    float end_direction[3]{0.0F, -1.0F, 0.0F};
    std::uint32_t light_group_aov{0U};
};

struct GpuCamera {
    GpuCameraProjection projection{GpuCameraProjection::Perspective};
    float position[3]{0.0F, 0.0F, 3.0F};
    float forward[3]{0.0F, 0.0F, -1.0F};
    float right[3]{1.0F, 0.0F, 0.0F};
    float up[3]{0.0F, 1.0F, 0.0F};
    float tan_half_fov_y{0.41421356F};
    float aspect{1.0F};
    float orthographic_height{2.0F};
    float near_clip{0.01F};
    float far_clip{10000.0F};
    float exposure_scale{1.0F};

    // Depth of field
    std::uint32_t dof_enabled{0U};
    float focus_distance{1.0F};
    float aperture_radius{0.0F};
    std::uint32_t aperture_blades{0U};
    float blade_rotation_rad{0.0F};

    // Lens
    float radial_k1{0.0F};
    float radial_k2{0.0F};
    float anamorphic_squeeze{1.0F};
    float vignetting{0.0F};

    // Motion
    std::uint32_t motion_enabled{0U};
    float end_position[3]{0.0F, 0.0F, 3.0F};
    float end_forward[3]{0.0F, 0.0F, -1.0F};
    float end_right[3]{1.0F, 0.0F, 0.0F};
    float end_up[3]{0.0F, 1.0F, 0.0F};
    float rolling_shutter{0.0F};
};

struct GpuEnvironment {
    GpuEnvironmentKind kind{GpuEnvironmentKind::Procedural};
    float background_color[3]{0.03F, 0.05F, 0.09F};
    float tint[3]{1.0F, 1.0F, 1.0F};
    float intensity{1.0F};
    float rotation_yaw_rad{0.0F};

    // HdriMap
    std::uint32_t hdri_texture_index{0xFFFFFFFFU};
    float hdri_uv_offset[2]{0.0F, 0.0F};
    std::uint32_t hdri_enable_mis{1U};
    float hdri_clamp_max_luminance{0.0F};
    std::uint64_t hdri_cdf{};
    std::uint32_t hdri_cdf_width{};
    std::uint32_t hdri_cdf_height{};

    // PhysicalSky
    float sun_dir[3]{0.0F, 0.5F, -0.8660254F};
    float sun_cos_radius{0.999957F};
    float sun_intensity{1.0F};
    float turbidity{2.2F};
    float ozone{0.35F};
    float ground_albedo[3]{0.2F, 0.2F, 0.2F};

    // Atmosphere
    std::uint32_t atmo_enabled{0U};
    float atmo_scatter_color[3]{1.0F, 1.0F, 1.0F};
    float atmo_absorption_color[3]{0.0F, 0.0F, 0.0F};
    float atmo_density{0.0F};
    float atmo_anisotropy_g{0.0F};
    float atmo_height_falloff{0.0F};
    float atmo_base_height{0.0F};

    // Visibility
    std::uint32_t visible_to_camera{1U};
    std::uint32_t visible_to_glossy{1U};
    std::uint32_t visible_to_diffuse{1U};
    std::uint32_t override_camera_bg{0U};
    float camera_bg_color[3]{0.0F, 0.0F, 0.0F};
};

struct GpuIntegrator {
    GpuIntegratorKind kind{GpuIntegratorKind::PathTracing};
    GpuSamplerKind sampler{GpuSamplerKind::Sobol};
    std::uint32_t max_bounces{4U};
    std::uint32_t diffuse_bounces{4U};
    std::uint32_t glossy_bounces{4U};
    std::uint32_t transmission_bounces{4U};
    std::uint32_t adaptive_sampling{0U};
    float adaptive_threshold{0.01F};
    std::uint32_t adaptive_min_samples{16U};
    std::uint32_t rr_start_bounce{3U};
    float rr_min_survival{0.25F};
    float clamp_direct{0.0F};
    float clamp_indirect{10.0F};
    std::uint32_t enable_reflective_caustics{1U};
    float sample_jitter{1.0F};
    std::uint32_t enable_ser{0U};
    std::uint32_t enable_nrc{0U};
    std::uint32_t enable_path_guiding{0U};
    std::uint32_t enable_mega_geometry{0U};
    float volume_step_rate{1.0F};
    std::uint32_t volume_max_steps{256U};
    std::uint32_t volume_bounces{2U};
    std::uint32_t volume_homogeneous_shortcut{1U};
    float volume_null_scattering_bias{0.0F};
    std::uint32_t random_seed{1337U};
    std::uint32_t animate_seed{0U};
};

struct GpuDlss {
    std::uint32_t enabled{0U};
    std::uint32_t mode{0U};    // 0=Off, 1=SuperResolution, 2=RayReconstruction, 3=NeuralRendering, 4=GuidedNeural3D, 5=MultiFrameGen
    std::uint32_t quality{1U}; // 0=DLAA, 1=Quality, 2=Balanced, 3=Performance, 4=UltraPerformance, 5=CustomScale

    // Temporal inputs
    float custom_render_scale{1.0F};
    std::uint32_t enable_subpixel_jitter{1U};
    float jitter_x{0.0F};
    float jitter_y{0.0F};
    float motion_vector_scale[2]{1.0F, 1.0F};
    std::uint32_t depth_inverted{0U};
    std::uint32_t jitter_motion_vectors{0U};

    // Ray reconstruction guides
    std::uint32_t output_diffuse_albedo{1U};
    std::uint32_t output_specular_albedo{1U};
    std::uint32_t output_normals_roughness{1U};
    std::uint32_t output_specular_hit_dist{1U};
    std::uint32_t output_motion_vectors{1U};

    // Controls
    std::uint32_t model_preset{0U}; // 0=Default, 1..8=A..K, 9=L, 10=M, 11=TransformerGen2
    std::uint32_t auto_exposure{1U};
    float pre_exposure{1.0F};
    std::uint32_t require_vulkan_interop{0U};
    std::uint32_t show_debug_watermark{0U};

    // Neural rendering
    float neural_strength{1.0F};
    std::uint32_t lock_geometry_edges{1U};
    std::uint32_t feed_material_buffers{1U};
    std::uint32_t temporal_consistency{1U};
    std::uint32_t precision{0U}; // 0=FP16, 1=BF16, 2=FP8, 3=INT8, 4=FP4

    // Multi-Frame Generation (DLSS 4/4.5/5)
    std::uint32_t mfg_mode{0U}; // 0=Off, 1=X2, 2=X3, 3=X4, 4=X6, 5=Dynamic
    std::uint32_t target_fps{120U};
    std::uint32_t frame_sub_index{0U};
    std::uint32_t enable_optical_flow{1U};
    std::uint32_t reflex_mode{1U}; // 0=Off, 1=On, 2=OnPlusBoost

    // DLSS 5 3D-Guided Neural Rendering
    std::uint32_t dlss5_style{0U}; // 0=Default, 1=Cinema, 2=Natural
    float structure_intensity{0.65F};
    float tone_intensity{0.25F};
    float skin_intensity{0.35F};
    float automask_weight{0.85F};
    float noise_injection_strength{0.15F};
    float artistic_intent_lock{0.85F};
    float contact_shadow_boost{0.35F};
    float micro_detail_synthesis{0.45F};
    std::uint32_t enable_semantic_ai_mask{1U};
    std::uint32_t use_object_id_semantics{1U};
    float semantic_preservation{0.9F};
    std::uint32_t engine_mask_texture_index{0xFFFFFFFFU};
};

struct GpuAiGen {
    std::uint32_t enabled{0U};
    std::uint32_t mode{0U}; // 0=Off, 1=ControlNet3D, 2=StyleTransfer, 3=NeuralUpscaleRepaint
    float denoise_strength{0.35F};
    float guidance_scale{5.0F};
    float depth_control_weight{0.8F};
    float normal_control_weight{0.8F};
    float albedo_control_weight{0.6F};
    float style_tint[3]{1.0F, 1.0F, 1.0F};
    float style_contrast{1.0F};
    std::uint32_t seed{42U};
    std::uint32_t temporal_coherence{1U};
};

struct GpuAntiAliasing {
    std::uint32_t mode{2U};          // 0=Off, 1=SubpixelFis, 2=ModernHybrid
    std::uint32_t pixel_filter{3U};  // 0=Box, 1=Gaussian, 2=Mitchell, 3=BlackmanHarris
    float filter_width{1.5F};
    std::uint32_t enable_blue_noise{1U};
    std::uint32_t enable_ray_cones{1U};
    float mip_bias{0.0F};
    std::uint32_t enable_roughness_aa{1U};
    std::uint32_t padding{0U};
    float filter_inv_cdf[128]{};     // Normalized 1D inverse CDF over [-0.5, +0.5]
};

struct GpuEmissiveTri {
    float v0[3];
    float v1[3];
    float v2[3];
    float normal[3];
    float area;
    float radiance[3];
    float pdf_discrete;
    std::uint32_t double_sided;
    std::uint32_t padding[3];
};

struct alignas(16) GpuPathGuideCell {
    float sum_dir0[3]{}; // Lobe 0 radiance-weighted world direction
    float sum_w0{0.0F};  // Lobe 0 total radiance weight
    float sum_dir1[3]{}; // Lobe 1 radiance-weighted world direction
    float sum_w1{0.0F};  // Lobe 1 total radiance weight
    std::uint32_t sample_count{0U};
    std::uint32_t padding[3]{};
};

struct GpuLightTreeNode {
    float bbox_min[3];
    float energy;
    float bbox_max[3];
    float cos_theta_o;             // cosine of bounding cone half-angle around axis
    float axis[3];                 // average emission orientation axis
    float cos_theta_e;             // cosine of emission cone half-angle (-1.0 for isotropic)
    std::uint32_t left_or_first;   // internal: left child idx; leaf: first light idx in sorted_indices
    std::uint32_t right_or_count;  // internal: right child idx; leaf: light count (> 0 means leaf)
    std::uint32_t is_leaf;
    std::uint32_t padding;
};

struct GpuScene {
    std::uint64_t meshes{};
    std::uint32_t mesh_count{};
    std::uint64_t slices{};
    std::uint32_t slice_count{};
    std::uint64_t instances{};
    std::uint32_t instance_count{};
    std::uint64_t art_profiles{};
    std::uint32_t art_profile_count{};
    std::uint64_t shader_headers{};
    std::uint32_t shader_header_count{};
    std::uint64_t openpbr_shaders{};
    std::uint32_t openpbr_shader_count{};
    std::uint32_t openpbr_feature_mask{0x0FU};
    std::uint64_t anime_shaders{};
    std::uint32_t anime_shader_count{};
    std::uint64_t masked_mix_shaders{};
    std::uint32_t masked_mix_shader_count{};
    std::uint64_t textures{};
    std::uint32_t texture_count{};
    std::uint64_t lights{};
    std::uint32_t light_count{};
    std::uint64_t emissive_tris{};
    std::uint64_t emissive_cdf{};
    std::uint32_t emissive_tri_count{};
    float emissive_total_power{};
    std::uint64_t light_tree_nodes{};
    std::uint64_t light_tree_indices{};
    std::uint32_t light_tree_node_count{};
    std::uint32_t light_tree_padding{};
    std::uint64_t volume_arts{};
    std::uint32_t volume_art_count{};
    std::uint64_t volume_instances{};
    std::uint32_t volume_instance_count{};
    GpuCamera camera{};
    GpuCamera prev_camera{};
    GpuEnvironment environment{};
    GpuIntegrator integrator{};
    GpuDlss dlss{};
    GpuAiGen ai_gen{};
    GpuAntiAliasing anti_aliasing{};
};

struct LaunchParams {
    std::uint64_t traversable{};
    std::uint64_t output_rgba8{};
    std::uint64_t accum_buffer{};
    std::uint64_t albedo_buffer{};
    std::uint64_t normal_buffer{};
    std::uint64_t diffuse_albedo_buffer{};
    std::uint64_t specular_albedo_buffer{};
    std::uint64_t normal_roughness_buffer{};
    std::uint64_t specular_hit_dist_buffer{};
    std::uint64_t motion_vector_buffer{};
    std::uint64_t object_id_buffer{};
    std::uint64_t nrc_hash_table{};
    std::uint32_t nrc_hash_size{0U};
    std::uint64_t path_guide_cells{};
    std::uint64_t path_guide_train_cells{};
    std::uint32_t path_guide_size{0U};
    float path_guide_cell_size{0.25F};
    std::uint32_t path_guide_pass{0U};
    std::uint32_t path_guide_final_pass{1U};
    std::uint32_t sample_offset{0U};
    std::uint32_t width{512};
    std::uint32_t height{512};
    std::uint32_t spp{64};
    std::uint32_t frame_index{0};
    GpuScene scene{};
};

} // namespace vortex::gpu
