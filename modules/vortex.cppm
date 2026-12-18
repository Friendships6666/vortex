module;

#include <cstddef>
#include <cstdint>
#include <expected>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

export module vortex;

export namespace vortex {

using Id = std::uint32_t;
using Scalar = float;

struct Vec2 { Scalar x{}, y{}; };
struct Vec3 { Scalar x{}, y{}, z{}; };
struct Vec4 { Scalar x{}, y{}, z{}, w{}; };
struct Mat4 {
    Scalar row_major_values[16]{
        1.0F, 0.0F, 0.0F, 0.0F,
        0.0F, 1.0F, 0.0F, 0.0F,
        0.0F, 0.0F, 1.0F, 0.0F,
        0.0F, 0.0F, 0.0F, 1.0F,
    };
};

// ---------------------------------------------------------------------------
// Texture & Art Parameter Primitives (non-template concrete variants)
// ---------------------------------------------------------------------------

struct TextureBinding {
    Id texture_id{};
    std::uint8_t uv_set{};
    std::uint8_t channel{};
    Vec2 uv_scale{1.0F, 1.0F};
    Vec2 uv_offset{};
    float uv_rotation{};
    Vec4 factor{1.0F, 1.0F, 1.0F, 1.0F};
};

using Vec3Param = std::variant<Vec3, TextureBinding>;
using FloatParam = std::variant<float, TextureBinding>;

// ---------------------------------------------------------------------------
// SceneSettings: Camera, Environment, Integrator, Denoiser, DLSS
// ---------------------------------------------------------------------------

enum class CameraProjection : std::uint8_t {
    Perspective,
    Orthographic,
    Equirectangular,
    Fisheye,
};

struct CameraDepthOfField {
    bool enabled{};
    float focus_distance{1.0F};
    float f_stop{2.8F};
    std::uint32_t aperture_blades{};
    float blade_rotation{};
};

struct CameraLens {
    float focal_length_mm{50.0F};
    float sensor_width_mm{36.0F};
    bool use_physical_fov{};
    float radial_k1{};
    float radial_k2{};
    float anamorphic_squeeze{1.0F};
    float vignetting{};
};

struct CameraMotion {
    bool enabled{};
    Vec3 end_position{};
    Vec3 end_target{};
    Vec3 end_up{0.0F, 1.0F, 0.0F};
    float rolling_shutter{};
};

struct SceneCamera {
    CameraProjection projection{CameraProjection::Perspective};
    Vec3 position{0.0F, 0.0F, 3.0F};
    Vec3 target{0.0F, 0.0F, 0.0F};
    Vec3 up{0.0F, 1.0F, 0.0F};
    float vertical_fov{45.0F};
    float orthographic_height{2.0F};
    float near_clip{0.01F};
    float far_clip{10000.0F};
    float exposure_ev{0.0F};
    CameraDepthOfField depth_of_field{};
    CameraLens lens{};
    CameraMotion motion{};
};

enum class EnvironmentKind : std::uint8_t {
    ConstantColor,
    HdriMap,
    PhysicalSky,
    Procedural,
};

struct EnvironmentHdri {
    Id texture_id{};
    Vec2 uv_offset{};
    bool enable_mis{true};
    float clamp_max_luminance{};
};

struct EnvironmentPhysicalSky {
    float sun_elevation{30.0F};
    float sun_azimuth{};
    float sun_angular_radius{0.53F};
    float sun_intensity{1.0F};
    float turbidity{2.2F};
    float ozone{0.35F};
    Vec3 ground_albedo{0.2F, 0.2F, 0.2F};
};

struct EnvironmentAtmosphere {
    bool enabled{};
    Vec3 scatter_color{1.0F, 1.0F, 1.0F};
    Vec3 absorption_color{};
    float density{};
    float anisotropy_g{};
    float height_falloff{};
    float base_height{};
};

struct EnvironmentVisibility {
    bool visible_to_camera{true};
    bool visible_to_glossy{true};
    bool visible_to_diffuse{true};
    bool override_camera_bg{};
    Vec3 camera_bg_color{};
};

struct SceneEnvironment {
    EnvironmentKind kind{EnvironmentKind::Procedural};
    Vec3 background_color{0.03F, 0.05F, 0.09F};
    Vec3 tint{1.0F, 1.0F, 1.0F};
    float intensity{1.0F};
    float rotation_yaw{};
    EnvironmentHdri hdri{};
    EnvironmentPhysicalSky physical_sky{};
    EnvironmentAtmosphere atmosphere{};
    EnvironmentVisibility visibility{};
};

enum class IntegratorKind : std::uint8_t {
    PathTracing,
    DirectLighting,
    DebugAlbedo,
    DebugNormal,
    DebugHeatmap,
};

enum class SamplerKind : std::uint8_t {
    Pcg,
    Sobol,
    Halton,
};

struct IntegratorBounces {
    std::uint32_t max_bounces{4};
    std::uint32_t diffuse_bounces{4};
    std::uint32_t glossy_bounces{4};
    std::uint32_t transmission_bounces{4};
    std::uint32_t volume_bounces{2};
    std::uint32_t transparent_max_bounces{8};
};

struct IntegratorSampling {
    SamplerKind sampler{SamplerKind::Sobol};
    bool adaptive_sampling{};
    float adaptive_threshold{0.01F};
    std::uint32_t adaptive_min_samples{16};
    std::uint32_t rr_start_bounce{3};
    float rr_min_survival{0.25F};
};

struct IntegratorClamping {
    float clamp_direct{};
    float clamp_indirect{10.0F};
    bool enable_reflective_caustics{true};
    bool enable_refractive_caustics{true};
    float sample_jitter{1.0F};
};

struct IntegratorVolume {
    float step_rate{1.0F};
    std::uint32_t max_steps{256};
    bool homogeneous_shortcut{true};
    float null_scattering_bias{};
};

struct IntegratorAcceleration {
    bool enable_ser{};
    bool enable_light_tree{};
    bool enable_restir_di{};
    bool enable_restir_gi{};
    bool enable_path_guiding{};
    bool enable_nrc{};
    bool enable_mega_geometry{};
};

struct SceneIntegrator {
    IntegratorKind kind{IntegratorKind::PathTracing};
    std::uint32_t samples_per_pixel{64};
    std::uint32_t random_seed{1337};
    bool animate_seed{};
    IntegratorBounces bounces{};
    IntegratorSampling sampling{};
    IntegratorClamping clamping{};
    IntegratorVolume volume{};
    IntegratorAcceleration acceleration{};
};

enum class DenoiserBackend : std::uint8_t {
    None,
    OptiX,
    OidnCuda,
};

enum class OptixModelKind : std::uint8_t {
    Ldr,
    Hdr,
    Aov,
    Temporal,
    Upscale2x,
};

enum class OptixAlphaMode : std::uint8_t {
    Copy,
    AlphaAsAov,
    FullDenoisePass,
};

enum class OidnQuality : std::uint8_t {
    Default,
    Balanced,
    High,
};

struct DenoiserGuides {
    bool use_albedo{true};
    bool use_normal{true};
    bool use_specular_albedo{};
    bool prefilter_guides{};
};

struct DenoiserTemporal {
    bool enabled{};
    bool use_motion_vectors{true};
    bool use_flow_trustworthiness{};
    bool use_previous_output{true};
    float history_blend{0.2F};
};

struct DenoiserOptixSettings {
    OptixModelKind model_kind{OptixModelKind::Hdr};
    OptixAlphaMode alpha_mode{OptixAlphaMode::Copy};
    bool denoise_aov_layers{};
    bool upscale_2x{};
};

struct DenoiserOidnSettings {
    OidnQuality quality{OidnQuality::High};
    bool hdr{true};
    bool clean_aux{true};
    float input_scale{1.0F};
};

struct SceneDenoiser {
    bool enabled{};
    DenoiserBackend backend{DenoiserBackend::None};
    float blend_factor{1.0F};
    std::uint32_t start_sample{};
    bool keep_noisy_pass{};
    DenoiserGuides guides{};
    DenoiserTemporal temporal{};
    DenoiserOptixSettings optix{};
    DenoiserOidnSettings oidn{};
};

enum class DlssMode : std::uint8_t {
    Off,
    SuperResolution,
    RayReconstruction,
    NeuralRendering,
    GuidedNeural3D,
    MultiFrameGen,
};

enum class DlssQuality : std::uint8_t {
    DLAA,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
    CustomScale,
};

enum class DlssPreset : std::uint8_t {
    Default,
    A, B, C, D, E, F, J, K,
    L, M, TransformerGen2,
};

enum class NeuralPrecision : std::uint8_t {
    FP16,
    BF16,
    FP8,
    INT8,
    FP4,
};

enum class MultiFrameGenMode : std::uint8_t {
    Off,
    X2,
    X3,
    X4,
    X6,
    Dynamic,
};

enum class ReflexMode : std::uint8_t {
    Off,
    On,
    OnPlusBoost,
};

struct DlssTemporalInputs {
    float custom_render_scale{1.0F};
    bool enable_subpixel_jitter{true};
    Vec2 motion_vector_scale{1.0F, 1.0F};
    bool depth_inverted{};
    bool jitter_motion_vectors{};
};

struct DlssRayReconGuides {
    bool output_diffuse_albedo{true};
    bool output_specular_albedo{true};
    bool output_normals_roughness{true};
    bool output_specular_hit_dist{true};
    bool output_motion_vectors{true};
};

struct DlssControls {
    DlssPreset model_preset{DlssPreset::Default};
    bool auto_exposure{true};
    float pre_exposure{1.0F};
    bool require_vulkan_interop{};
    bool show_debug_watermark{};
};

struct DlssNeuralRendering {
    float neural_strength{1.0F};
    bool lock_geometry_edges{true};
    bool feed_material_buffers{true};
    bool temporal_consistency{true};
    NeuralPrecision precision{NeuralPrecision::FP16};
};

struct DlssFrameGen {
    MultiFrameGenMode mode{MultiFrameGenMode::Off};
    std::uint32_t target_fps{120};
    std::uint32_t frame_sub_index{0};
    bool enable_optical_flow{true};
    ReflexMode reflex{ReflexMode::On};
};

enum class Dlss5StylePreset : std::uint8_t {
    Default,
    Cinema,
    Natural,
};

struct Dlss3DGuidedNeural {
    // Layer 1: Model & Style Preset
    Dlss5StylePreset style{Dlss5StylePreset::Default};

    // Layer 2: Dual Core Intensity Sliders (High-Freq Structure vs Low-Freq Tone)
    float structure_intensity{0.65F};
    float tone_intensity{0.25F};

    // Layer 3: Conditioning Scalars & Diffusion Noise Feed
    float skin_intensity{0.35F};
    float automask_weight{0.85F};
    float noise_injection_strength{0.15F};
    float artistic_intent_lock{0.85F};
    float contact_shadow_boost{0.35F};
    float micro_detail_synthesis{0.45F};

    // Layer 4: Two-Level Spatial Masking (Semantic AI Mask + Engine-Level Mask)
    bool enable_semantic_ai_mask{true};
    bool use_object_id_semantics{true};
    float semantic_preservation{0.9F};
    Id engine_mask_texture_id{};
    std::vector<std::uint32_t> bypass_object_ids;
};

struct SceneDlss {
    bool enabled{};
    DlssMode mode{DlssMode::Off};
    DlssQuality quality{DlssQuality::Quality};
    DlssTemporalInputs temporal{};
    DlssRayReconGuides ray_recon_guides{};
    DlssControls controls{};
    DlssNeuralRendering neural_rendering{};
    DlssFrameGen frame_gen{};
    Dlss3DGuidedNeural guided_neural_3d{};
};

enum class AiGenMode : std::uint8_t {
    Off,
    ControlNet3D,
    StyleTransfer,
    NeuralUpscaleRepaint,
};

struct SceneAiGen {
    bool enabled{};
    AiGenMode mode{AiGenMode::Off};
    float denoise_strength{0.35F};
    float guidance_scale{5.0F};
    float depth_control_weight{0.8F};
    float normal_control_weight{0.8F};
    float albedo_control_weight{0.6F};
    Vec3 style_tint{1.0F, 1.0F, 1.0F};
    float style_contrast{1.0F};
    std::uint32_t seed{42};
    bool temporal_coherence{true};
};

struct SceneSettings {
    SceneCamera camera{};
    SceneDenoiser denoiser{};
    SceneDlss dlss{};
    SceneAiGen ai_gen{};
    SceneEnvironment environment{};
    SceneIntegrator integrator{};
};

// ---------------------------------------------------------------------------
// ResourcePool
// ---------------------------------------------------------------------------

enum class PixelFormat : std::uint8_t {
    RGBA8_UNorm,
    RGBA8_SRGB,
    RGBA16F,
    RGBA32F,
    R32F,
    RG16F,
};

enum class ColorSpace : std::uint8_t {
    Linear,
    SRGB,
    Raw,
};

enum class WrapMode : std::uint8_t {
    Repeat,
    Clamp,
    Mirror,
};

enum class FilterMode : std::uint8_t {
    Linear,
    Nearest,
};

enum class AlphaMode : std::uint8_t {
    Opaque,
    Mask,
    Blend,
};

enum class VolumeFormat : std::uint8_t {
    NanoVDB,
    DenseGrid,
    OpenVDB,
};

enum class CurveBasis : std::uint8_t {
    Linear,
    BSpline,
    CatmullRom,
    Bezier,
};

enum class ProgramKind : std::uint8_t {
    OptiXIR,
    PTX,
    Callable,
};

struct MeshAsset {
    Id id{};
    std::vector<Vec3> positions;
    std::vector<Vec3> normals;
    std::vector<Vec4> tangents;
    std::vector<std::vector<Vec2>> uv_sets;
    std::vector<Vec4> colors;
    std::vector<std::uint32_t> indices;
};

struct TextureAsset {
    Id id{};
    std::uint32_t width{};
    std::uint32_t height{};
    PixelFormat format{PixelFormat::RGBA8_UNorm};
    ColorSpace color_space{ColorSpace::SRGB};
    WrapMode wrap_u{WrapMode::Repeat};
    WrapMode wrap_v{WrapMode::Repeat};
    FilterMode filter{FilterMode::Linear};
    std::vector<std::byte> pixels;
};

struct VolumeAsset {
    Id id{};
    VolumeFormat format{VolumeFormat::NanoVDB};
    Vec3 bounds_min{};
    Vec3 bounds_max{};
    Vec3 voxel_size{};
    std::uint32_t dim_x{};
    std::uint32_t dim_y{};
    std::uint32_t dim_z{};
    std::vector<std::byte> data;
};

struct CurveAsset {
    Id id{};
    CurveBasis basis{CurveBasis::CatmullRom};
    std::vector<Vec3> control_points;
    std::vector<float> radii;
    std::vector<std::uint32_t> strand_offsets;
};

struct ProgramAsset {
    Id id{};
    ProgramKind kind{ProgramKind::OptiXIR};
    std::vector<std::byte> code;
};

struct ExternalTexture {
    Id id{};
    int memory_fd{-1};
    std::uint64_t allocation_size{};
    std::uint64_t offset{};
    std::uint32_t width{};
    std::uint32_t height{};
    PixelFormat format{PixelFormat::RGBA8_UNorm};
    int sync_fd{-1};
};

struct ResourcePool {
    std::vector<MeshAsset> meshes;
    std::vector<TextureAsset> textures;
    std::vector<VolumeAsset> volumes;
    std::vector<CurveAsset> curves;
    std::vector<ProgramAsset> programs;
    std::vector<ExternalTexture> external_textures;
};

// ---------------------------------------------------------------------------
// ArtPool
// ---------------------------------------------------------------------------

struct OpenPbrShader {
    // Base layer
    FloatParam base_weight{1.0F};
    Vec3Param base_color{Vec3{0.8F, 0.8F, 0.8F}};
    FloatParam base_diffuse_roughness{0.0F};
    FloatParam base_metalness{0.0F};

    // Subsurface
    FloatParam subsurface_weight{0.0F};
    Vec3Param subsurface_color{Vec3{0.8F, 0.8F, 0.8F}};
    FloatParam subsurface_radius{1.0F};
    Vec3Param subsurface_radius_scale{Vec3{1.0F, 0.5F, 0.25F}};
    FloatParam subsurface_scatter_anisotropy{0.0F};

    // Specular
    FloatParam specular_weight{1.0F};
    Vec3Param specular_color{Vec3{1.0F, 1.0F, 1.0F}};
    FloatParam specular_roughness{0.3F};
    FloatParam specular_roughness_anisotropy{0.0F};
    FloatParam specular_ior{1.5F};
    FloatParam specular_anisotropy_rotation{0.0F};
    TextureBinding specular_anisotropy_map{};

    // Coat
    FloatParam coat_weight{0.0F};
    Vec3Param coat_color{Vec3{1.0F, 1.0F, 1.0F}};
    FloatParam coat_roughness{0.0F};
    FloatParam coat_roughness_anisotropy{0.0F};
    FloatParam coat_ior{1.6F};
    FloatParam coat_darkening{1.0F};
    FloatParam coat_anisotropy_rotation{0.0F};

    // Fuzz
    FloatParam fuzz_weight{0.0F};
    Vec3Param fuzz_color{Vec3{1.0F, 1.0F, 1.0F}};
    FloatParam fuzz_roughness{0.5F};

    // Transmission / volume
    FloatParam transmission_weight{0.0F};
    Vec3Param transmission_color{Vec3{1.0F, 1.0F, 1.0F}};
    FloatParam transmission_depth{0.0F};
    Vec3Param transmission_scatter{Vec3{0.0F, 0.0F, 0.0F}};
    FloatParam transmission_scatter_anisotropy{0.0F};
    FloatParam transmission_dispersion_scale{0.0F};
    FloatParam transmission_dispersion_abbe_number{20.0F};

    // Thin-film
    FloatParam thin_film_weight{0.0F};
    FloatParam thin_film_thickness{0.5F};
    float thin_film_thickness_min{0.0F};
    FloatParam thin_film_ior{1.4F};

    // Emission
    FloatParam emission_luminance{0.0F};
    Vec3Param emission_color{Vec3{1.0F, 1.0F, 1.0F}};

    // Geometry & glTF 2.0 surface controls
    FloatParam geometry_opacity{1.0F};
    bool geometry_thin_walled{false};
    TextureBinding normal_map{};
    TextureBinding coat_normal_map{};
    float normal_scale{1.0F};
    float coat_normal_scale{1.0F};
    TextureBinding occlusion_map{};
    float occlusion_strength{1.0F};
    AlphaMode alpha_mode{AlphaMode::Opaque};
    float alpha_cutoff{0.5F};
    bool double_sided{false};
    bool unlit{false};

    // Diffuse transmission (KHR_materials_diffuse_transmission)
    FloatParam diffuse_transmission_weight{0.0F};
    Vec3Param diffuse_transmission_color{Vec3{1.0F, 1.0F, 1.0F}};
};

struct AnimeShader {
    // Base & Multi-Band Cel Ramp
    Vec3Param base_color{Vec3{1.0F, 1.0F, 1.0F}};
    Vec3Param shadow_color{Vec3{0.42F, 0.38F, 0.52F}};
    FloatParam threshold{0.5F};
    FloatParam opacity{1.0F};
    Vec3Param deep_shadow_color{Vec3{0.22F, 0.19F, 0.30F}};
    float shadow_softness{0.04F};
    float deep_shadow_threshold{0.22F};
    TextureBinding ramp_texture{};
    TextureBinding sdf_face_shadow_map{};

    // SSS Terminator Bleed (Skin / Silk)
    Vec3 sss_color{1.0F, 0.35F, 0.22F};
    float sss_width{0.12F};
    float sss_intensity{0.35F};

    // Hybrid PBR Metal & Stylized Specular / Hair Angel Ring
    FloatParam metalness{0.0F};
    FloatParam roughness{0.35F};
    Vec3 specular_color{1.0F, 1.0F, 1.0F};
    float specular_intensity{0.45F};
    float specular_size{0.18F};
    float specular_softness{0.05F};
    bool enable_hair_angel_ring{};
    float hair_ring_shift{0.15F};
    float hair_ring_width{0.18F};

    // Fresnel Rim & Silhouette Ink Outline
    Vec3 rim_color{0.75F, 0.88F, 1.0F};
    float rim_intensity{0.65F};
    float rim_power{3.5F};
    float rim_threshold{0.45F};
    float rim_softness{0.08F};
    float rim_light_mask{0.6F};
    Vec3 outline_color{0.08F, 0.06F, 0.10F};
    float outline_width{0.18F};

    // Techwear Emission, MatCap, Normal Map & Ray-Traced GI Balance
    Vec3Param emission_color{Vec3{0.0F, 0.0F, 0.0F}};
    float emission_intensity{0.0F};
    TextureBinding matcap_texture{};
    float matcap_intensity{0.0F};
    TextureBinding normal_map{};
    float gi_receive_strength{0.35F};
    AlphaMode alpha_mode{AlphaMode::Opaque};
    float alpha_cutoff{0.5F};
    bool double_sided{false};
};

struct MaskedMixShader {
    Id surface_a{};
    Id surface_b{};
    FloatParam mask{0.5F};
};

struct CustomShader {
    Id program_id{};
    std::vector<std::byte> param_blob;
};

using ShaderVariant = std::variant<OpenPbrShader, AnimeShader, MaskedMixShader, CustomShader>;

struct SurfaceShaderAsset {
    Id id{};
    ShaderVariant surface;
};

enum class VolumeKind : std::uint8_t {
    Homogeneous,
    Heterogeneous,
};

struct VolumeArtAsset {
    Id id{};
    VolumeKind kind{VolumeKind::Homogeneous};
    Id volume_resource_id{};
    Vec3 scatter_color{1.0F, 1.0F, 1.0F};
    Vec3 absorption_color{};
    float density{1.0F};
    float anisotropy_g{};

    // Fire / Blackbody Emission
    float emission_intensity{0.0F};
    Vec3 emission_color{1.0F, 0.45F, 0.10F};
    bool use_blackbody_temperature{false};
    float temperature_scale{2800.0F};
    float temperature_offset{800.0F};
    Id temperature_resource_id{};

    // Procedural Mist / Smoke / Cloud Detail & Multi-Scatter
    float noise_strength{0.0F};
    float noise_scale{2.0F};
    std::uint32_t noise_octaves{3};
    float height_falloff{0.0F};
    float base_height{0.0F};
    float multi_scatter_boost{0.25F};
    float phase_rayleigh_weight{0.0F};
};

struct SurfaceModifierAsset {
    Id id{};
    TextureBinding height_map{};
    float displacement_scale{};
    float bump_strength{1.0F};
    bool enable_opacity_micromap{};
};

enum class DynamicEffectKind : std::uint8_t {
    MotionBlur,
    LongExposureTrail,
    StrobeGhosting,
    TemporalPersistence,
    CustomTemporal,
};

enum class ShutterCurve : std::uint8_t {
    Box,
    Triangle,
    Smooth,
    Custom,
};

struct DynamicEffectAsset {
    Id id{};
    DynamicEffectKind kind{DynamicEffectKind::MotionBlur};
    bool enabled{};
    ShutterCurve shutter_curve{ShutterCurve::Box};
    float time_scale{1.0F};
    float window_duration{0.5F};
    float temporal_decay{};
    float history_feedback{};
    std::uint32_t strobe_count{1};
    Id custom_program_id{};
};

struct ArtProfile {
    Id id{};
    Id surface_id{};
    Id volume_id{};
    Id modifier_id{};
    std::vector<Id> effect_ids;
};

struct ArtPool {
    std::vector<ArtProfile> profiles;
    std::vector<SurfaceShaderAsset> surfaces;
    std::vector<VolumeArtAsset> volumes;
    std::vector<SurfaceModifierAsset> modifiers;
    std::vector<DynamicEffectAsset> effects;
};

// ---------------------------------------------------------------------------
// ResourceArtBinding
// ---------------------------------------------------------------------------

struct MeshSlice {
    std::uint32_t first_triangle{};
    std::uint32_t triangle_count{};
    Id art_profile_id{};
};

struct CurveSlice {
    std::uint32_t first_strand{};
    std::uint32_t strand_count{};
    Id art_profile_id{};
};

struct MeshBinding {
    Id mesh_id{};
    std::vector<MeshSlice> slices;
};

struct CurveBinding {
    Id curve_id{};
    std::vector<CurveSlice> slices;
};

struct VolumeInstance {
    Id volume_id{};
    Id art_profile_id{};
};

struct ProceduralInstance {
    Id program_id{};
    Vec3 bounds_min{};
    Vec3 bounds_max{};
    std::vector<std::byte> geom_params;
    Id art_profile_id{};
};

using InstanceTarget = std::variant<MeshBinding, CurveBinding, VolumeInstance, ProceduralInstance>;

struct RenderInstanceVisibility {
    bool cast_shadow{true};
    bool visible_to_camera{true};
    bool visible_to_diffuse{true};
    bool visible_to_glossy{true};
    bool visible_to_transmission{true};
    bool visible_to_volume{true};
    bool is_shadow_catcher{};
};

struct RenderInstance {
    Id id{};
    InstanceTarget target;
    Mat4 transform_row_major{};
    std::optional<Mat4> end_transform_row_major{};
    RenderInstanceVisibility visibility{};
    std::uint32_t object_id_aov{};
};

struct ResourceArtBinding {
    std::vector<RenderInstance> instances;
};

// ---------------------------------------------------------------------------
// LightPool
// ---------------------------------------------------------------------------

enum class LightUnit : std::uint8_t {
    Radiant,
    Luminous,
    Nit,
    EV,
};

enum class AreaShape : std::uint8_t {
    Rectangle,
    Disk,
    Sphere,
    Cylinder,
};

struct PointLight {
    float radius{};
};

struct SpotLight {
    float radius{};
    float outer_angle{45.0F};
    float inner_blend{0.2F};
};

struct DirectionalLight {
    float angular_diameter{0.53F};
};

struct AreaLight {
    AreaShape shape{AreaShape::Rectangle};
    Vec2 size_xy{1.0F, 1.0F};
    float spread_angle{180.0F};
};

struct LaserLight {
    float beam_radius{0.01F};
    float divergence_angle{};
};

using LightShape = std::variant<PointLight, SpotLight, DirectionalLight, AreaLight, LaserLight>;

struct LightVisibility {
    bool cast_shadow{true};
    bool visible_to_camera{true};
    bool visible_to_diffuse{true};
    bool visible_to_glossy{true};
    bool visible_to_transmission{true};
    bool visible_to_volume{true};
};

struct Light {
    Id id{};
    LightShape shape;
    Mat4 transform_row_major{};
    std::optional<Mat4> end_transform_row_major{};
    Vec3 color{1.0F, 1.0F, 1.0F};
    float intensity{1.0F};
    LightUnit unit{LightUnit::Radiant};
    bool use_temperature{};
    float temperature_kelvin{6500.0F};
    bool normalize_by_area{true};
    Id texture_id{};
    Id ies_id{};
    bool enable_mis{true};
    LightVisibility visibility{};
    std::uint32_t light_group_aov{};
};

struct LightPool {
    std::vector<Light> lights;
};

// ---------------------------------------------------------------------------
// SceneData, Error, Async Synchronization, and Renderer Declarations
// ---------------------------------------------------------------------------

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

enum class PixelFilterKind : std::uint8_t {
    Box,
    Gaussian,
    Mitchell,
    BlackmanHarris,
};

enum class AntiAliasingMode : std::uint8_t {
    Off,
    SubpixelFis,
    ModernHybrid,
};

struct AntiAliasingSettings {
    AntiAliasingMode mode{AntiAliasingMode::ModernHybrid};
    PixelFilterKind pixel_filter{PixelFilterKind::BlackmanHarris};
    float filter_width{1.5F};
    bool enable_blue_noise{true};
    bool enable_ray_cones{true};
    float mip_bias{0.0F};
    bool enable_roughness_aa{true};
};

struct SceneData {
    SceneSettings scene_settings{};
    ResourcePool resource_pool{};
    ArtPool art_pool{};
    ResourceArtBinding binding{};
    LightPool light_pool{};
    RenderSettings render_settings{};
    AntiAliasingSettings anti_aliasing{};
};

enum class ErrorCode : std::uint8_t {
    InvalidScene,
    DuplicateId,
    MissingReference,
    InvalidBinding,
    EmptyArtData,
};

struct Error {
    ErrorCode code;
    std::string_view message;
};

using StatusResult = std::expected<void, Error>;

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
    [[nodiscard]] StatusResult copy_to_host(void* dst, std::size_t size_bytes) const;

private:
    friend class OptixRenderer;
    struct State;
    std::shared_ptr<State> state_;
};

using RenderResult = std::expected<RenderReceipt, Error>;

class OptixRenderer {
public:
    explicit OptixRenderer(std::string optix_ir_path = {});
    OptixRenderer(const OptixRenderer&) = delete;
    OptixRenderer& operator=(const OptixRenderer&) = delete;
    ~OptixRenderer();

    [[nodiscard]] RenderResult render_async(
        const SceneData& scene,
        const RenderSync& sync = {});

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

[[nodiscard]] StatusResult validate_scene(const SceneData& scene);

struct GltfLoadOptions {
    bool load_animations_first_frame{true};
    std::optional<float> animation_time_seconds{};
    bool generate_tangents_if_missing{true};
    bool load_cameras{true};
    bool load_lights{true};
};

using SceneLoadResult = std::expected<SceneData, Error>;

[[nodiscard]] SceneLoadResult load_gltf_file(
    std::string_view path,
    const GltfLoadOptions& options = {});

[[nodiscard]] SceneLoadResult load_gltf_memory(
    std::span<const std::byte> bytes,
    std::string_view base_dir = {},
    const GltfLoadOptions& options = {});

} // namespace vortex
