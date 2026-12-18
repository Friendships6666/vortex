#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

namespace vortex {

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
// Texture & Art Parameter Primitives
// ---------------------------------------------------------------------------

struct TextureBinding {
    Id texture_id{};
    std::uint8_t uv_set{};
    std::uint8_t channel{};
    Vec2 uv_scale{1.0F, 1.0F};
    Vec2 uv_offset{};
    float uv_rotation{};
};

template <typename T>
using ArtParam = std::variant<T, TextureBinding>;

// ---------------------------------------------------------------------------
// SceneSettings: Camera, Environment, Integrator, Denoiser, DLSS
// ---------------------------------------------------------------------------

enum class CameraProjection : std::uint8_t {
    Perspective,
    Orthographic,
    Equirectangular,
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
    float radial_k1{};
    float radial_k2{};
    float anamorphic_squeeze{1.0F};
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
    float near_clip{0.01F};
    float far_clip{10000.0F};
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
};

enum class NeuralPrecision : std::uint8_t {
    FP16,
    BF16,
    FP8,
    INT8,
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

struct SceneDlss {
    bool enabled{};
    DlssMode mode{DlssMode::Off};
    DlssQuality quality{DlssQuality::Quality};
    bool reset_history{};
    DlssTemporalInputs temporal{};
    DlssRayReconGuides ray_recon_guides{};
    DlssControls controls{};
    DlssNeuralRendering neural_rendering{};
};

struct SceneSettings {
    SceneCamera camera{};
    SceneDenoiser denoiser{};
    SceneDlss dlss{};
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
    ArtParam<Vec3> base_color{Vec3{1.0F, 1.0F, 1.0F}};
    ArtParam<float> metalness{0.0F};
    ArtParam<float> roughness{0.5F};
    ArtParam<float> specular_level{0.5F};
    ArtParam<float> transmission_weight{0.0F};
    ArtParam<float> coat_weight{0.0F};
    ArtParam<float> coat_roughness{0.03F};
    ArtParam<Vec3> emission_color{Vec3{1.0F, 1.0F, 1.0F}};
    ArtParam<float> emission_strength{0.0F};
    ArtParam<float> opacity{1.0F};
    TextureBinding normal_map{};
};

struct AnimeShader {
    ArtParam<Vec3> base_color{Vec3{1.0F, 1.0F, 1.0F}};
    ArtParam<Vec3> shadow_color{Vec3{0.2F, 0.2F, 0.2F}};
    ArtParam<float> threshold{0.5F};
    ArtParam<float> opacity{1.0F};
};

struct MaskedMixShader {
    Id surface_a{};
    Id surface_b{};
    ArtParam<float> mask{0.5F};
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
// SceneData & Renderer
// ---------------------------------------------------------------------------

struct SceneData {
    SceneSettings scene_settings{};
    ResourcePool resource_pool{};
    ArtPool art_pool{};
    ResourceArtBinding binding{};
    LightPool light_pool{};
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

template <typename T>
using Result = std::expected<T, Error>;

class Renderer {
public:
    Renderer() = default;
    Renderer(const Renderer&) = delete;
    Renderer& operator=(const Renderer&) = delete;
    ~Renderer() = default;
    [[nodiscard]] Result<void> submit(const SceneData& scene);
};

[[nodiscard]] Result<void> validate_scene(const SceneData& scene);

} // namespace vortex
