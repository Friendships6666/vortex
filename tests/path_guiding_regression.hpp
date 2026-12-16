// Included by gltf_test.cpp after tangent_fixture and VORTEX_TEST_CHECK.
namespace {
int test_path_guiding_furnace(vortex::OptixRenderer& renderer) {
    using namespace vortex;
    auto scene = load_gltf_memory(tangent_fixture(true));
    VORTEX_TEST_CHECK(scene);
    for (auto& surface : scene->art_pool.surfaces) {
        auto& shader = std::get<OpenPbrShader>(surface.surface);
        shader.base_color = Vec3{0.5F, 0.5F, 0.5F};
        shader.base_metalness = 0.0F;
        shader.specular_weight = 0.0F;
        shader.specular_roughness = 1.0F;
        shader.normal_map = {};
    }

    constexpr unsigned size = 32;
    scene->render_settings = {.width = size, .height = size, .spp = 256};
    auto& settings = scene->scene_settings;
    settings.camera.position = {0.25F, 0.25F, 2.0F};
    settings.camera.target = {0.25F, 0.25F, 0.0F};
    settings.camera.vertical_fov = 6.0F;
    settings.denoiser.enabled = false;
    settings.environment = {.kind = EnvironmentKind::ConstantColor, .background_color = {1, 1, 1},
                            .hdri = {.enable_mis = false}};
    settings.integrator.bounces.max_bounces = 2;
    settings.integrator.clamping.clamp_indirect = 0.0F;
    settings.integrator.acceleration.enable_ser = false;
    settings.integrator.acceleration.enable_nrc = false;

    auto render_mean = [&](bool guided) -> double {
        settings.integrator.acceleration.enable_path_guiding = guided;
        std::vector<std::uint8_t> pixels(size * size * 4);
        auto receipt = renderer.render_async(*scene);
        if (!receipt || !receipt->copy_to_host(pixels.data(), pixels.size())) return -1.0;
        double sum = 0.0;
        for (std::size_t i = 0; i < pixels.size(); i += 4)
            sum += pixels[i] + pixels[i+1] + pixels[i+2];
        return sum / (3.0 * size * size);
    };
    const double baseline = render_mean(false);
    const double guided = render_mean(true);
    std::cout << "[Path guiding furnace] unguided RGB8=" << baseline << ", guided RGB8=" << guided << '\n';
    VORTEX_TEST_CHECK(baseline > 50.0 && baseline < 240.0);
    VORTEX_TEST_CHECK(std::abs(guided - baseline) <= 3.0);
    return 0;
}
} // namespace
