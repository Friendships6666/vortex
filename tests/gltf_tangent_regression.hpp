// Included by gltf_test.cpp after importing vortex and configuring stb_image_write.
namespace {
std::vector<std::byte> tangent_fixture(bool authored) {
    // Identical surface and UVs, but opposite UV orientation on the two triangles.
    // The indexed version deliberately shares the two seam vertices.
    constexpr float pos[][3] = {{0,0,0}, {1,0,0}, {0,1,0}, {-1,0,0}};
    constexpr float uv[][2] = {{0,0}, {1,0}, {0,1}, {1,0}};
    constexpr unsigned corners[] = {0,1,2,0,2,3};
    constexpr float normal[3] = {0,0,1};
    constexpr std::uint8_t nmap[] = {148,225,208,255};
    std::vector<std::byte> data;
    const auto append = [](auto& out, const void* p, std::size_t n) {
        const auto* start = static_cast<const std::byte*>(p);
        out.insert(out.end(), start, start+n);
    };
    std::string views;
    const auto view = [&](std::size_t start) {
        if (!views.empty()) views += ',';
        views += "{\"buffer\":0,\"byteOffset\":" + std::to_string(start) +
            ",\"byteLength\":" + std::to_string(data.size() - start) + '}';
        while (data.size() % 4 != 0) data.push_back(std::byte{});
    };
    const unsigned count = authored ? 6 : 4;
    const auto vertex = [&](unsigned i) { return authored ? corners[i] : i; };
    for (unsigned i=0; i<count; ++i) append(data,pos[vertex(i)],sizeof(pos[0]));
    view(0);
    auto off = data.size();
    for (unsigned i=0; i<count; ++i) append(data,normal,sizeof(normal));
    view(off);
    off = data.size();
    for (unsigned i=0; i<count; ++i) append(data,uv[vertex(i)],sizeof(uv[0]));
    view(off);
    off = data.size();
    for (unsigned i=0; i<6; ++i) {
        const auto index = static_cast<std::uint16_t>(authored ? i : corners[i]);
        append(data,&index,sizeof(index));
    }
    view(off);
    off = data.size();
    if (!stbi_write_png_to_func([](void* dst, void* ptr, int n) {
            auto& out = *static_cast<std::vector<std::byte>*>(dst);
            const auto* p = static_cast<const std::byte*>(ptr);
            out.insert(out.end(),p,p+n);
        }, &data, 1, 1, 4, nmap, 4)) return {};
    view(off);
    if (authored) {
        off = data.size();
        for (unsigned i=0; i<6; ++i) {
            const float s = i < 3 ? 1.0F : -1.0F;
            const float tangent[] = {s,0,0,-s};
            append(data,tangent,sizeof(tangent));
        }
        view(off);
    }
    const auto accessor = [count](int index, const char* type, const char* extra = "") {
        return "{\"bufferView\":" + std::to_string(index) + ",\"componentType\":5126,\"count\":" +
            std::to_string(count) + ",\"type\":\"" + type + '"' + extra + '}';
    };
    std::string json = "{\"asset\":{\"version\":\"2.0\"},\"scene\":0,\"scenes\":[{\"nodes\":[0]}],"
        "\"nodes\":[{\"mesh\":0}],\"buffers\":[{\"byteLength\":" + std::to_string(data.size()) +
        "}],\"bufferViews\":[" + views + "],\"accessors\":[" +
        accessor(0,"VEC3",",\"min\":[-1,0,0],\"max\":[1,1,0]") + ',' + accessor(1,"VEC3") + ',' + accessor(2,"VEC2") +
        ",{\"bufferView\":3,\"componentType\":5123,\"count\":6,\"type\":\"SCALAR\"}" +
        (authored ? ',' + accessor(5,"VEC4") : "") +
        "],\"images\":[{\"bufferView\":4,\"mimeType\":\"image/png\"}],\"textures\":[{\"source\":0}],"
        "\"materials\":[{\"normalTexture\":{\"index\":0},\"pbrMetallicRoughness\":{\"metallicFactor\":0}}],"
        "\"meshes\":[{\"primitives\":[{\"attributes\":{\"POSITION\":0,\"NORMAL\":1,\"TEXCOORD_0\":2" +
        (authored ? ",\"TANGENT\":4" : "") + "},\"indices\":3,\"material\":0}]}]}";
    while (json.size() % 4 != 0) json += ' ';
    std::vector<std::byte> glb;
    const auto u32 = [&](std::uint32_t x) {
        for (unsigned j=0; j<4; ++j) glb.push_back(static_cast<std::byte>((x >> (8*j)) & 255));
    };
    u32(0x46546c67); u32(2); u32(static_cast<std::uint32_t>(28 + json.size() + data.size()));
    u32(static_cast<std::uint32_t>(json.size())); u32(0x4e4f534a); append(glb,json.data(),json.size());
    u32(static_cast<std::uint32_t>(data.size())); u32(0x004e4942); append(glb,data.data(),data.size());
    return glb;
}

int test_gltf_tangents(vortex::OptixRenderer& renderer) {
    using namespace vortex;
    auto generated = load_gltf_memory(tangent_fixture(false));
    auto authored = load_gltf_memory(tangent_fixture(true));
    VORTEX_TEST_CHECK(generated && authored);
    VORTEX_TEST_CHECK(generated->resource_pool.meshes.size() == 1 && authored->resource_pool.meshes.size() == 1);
    const auto& g = generated->resource_pool.meshes.front();
    const auto& a = authored->resource_pool.meshes.front();
    VORTEX_TEST_CHECK(g.indices.size() == 6 && a.indices.size() == 6);
    VORTEX_TEST_CHECK(g.positions.size() == 6 && g.tangents.size() == 6 && a.tangents.size() == 6);
    VORTEX_TEST_CHECK(g.indices[0] != g.indices[3] && g.indices[2] != g.indices[4]);
    for (unsigned i=0; i<6; ++i) {
        const auto gt = g.tangents[g.indices[i]];
        const auto at = a.tangents[a.indices[i]];
        const float expected_x = i < 3 ? 1.0F : -1.0F;
        VORTEX_TEST_CHECK(at.x == expected_x && at.w == -expected_x);
        VORTEX_TEST_CHECK(std::abs(gt.x-at.x) < 1e-5F && std::abs(gt.y-at.y) < 1e-5F &&
                          std::abs(gt.z-at.z) < 1e-5F && gt.w == at.w);
        const auto gu = g.uv_sets[0][g.indices[i]], au = a.uv_sets[0][a.indices[i]];
        VORTEX_TEST_CHECK(gu.x == au.x && gu.y == au.y);
    }
    auto render = [&](SceneData& scene, float sx, auto& output) {
        scene.render_settings = {.width=128, .height=96, .spp=16};
        scene.scene_settings.denoiser.enabled = false;
        scene.scene_settings.camera.position = {0,0.35F,4};
        scene.scene_settings.camera.target = {0,0.35F,0};
        // Keep the default sky directional so the normal map affects the radiance.
        scene.binding.instances.front().transform_row_major = Mat4{{sx,0,0,0, 0,0.65F,0,0, 0,0,1.8F,0, 0,0,0,1}};
        auto receipt = renderer.render_async(scene);
        return receipt && receipt->copy_to_host(output.data(),output.size());
    };
    std::vector<std::uint8_t> lhs(128*96*4), rhs(lhs.size());
    for (const float sx : {1.25F, -1.25F}) {
        VORTEX_TEST_CHECK(render(*generated,sx,lhs) && render(*authored,sx,rhs));
        VORTEX_TEST_CHECK(!std::equal(lhs.begin(),lhs.begin()+4,lhs.begin()+(48*128+64)*4));
        const auto max_error = std::transform_reduce(lhs.begin(), lhs.end(), rhs.begin(), 0,
            [](int x,int y) { return std::max(x,y); }, [](int x,int y) { return std::abs(x-y); });
        std::cout << "[glTF tangent] scale x=" << sx << ": max RGBA8 delta=" << max_error << '\n';
        VORTEX_TEST_CHECK(max_error <= 1);
        if (std::getenv("VORTEX_TANGENT_TEST_PNG")) {
            const auto* path = sx > 0 ? "output/gltf_tangent_nonuniform.png" : "output/gltf_tangent_mirrored.png";
            VORTEX_TEST_CHECK(save_png(path, lhs, 128, 96));
        }
    }
    // Negative control: prove this rendering fixture actually responds to bitangent sign.
    for (auto& t : authored->resource_pool.meshes.front().tangents) t.w = -t.w;
    VORTEX_TEST_CHECK(render(*authored,-1.25F,rhs));
    const int flipped_delta = std::transform_reduce(lhs.begin(), lhs.end(), rhs.begin(), 0,
        [](int x,int y) { return std::max(x,y); }, [](int x,int y) { return std::abs(x-y); });
    std::cout << "[glTF tangent] reversed-sign negative control: max RGBA8 delta=" << flipped_delta << '\n';
    VORTEX_TEST_CHECK(flipped_delta > 8);
    return 0;
}

int test_hdri_alpha_interaction(vortex::OptixRenderer& renderer) {
    using namespace vortex;
    auto scene = load_gltf_memory(tangent_fixture(true));
    VORTEX_TEST_CHECK(scene);
    for (auto& surface : scene->art_pool.surfaces) {
        auto* shader = std::get_if<OpenPbrShader>(&surface.surface);
        VORTEX_TEST_CHECK(shader);
        shader->normal_map = {};
    }
    TextureAsset sky{.id = 99, .width = 8, .height = 4, .format = PixelFormat::RGBA32F,
                     .color_space = ColorSpace::Linear};
    const std::vector<float> texels(8 * 4 * 4, 1.0F);
    const auto* bytes = reinterpret_cast<const std::byte*>(texels.data());
    sky.pixels.assign(bytes, bytes + texels.size() * sizeof(float));
    scene->resource_pool.textures.push_back(std::move(sky));
    scene->scene_settings.environment = {.kind = EnvironmentKind::HdriMap, .hdri = {.texture_id = 99}};
    scene->scene_settings.denoiser.enabled = false;
    scene->scene_settings.camera.position = {0, 0.35F, 4};
    scene->scene_settings.camera.target = {0, 0.35F, 0};
    scene->scene_settings.integrator.bounces.max_bounces = 1;
    scene->scene_settings.integrator.clamping.clamp_indirect = 0.0F;
    scene->render_settings = {.width = 48, .height = 48, .spp = 64};
    std::vector<std::uint8_t> opaque(48 * 48 * 4), blend(opaque.size());
    auto render = [&](auto& pixels) {
        auto result = renderer.render_async(*scene);
        return result && result->copy_to_host(pixels.data(), pixels.size());
    };
    VORTEX_TEST_CHECK(render(opaque));
    const auto darkest = std::min_element(opaque.begin(), opaque.end());
    VORTEX_TEST_CHECK(*darkest > 0 && *darkest < opaque.front());
    // Unit coverage must be equivalent to opaque, even in the direct-only integrator.
    for (auto& surface : scene->art_pool.surfaces) {
        auto& shader = std::get<OpenPbrShader>(surface.surface);
        shader.alpha_mode = AlphaMode::Blend;
        shader.geometry_opacity = 1.0F;
    }
    VORTEX_TEST_CHECK(render(blend));
    VORTEX_TEST_CHECK(opaque == blend);
    return 0;
}
} // namespace
