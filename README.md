<p align="center">
  <img src="assets/vortex_logo.svg" alt="Vortex Logo" width="560" />
</p>

# Vortex

**Vortex** 是一个基于 **C++23 Module (`import vortex;`)** 的高性能无状态 GPU 路径追踪渲染引擎，底层基于 CUDA / OptiX，面向现代物理着色、二次元风格化渲染、体积渲染与实时 AI 重建管线设计。

## 核心特性

- **单一 C++23 模块接口**：仅需 `import vortex;` 即可使用，隐藏底层 CUDA / OptiX 实现细节，不向用户侧暴露 NVIDIA 私有 SDK 头文件。
- **无状态渲染与全自动 Epoch GC 资源池**：内部自动缓存几何体、MIP 金字塔纹理、NanoVDB 体积与着色器资源，并按代自动淘汰释放显存。
- **异步渲染与信号量同步**：支持 CUDA Event / Vulkan 外部内存与信号量语义，直接输出 GPU 显存图像句柄。
- **双着色管线**：
  - **OpenPBR**：完整支持金属、介质折射、次表面散射、清漆、薄膜干涉与体积吸收（对齐 glTF 2.0 扩展）。
  - **Anime**：面向高质量二次元渲染的风格化着色器（阶梯阴影、边缘高光、渐变贴图）。
- **物理天空与体积渲染**：内置 Nishita 物理天空、HDRI 环境贴图与 NanoVDB 异质/同质体积散射。
- **现代抗锯齿与降噪**：集成时空蓝噪波 + Owen-Scrambled Sobol、Blackman-Harris FIS、Ray Cones + `tex2DLod` MIP 纹理抗锯齿，以及 OptiX AI 降噪与 DLSS / Ray Reconstruction 管线。
- **glTF 2.0 加载**：内置 `cgltf` + `mikktspace` 转换接口，可将 `.glb/.gltf` 直接转为可编辑的 `SceneData`。

## 构建与测试

> **注意**：本仓库不包含 NVIDIA 私有 SDK（如 OptiX SDK）。构建前请将 OptiX SDK 头文件放置于本地 `third_party/optix-dev/`（或通过 CMake 指定路径）。

```bash
cmake -B build-cuda -G Ninja
cmake --build build-cuda -j$(nproc)
ctest --test-dir build-cuda --output-on-failure
```

## 最小示例

```cpp
import vortex;

int main() {
    vortex::SceneData scene{};
    scene.render_settings.width = 1280;
    scene.render_settings.height = 720;
    scene.render_settings.spp = 64;
    // 配置场景资源与相机后调用异步渲染接口
    return 0;
}
```
