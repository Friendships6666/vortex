#pragma once

#include <cstdint>

namespace vortex::device {

struct LaunchParams {
    std::uint64_t traversable{};
    std::uint64_t output{};
    std::uint32_t width{};
    std::uint32_t height{};
    float base_color[3]{0.8F, 0.3F, 0.1F};
    float roughness{0.45F};
};

} // namespace vortex::device
