#pragma once

#include <cstddef>
#include <cstdint>

namespace eiel::wdl::native_v1 {

// Host and device use the same unsigned site projection and footprint.
// The ABI stays v1. The dropout algorithm is static_site_splitmix64_v2.
#if defined(__CUDACC__)
#define EIEL_WDL_HD __host__ __device__
#else
#define EIEL_WDL_HD
#endif

EIEL_WDL_HD inline constexpr std::uint64_t mix_v2(std::uint64_t value) noexcept {
    value = (value ^ (value >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    value = (value ^ (value >> 27)) * UINT64_C(0x94D049BB133111EB);
    return value ^ (value >> 31);
}

EIEL_WDL_HD inline constexpr std::uint32_t dropout_code_v2(
    std::int64_t seed, std::int32_t y, std::int32_t x
) noexcept {
    const auto key = mix_v2(static_cast<std::uint64_t>(seed) + UINT64_C(0x9E3779B97F4A7C15));
    const auto cell = (static_cast<std::uint64_t>(static_cast<std::uint32_t>(y)) << 32)
        | static_cast<std::uint32_t>(x);
    return static_cast<std::uint32_t>(mix_v2(key ^ cell) >> 32);
}

EIEL_WDL_HD inline constexpr std::int32_t footprint_end(
    std::int32_t center, std::int32_t radius, std::int32_t extent
) noexcept {
    const std::int64_t end = static_cast<std::int64_t>(center) + radius + 1;
    return end < extent ? static_cast<std::int32_t>(end) : extent;
}

inline constexpr std::size_t kCheckpointHeaderBytes = 32;
inline constexpr std::size_t kCheckpointCellBytes = 29;
EIEL_WDL_HD inline constexpr bool geometry_fits(std::int32_t height, std::int32_t width) noexcept {
    return height > 0 && width > 0
        && static_cast<std::uint64_t>(height) * static_cast<std::uint64_t>(width)
            <= (SIZE_MAX - kCheckpointHeaderBytes) / kCheckpointCellBytes;
}

#undef EIEL_WDL_HD

}  // namespace eiel::wdl::native_v1
