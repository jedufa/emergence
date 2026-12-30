#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

// The diagnostic C ABI uses pointer/count pairs. Validate all derived extents
// before pointer arithmetic. Callers still own the declared buffer capacities.
namespace cxxcore {

inline bool valid_extent(std::int64_t n, std::int64_t ticks,
                         std::int64_t height, std::int64_t width, std::int64_t pos_len) {
    constexpr auto max_index = std::numeric_limits<std::int32_t>::max();
    constexpr auto max_size = std::numeric_limits<std::ptrdiff_t>::max();
    return n >= 0 && n <= max_index && pos_len > 0 && n <= pos_len
        && pos_len <= max_size / 4 && n <= max_size / 64
        && ticks >= 0 && (n == 0 || ticks <= max_size / 4 / n)
        && height > 0 && width > 0 && height <= max_index && width <= max_index
        && height <= max_size / 4 / width;
}

inline void retire(std::int32_t aid, std::int32_t y, std::int32_t x,
                   std::int64_t width, std::vector<std::int32_t>& occupancy) {
    auto& cell = occupancy[static_cast<std::int64_t>(y) * width + x];
    if (cell == aid) cell = -1;
}

// No births or slot reuse occur within these diagnostic loops. Preserve the
// last reported position for a dead row, but release its occupancy at death.
inline bool initialize_rows(
    const std::int32_t* ids, const float* energy, const float* health,
    std::int64_t height, std::int64_t width, std::int64_t pos_len,
    const std::vector<std::int32_t>& pos_y, const std::vector<std::int32_t>& pos_x,
    const std::vector<std::int64_t>& order, std::vector<std::int32_t>& occupancy,
    std::vector<std::uint8_t>& died
) {
    std::int32_t prior = -1;
    for (const auto i : order) {
        const auto id = ids[i];
        if (id < 0 || id >= pos_len || id == prior) return false;
        prior = id;
        const auto y = pos_y[id];
        const auto x = pos_x[id];
        died[i] = energy[i] <= 0.0f || health[i] <= 0.0f;
        if (died[i] && y == -1 && x == -1) continue;
        if (y < 0 || y >= height || x < 0 || x >= width) return false;
        if (died[i]) retire(id, y, x, width, occupancy);
    }
    return true;
}

}  // namespace cxxcore
