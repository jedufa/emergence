#ifndef EIEL_EED_RESOURCE_AXIS_V1_HPP_
#define EIEL_EED_RESOURCE_AXIS_V1_HPP_

#include <cstdint>

namespace eiel::eed_resource_impact_native_v1 {

// Matches patch_world.eed_fixed_resource_axis. The symmetric treatment belongs
// to the world's local occupant slot, independent of tile or batch position.
#if defined(__CUDACC__)
__host__ __device__
#endif
inline constexpr float fixed_axis_v1(std::int32_t mode, std::int64_t local_slot) {
    if (mode == 0) return 0.0F;
    if (mode == 1) return 1.0F;
    if (mode == 2) return -1.0F;
    return local_slot % 2 == 0 ? 1.0F : -1.0F;
}

}  // namespace eiel::eed_resource_impact_native_v1
#endif
