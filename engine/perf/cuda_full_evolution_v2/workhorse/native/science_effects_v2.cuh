#pragma once

// Integer laws shared by the CUDA kernels and the host regression fixture.
#include <cstdint>

#ifdef __CUDACC__
#define EIEL_EFFECT_HD __host__ __device__
#else
#define EIEL_EFFECT_HD
#endif

namespace workhorse_effects_v2 {

constexpr unsigned kMutationTarget = 1u;
constexpr unsigned kDelayCharge = 2u;
constexpr unsigned kPatchGrowth = 4u;
constexpr unsigned kAll = kMutationTarget | kDelayCharge | kPatchGrowth;

// Preserve the expected fractional effect even when the signal is below one.
// Requires a fresh draw for this effect. Exact multiples never round up.
EIEL_EFFECT_HD constexpr unsigned round_q16(std::uint64_t value, std::uint32_t draw) {
    return static_cast<unsigned>(value >> 16) + ((draw & 65535u) < (value & 65535u));
}

// One delayed unit costs 1/8 in expectation. Share the charge between the
// health and energy ledgers so an exposure cannot differ between them.
EIEL_EFFECT_HD constexpr unsigned delayed_charge(unsigned amount, std::uint32_t draw) {
    return round_q16(static_cast<std::uint64_t>(amount) << 13, draw);
}

struct Target {
    unsigned locus;
    unsigned copy;
    unsigned bit;
};

EIEL_EFFECT_HD constexpr Target mutation_target(std::uint32_t draw) {
    return {draw & 31u, (draw >> 5) & 1u, (draw >> 6) & 7u};
}

}  // namespace workhorse_effects_v2
#undef EIEL_EFFECT_HD
