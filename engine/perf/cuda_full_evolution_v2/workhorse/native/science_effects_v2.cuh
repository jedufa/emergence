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

// Epoch 5 simulation-only addressing. Retain all 64 bits of each
// component and reserve the first two counter words for the subject.
constexpr std::uint64_t kRngEpoch = 5;

EIEL_EFFECT_HD constexpr std::uint64_t splitmix64(std::uint64_t value) {
    value += 0x9e3779b97f4a7c15ULL;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

EIEL_EFFECT_HD constexpr std::uint64_t tick_key(
    std::uint64_t seed, std::uint64_t world_uid, std::uint64_t absolute_tick
) {
    const auto seeded = splitmix64(seed ^ splitmix64(kRngEpoch << 32));
    return splitmix64(absolute_tick ^ splitmix64(world_uid ^ seeded));
}

EIEL_EFFECT_HD constexpr std::uint64_t address(
    std::uint64_t domain, std::uint64_t operation, std::uint64_t draw
) {
    return domain ^ splitmix64(draw ^ splitmix64(operation));
}

// All committed frontiers are representable without wrapping.
EIEL_EFFECT_HD constexpr bool fits_u64(std::uint64_t next, std::uint64_t amount) {
    return amount <= UINT64_MAX - next;
}

// Revision 5 uses both corrections for ordinary execution (mask zero).
// A nonzero research mask remains an explicit ablation of all omitted laws.
constexpr unsigned kDefault = kDelayCharge | kPatchGrowth;
EIEL_EFFECT_HD constexpr unsigned effective_mask(unsigned requested) {
    return requested ? requested : kDefault;
}

EIEL_EFFECT_HD constexpr int ordinary_locus(std::uint32_t draw, unsigned threshold) {
    return (draw & 0xffffu) < threshold ? static_cast<int>((draw >> 16u) & 31u) : -1;
}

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
