// Common W32 study setup. One row, ordinary public RNG subject 1.
#pragma once
#include "../../engine/perf/cuda_full_evolution_v2/native/serial_host_v1.hpp"
#include <cassert>
#include <array>
#include <numeric>

namespace {
struct World {
    alignas(64) std::uint8_t row[kStateBytes]{};
    alignas(64) std::uint8_t scratch[kReferenceScratchBytes]{};
    LifecycleEventRow events[kEventRowsPerTick]{};
    std::int32_t count{};

    explicit World(unsigned seed, int cut = 32, int margin = 32) {
        const std::int64_t uid = 1;
        initialize_kernel(row, sizeof(row), &uid, seed, 0, nullptr, 0);
        std::mt19937 placement(seed + 808001u);
        std::array<int, kSites> order{};
        std::iota(order.begin(), order.end(), 0);
        for (int j = kSites - 1; j > 0; --j) std::swap(order[j], order[placement() % (j + 1)]);
        auto* occupancy = field<std::uint16_t>(row, kOccupancyOffset);
        std::fill_n(occupancy, kSites, kEmpty);
        auto* position = field<std::uint16_t>(row, kPositionOffset);
        auto* genes = field<std::int8_t>(row, kPolicyAllelesOffset);
        auto* traits = field<std::int16_t>(row, kTraitAllelesOffset);
        assert(cut >= 8 && cut <= 128 && cut % 8 == 0);
        for (int j = 0; j < kInitialPopulation; ++j) {
            position[j] = order[j];
            occupancy[order[j]] = j;
            for (int h = 0; h < 2; ++h) {
                for (int l = 0; l < kPolicyLoci; ++l) {
                    int value = 0;
                    if (l > 0 && l < kActions) value = -margin;
                    if (l == 5) value = cut / 8 - 16;
                    if (l == 12) value = -32;
                    genes[policy_allele_index(h, l, j)] = value;
                }
                for (int l = 1; l < kTraitLoci; ++l) traits[trait_allele_index(h,l,j)] = 0;
            }
            express_genome(row,j);
        }
    }

    auto* header() { return field<std::uint64_t>(row, kHeaderOffset); }
    bool alive(int j) const { return is_alive(field<std::uint32_t>(row, kAliveWordsOffset), j); }
    auto* ids() { return field<std::uint64_t>(row, kAgentIdOffset); }
    auto* positions() { return field<std::uint16_t>(row, kPositionOffset); }
    void step(std::uint64_t mask, int minimum = 30, const int* offsets = nullptr,
              const std::uint8_t* spoiled = nullptr, int* actions = nullptr) {
        const auto before = header()[kNextAbsoluteTick];
        advance_reference_kernel(row, sizeof(row), scratch, sizeof(scratch), events,
            kEventRowsPerTick, &count, 1, mask, minimum, offsets, spoiled, actions);
        assert(header()[kStatus] == 0 && header()[kNextAbsoluteTick] == before + 1);
        assert(header()[kActiveCount] + header()[kDeathCount] ==
               kInitialPopulation + header()[kBirthCount]);
    }
};
}  // namespace
