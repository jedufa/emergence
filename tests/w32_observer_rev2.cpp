// I/O adapter for the independent W32 physiology model. No expected values here.
#include "../engine/perf/cuda_full_evolution_v2/native/serial_host_rev2.hpp"
#include <array>
#include <iostream>

int main() {
    int count, ticks, growth, multiplier, movement, uptake;
    if (!(std::cin >> count >> ticks >> growth >> multiplier >> movement >> uptake)
        || count < 1 || count > kCapacity || ticks <= 0) return 1;
    const std::int64_t uid = 71;
    std::array<std::int64_t, kScienceWorldControlWidthV1> controls{
        kCompassOccupancy | kPatch | kEed, 0, 1, 96, 0, growth, 0, multiplier, movement,
        uptake, 1, 24, 5, 100, 30, 0, 7, 13, 23, 29, 31, 37};
    alignas(8) std::uint8_t row[kStateBytes]{};
    alignas(8) std::uint8_t scratch[kReferenceScratchBytes]{};
    initialize_kernel(row, sizeof(row), &uid, 0, 0, controls.data(), controls.size());
    auto* header = field<std::uint64_t>(row, kHeaderOffset);
    std::fill(row + kOccupancyOffset, row + kStateBytes, 0);
    header[kActiveCount] = count;
    header[kJungleActiveCount] = 0;
    auto* alive = field<std::uint32_t>(row, kAliveWordsOffset);
    auto* occupants = field<std::uint16_t>(row, kOccupancyOffset);
    auto* position = field<std::uint16_t>(row, kPositionOffset);
    auto* energy = field<std::int16_t>(row, kEnergyOffset);
    auto* health = field<std::int16_t>(row, kHealthOffset);
    auto* age = field<std::uint16_t>(row, kAgeOffset);
    constexpr int fields[] = {kResourceOffset, kWasteOffset, kScentOffset,
                              kEedPendingOffset, kEedImpactOffset};
    int value;
    for (int site = 0; site < kSites; ++site) {
        occupants[site] = kEmpty;
        std::cin >> value;
        field<std::uint8_t>(row, kTerrainOffset)[site] = value;
        for (auto offset : fields) std::cin >> field<std::uint16_t>(row, offset)[site];
    }
    for (int s = 0; s < count; ++s) {
        std::cin >> field<std::uint64_t>(row, kAgentIdOffset)[s]
                 >> position[s] >> energy[s] >> health[s] >> age[s];
        if (!std::cin || position[s] >= kSites || occupants[position[s]] != kEmpty) return 2;
        set_alive(alive, s);
        occupants[position[s]] = s;
        for (int h = 0; h < 2; ++h) {
            for (int j = 0; j < kPolicyLoci; ++j) {
                std::cin >> value;
                field<std::int8_t>(row, kPolicyAllelesOffset)[policy_allele_index(h,j,s)] = value;
            }
            for (int j = 0; j < kTraitLoci; ++j) {
                std::cin >> field<std::int16_t>(row, kTraitAllelesOffset)[trait_allele_index(h,j,s)];
            }
        }
        express_genome(row, s);
    }
    if (!std::cin) return 3;
    std::vector<LifecycleEventRow> events(kEventRowsPerTick);
    for (int tick = 0; tick < ticks; ++tick) {
        std::int32_t n = 0;
        int actions[kCapacity];
        std::fill(actions, actions + kCapacity, -1);
        advance_reference_kernel(row, sizeof(row), scratch, sizeof(scratch), events.data(),
            events.size(), &n, 1, 0, controls.data(), 100, nullptr, nullptr, actions);
        if (header[kStatus] != 0) return 4;
        std::cout << header[kNextAbsoluteTick] << ' ' << header[kActiveCount] << ' ' << n << '\n';
        for (int s = 0; s < count; ++s) {
            std::cout << actions[s] << ' ' << position[s] << ' ' << energy[s]
                      << ' ' << health[s] << ' ' << age[s] << ' ' << is_alive(alive,s) << '\n';
        }
        for (int site = 0; site < kSites; ++site) {
            std::cout << (occupants[site] == kEmpty ? -1 : int(occupants[site]));
            for (auto offset : fields) std::cout << ' ' << field<std::uint16_t>(row, offset)[site];
            std::cout << '\n';
        }
    }
}
