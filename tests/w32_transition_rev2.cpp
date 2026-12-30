// Exercise the shared science transition without CUDA or a prebuilt extension.
#include "../engine/perf/cuda_full_evolution_v2/native/serial_host_rev2.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <iostream>

namespace {
using Controls = std::array<std::int64_t, kScienceWorldControlWidthV1>;
constexpr Controls defaults{7935, 2048, 1, 96, 63, 1, 3, 52429, 1, 4, 1,
    24, 5, 100, 30, 0, 7, 13, 23, 29, 31, 37};
struct World {
    alignas(8) std::array<std::uint8_t, kStateBytes> state{};

    explicit World(const Controls& controls = defaults, std::int64_t uid = 71) {
        initialize_kernel(state.data(), kStateBytes, &uid, 0, 0,
                          controls.data(), controls.size());
    }
    template<typename T>
    T* at(int offset) { return field<T>(state.data(), offset); }
    std::uint64_t* header() { return at<std::uint64_t>(kHeaderOffset); }

    void advance(const Controls& controls, int ticks = 1) {
        alignas(8) std::uint8_t scratch[kReferenceScratchBytes]{};
        std::vector<LifecycleEventRow> events(kEventRowsPerTick * ticks);
        std::int32_t count = 0;
        advance_reference_kernel(state.data(), kStateBytes, scratch, kReferenceScratchBytes,
            events.data(), events.size(), &count, ticks, 0, controls.data());
        assert(header()[kStatus] == 0);
    }
};

void controls_and_rounding() {
    const uint2 key = make_uint2(29, 13);
    for (unsigned bound : {1u, 2u, 3u, 5u, 25u, 97u, 65535u, 65536u}) {
        const auto retry = counter_rng32(key, kDomainInitialPolicy | (1ull << 62), 7, 3, 0);
        const auto cutoff = static_cast<unsigned>((1ull << 32) % bound);
        assert(retry >= cutoff && retry * bound >= cutoff);
        for (auto draw : {0u, cutoff, bound, UINT32_MAX}) {
            const auto mod_input = draw < cutoff ? retry : draw;
            const auto mul_input = draw * bound < cutoff ? retry : draw;
            assert(bounded_draw(draw, bound, key, kDomainInitialPolicy, 7, 3) == mod_input % bound);
            assert(bounded_draw<true>(draw, bound, key, kDomainInitialPolicy, 7, 3) ==
                (std::uint64_t{mul_input} * bound >> 32));
        }
    }
    assert(valid_controls(defaults.data()));
    const Controls maximum{8191, 65536, 127, 65535, 65535, 65535, 65535, 16 * 65536,
        32767, 32767, 32767, 255, 15, 32767, 16383, 16 * 65536};
    for (int i = 0; i < kScienceWorldControlWidthV1; ++i) {
        Controls bad = defaults;
        bad[i] = -1;
        assert(!valid_controls(bad.data()));
        assert(World(bad).header()[kStatus] == 8);
        if (i < kScienceSeedEcology) {
            bad[i] = maximum[i] + 1;
            assert(!valid_controls(bad.data()));
            bad[i] = INT64_MAX;
            assert(!valid_controls(bad.data()));
        }
    }
    // Bad controls win error precedence over a stale stream tag. A pre-existing
    // failure remains sticky, and neither case leaks a previous event count.
    World rejected;
    alignas(8) std::uint8_t scratch[kReferenceScratchBytes]{};
    std::vector<LifecycleEventRow> events(kEventRowsPerTick);
    const auto refuse = [&](std::uint64_t mask, const std::int64_t* controls, int expected) {
        std::int32_t count = 123;
        advance_reference_kernel(rejected.state.data(), kStateBytes, scratch, kReferenceScratchBytes,
            events.data(), events.size(), &count, 1, mask, controls);
        assert(count == 0 && rejected.header()[kNextAbsoluteTick] == 0);
        assert(rejected.header()[kStatus] == expected);
    };
    auto c = defaults;
    c[kScienceSeedMutation] = -1;
    refuse(0, c.data(), 8);
    rejected.header()[kStatus] = 4;
    refuse(0, c.data(), 4);
    rejected.header()[kStatus] = 0;
    refuse(kRandomConflicts, nullptr, 8);
    c = defaults;
    c[kScienceCapabilityMask] |= kWholeCopy;
    assert(!valid_controls(c.data()));
    for (auto index : {kScienceMutationStep, kScienceReproductionEnergyCost,
                       kScienceReproductionEnergyThreshold}) {
        c = defaults;
        c[index] = 0;
        assert(!valid_controls(c.data()));
    }
    for (unsigned base : {1u, 2u, 64u}) {
        std::uint64_t sum = 0;
        for (unsigned draw = 0; draw < 65536u; ++draw)
            sum += rounded_growth(base * 52429u, draw);
        assert(sum == base * 52429u);
    }
    assert(rounded_growth(131071ull * 16 * 65536, 0) == 65535);
    assert(reproduction_floor(defaults.data()) == 100);
    c = defaults;
    c[kScienceSelectionPressureQ16] = 16384;
    assert(reproduction_floor(c.data()) == 31);
    c[kScienceReproductionEnergyCost] = 80;
    assert(reproduction_floor(c.data()) == 81 && birth_energy(c.data()) == 160);
    c[kScienceCapabilityMask] &= ~kBalancedTransfer;
    assert(reproduction_floor(c.data()) == 81 && birth_energy(c.data()) == 80);
}

void addressed_simulation_streams() {
    // Shared scalar vectors are independently checked in the observation adapter.
    const auto key = rng_tick_key_values(0x1122334455667788ULL, 0x0102030405060708ULL, 37);
    assert(key.x == 0x6e3b6ad5 && key.y == 0x9b7ebf21);
    assert(child_recombination_bits(key, 44, 42, 43, 0) == 0xdde21d7f);
    assert(child_recombination_bits(key, 44, 42, 43, 15) == 0xe98e3408);
    const auto at_zero = child_mutation_draws(key, 44, 0);
    const auto at_trait = child_mutation_draws(key, 44, 112);
    assert(at_zero.x == 0x5765e922 && at_zero.y == 0x0561b2d6);
    assert(at_trait.x == 0x45dbc307 && at_trait.y == 0xec934ba9);
    const auto rec = rng_tick_key_values(3, 5, 0, kScienceSeedPolicy);
    const auto mut = rng_tick_key_values(4, 5, 0, kScienceSeedMutation);
    assert(rec.x == 0xa4fec731 && rec.y == 0x2ed92bdd);
    assert(mut.x == 0xf7dcf5c0 && mut.y == 0xa824bb6d);
    auto c = defaults;
    for (auto role : {kScienceSeedFounder, kScienceSeedEcology,
                      kScienceSeedPolicy, kScienceSeedMutation}) c[role] = 703;
    World w(c);
    assert(w.header()[kRngEpoch] == 4);
    const auto policy = owner_tick_key(w.header(), c.data(), kScienceSeedPolicy, 0);
    const auto mutation = owner_tick_key(w.header(), c.data(), kScienceSeedMutation, 0);
    assert(policy.x != mutation.x || policy.y != mutation.y);
    // Each address component matters, even when only a high bit changes.
    const auto base = rng_address_counter(0x41, 101, 2, 1);
    for (int i = 0; i < 4; ++i) {
        std::uint64_t args[] = {0x41, 101, 2, 1};
        args[i] += 1ull << 40;
        const auto other = rng_address_counter(args[0], args[1], args[2], args[3]);
        assert(other.x != base.x || other.y != base.y || other.z != base.z || other.w != base.w);
    }
    alignas(8) std::uint8_t scratch[kReferenceScratchBytes]{};
    std::vector<LifecycleEventRow> events(kEventRowsPerTick);
    std::int32_t count = 0;
    // Neither switching ABI nor changing one projected owner may silently
    // restart a different stream under a previously completed state.
    w.advance(c);
    assert(!matches_simulation_stream(w.header(), nullptr));
    for (int i = kScienceSeedEcology; i <= kScienceSeedInitialization; ++i) {
        Controls changed = c;
        changed[i] ^= 1ull << 42;
        advance_reference_kernel(w.state.data(), kStateBytes, scratch, kReferenceScratchBytes,
                                 events.data(), events.size(), &count, 1, 0, changed.data());
        assert(w.header()[kStatus] == 9 && w.header()[kNextAbsoluteTick] == 1);
        w.header()[kStatus] = 0;
    }
    w.header()[kRngEpoch] = 3;
    advance_reference_kernel(w.state.data(), kStateBytes, scratch, kReferenceScratchBytes,
                             events.data(), events.size(), &count, 1, 0, c.data());
    assert(w.header()[kStatus] == 9 && w.header()[kNextAbsoluteTick] == 1);
}

void initial_and_replay() {
    World a, b(defaults, 111);
    auto* positions = a.at<std::uint16_t>(kPositionOffset);
    auto* occupancy = a.at<std::uint16_t>(kOccupancyOffset);
    auto* health = a.at<std::int16_t>(kHealthOffset);
    auto* energy = a.at<std::int16_t>(kEnergyOffset);
    auto* traits = a.at<std::int16_t>(kExpressedTraitOffset);
    auto* policy = a.at<std::int8_t>(kPolicyAllelesOffset);
    auto* jungle = a.at<std::uint8_t>(kJungleOffset);
    auto* due = a.at<std::uint64_t>(kWdlDueOffset);
    unsigned mismatches = 0;
    for (int slot = 0; slot < kInitialPopulation; ++slot) {
        assert(positions[slot] < kSites && occupancy[positions[slot]] == slot);
        assert(health[slot] == 100 && energy[slot] >= 160 && energy[slot] < 192);
        mismatches += (traits[expressed_trait_index(0, slot)] < 0) != !(slot & 1);
    }
    assert(mismatches && mismatches < kInitialPopulation);
    assert(*std::max_element(positions, positions + kInitialPopulation) > 900);
    assert(*std::max_element(policy, policy + 2 * kPolicyLoci * kCapacity) <= 2);
    assert(std::count(due, due + kSites, 0) == kSites && !a.header()[kWdlDueCount]);
    assert(a.header()[kJungleActiveCount] == kSites - std::count(jungle, jungle + kSites, 0));
    // Matched treatments share streams across different carrier UIDs.
    b.header()[kWorldUid] = 71;
    assert(a.state == b.state);
    for (auto role : {kScienceSeedFounder, kScienceSeedInitialization,
                      kScienceSeedEcology, kScienceSeedTaskEnvironment}) {
        auto changed = defaults;
        changed[role] += (1ll << 40);
        World other(changed);
        assert(!std::equal(a.state.begin() + kOccupancyOffset, a.state.begin() + kAliveWordsOffset,
                           other.state.begin() + kOccupancyOffset));
    }
    a.advance(defaults, 8);
    b.advance(defaults, 3);
    b.advance(defaults, 5);
    assert(a.state == b.state && a.header()[kNextAbsoluteTick] == 8);
    // Exact row consumed by the optional physical GPU parity test.
    std::cout.write(reinterpret_cast<const char*>(a.state.data()), a.state.size());
}

void scalar_fixture() {
    World w;
    const std::int64_t uid = 71;
    initialize_kernel(w.state.data(), kStateBytes, &uid, 71, 0, nullptr, 0);
    force_test_conditions_kernel(w.state.data(), kStateBytes);
    alignas(8) std::uint8_t scratch[kReferenceScratchBytes]{};
    std::vector<LifecycleEventRow> events(kEventRowsPerTick);
    std::int32_t count = 0;
    advance_reference_kernel(w.state.data(), kStateBytes, scratch, kReferenceScratchBytes,
                             events.data(), events.size(), &count, 1, kFullCapabilityMask, nullptr);
    assert(w.header()[kStatus] == 0 && w.header()[kBirthCount] == 9);
    assert(w.header()[kDeathCount] == 1 && count == 10);
    assert(events[kCapacity].site_index == 34);
    const int parents[] = {3, 7, 11, 15, 19, 23, 27, 243, 247};
    int births = 0;
    for (auto event : events) {
        if (event.event_kind != 2u) continue;
        assert(births < 9 && event.agent_id == 257 + births);
        assert(event.parent_a_id == parents[births++]);
    }
    assert(births == 9);
}

void forced_frontiers() {
    for (int active : {kInitialPopulation, kCapacity}) {
        World w;
        if (active == kCapacity)
            force_full_capacity_benchmark_fixture_kernel(w.state.data(), kStateBytes);
        force_test_conditions_kernel(w.state.data(), kStateBytes);
        auto* pos = w.at<std::uint16_t>(kPositionOffset);
        auto* occ = w.at<std::uint16_t>(kOccupancyOffset);
        assert(w.header()[kStatus] == 0 && w.header()[kActiveCount] == active);
        assert(pos[34] == 256 && occ[34] == kEmpty);
        for (int slot = 0; slot < active; ++slot) assert(occ[pos[slot]] == slot);
        auto* jungle = w.at<std::uint8_t>(kJungleOffset);
        assert(w.header()[kJungleActiveCount] == kSites - std::count(jungle, jungle + kSites, 0));
        assert(w.header()[kEedPendingCount] == 1);
    }
}

void physiology_and_signals() {
    World world;
    auto* state = world.state.data();
    auto* health = world.at<std::int16_t>(kHealthOffset);
    auto* energy = world.at<std::int16_t>(kEnergyOffset);
    auto* position = world.at<std::uint16_t>(kPositionOffset);
    auto* occ = world.at<std::uint16_t>(kOccupancyOffset);
    auto* traits = world.at<std::int16_t>(kExpressedTraitOffset);
    auto* terrain = world.at<std::uint8_t>(kTerrainOffset);
    auto* resources = world.at<std::uint16_t>(kResourceOffset);
    auto* pending = world.at<std::uint16_t>(kEedPendingOffset);
    LifecycleEventRow event{};
    std::int32_t count = 0;
    std::int64_t uptake = 0;
    auto tick_key = make_uint2(1, 7);
    int slot = 1;
    int site = position[slot];
    traits[expressed_trait_index(1, slot)] = 0;
    terrain[site] = 3;
    assert(movement_debit(state, slot, defaults.data()) == 4);
    const int before = energy[slot];
    apply_agent_effects(state, slot, 1, 0, defaults.data(), false, &event, &count, 0, 0, 0);
    assert(energy[slot] == before - 1 - 4);
    health[slot] = 0;
    resources[site] = 20;
    apply_agent_effects(state, slot, 5, kEed, defaults.data(), false, &event, &count,
                        0, 0, 0, &uptake);
    assert(!uptake && !pending[site] && resources[site] == 20 && count == 1);

    // Probe south using the thirteenth feature. The answer cannot depend
    // on UID or clock parity when all four compass channels are enabled.
    auto* policy = world.at<std::int8_t>(kPolicyAllelesOffset);
    for (int copy = 0; copy < 2; ++copy) {
        for (int locus = 0; locus < kPolicyLoci; ++locus)
            policy[policy_allele_index(copy, locus, 0)] = 0;
        policy[policy_allele_index(copy, 13 * kActions + 5, 0)] = 1;
    }
    express_genome(state, 0);
    const auto south = movement_target(position[0], 3);
    occ[south] = kEmpty;
    assert(controller_action(state, 0, kCompassOccupancy, tick_key) == 5);
    occ[south] = 8;
    assert(controller_action(state, 0, kCompassOccupancy, tick_key) == 0);
}

void transfers_and_contention() {
    auto c = defaults;
    c[kScienceCapabilityMask] = kBirth | kBalancedTransfer | kRandomConflicts;
    c[kScienceSelectionPressureQ16] = 1;
    for (int amount : {1, 30, 31, 100}) {
        World w(c);
        auto* state = w.state.data();
        auto* occ = w.at<std::uint16_t>(kOccupancyOffset);
        auto* pos = w.at<std::uint16_t>(kPositionOffset);
        auto* traits = w.at<std::int16_t>(kExpressedTraitOffset);
        auto* energy = w.at<std::int16_t>(kEnergyOffset);
        auto* alive = w.at<std::uint32_t>(kAliveWordsOffset);
        auto* ids = w.at<std::uint64_t>(kAgentIdOffset);
        std::fill_n(occ, kSites, kEmpty);
        std::fill_n(alive, kCapacity / 32, 0u);
        std::fill_n(w.at<std::int32_t>(kExpressedPolicyOffset), kCapacity * 28, 0);
        std::fill_n(ids, kCapacity, 0u);
        for (int slot = 0; slot < 2; ++slot) {
            set_alive(alive, slot);
            ids[slot] = slot + 1;
            energy[slot] = amount;
            traits[expressed_trait_index(0, slot)] = slot ? 1 : -1;
            pos[slot] = slot;
            occ[slot] = slot;
        }
        w.header()[kNextAgentId] = 3;
        w.header()[kActiveCount] = 2;
        unsigned lower = 0;
        std::array<bool, kSites> possible{};
        for (unsigned i = 0; i < 128; ++i) {
            std::uint32_t draws[2];
            ContentionOrder order{ids, draws, make_uint2(47, i)};
            order.prepare(0);
            order.prepare(1);
            lower += order.rank(0) < order.rank(1);
            const auto site = empty_birth_site(state, 0, 1, order);
            assert(site < kSites);
            possible[site] = true;
        }
        assert(lower > 0 && lower < 128);
        assert(std::count(possible.begin(), possible.end(), true) == 6);
        w.advance(c);
        const bool birth = amount > 30;
        assert(w.header()[kBirthCount] == birth);
        assert(energy[0] == amount - 30 * birth && energy[1] == energy[0]);
        if (birth) {
            assert(energy[2] == 60);
            assert(energy[0] + energy[1] + energy[2] == 2 * amount);
        }
    }
}
}  // namespace

int main() {
    controls_and_rounding();
    scalar_fixture();
    forced_frontiers();
    addressed_simulation_streams();
    physiology_and_signals();
    transfers_and_contention();
    initial_and_replay();
}
