#include "../examples/research/w32_study.hpp"
#include <iostream>

int main() {
    // Movement debit must follow the committed site, even when a move fails.
    World w(77);
    auto* terrain = field<std::uint8_t>(w.row, kTerrainOffset);
    auto* energy = field<std::int16_t>(w.row, kEnergyOffset);
    const int origin = w.positions()[1];
    terrain[origin] = 0;
    assert(movement_debit(w.row, 1, nullptr) == 1);
    w.positions()[1] = movement_target(origin, 2);
    terrain[w.positions()[1]] = 3;
    assert(movement_debit(w.row, 1, nullptr) == 4);
    int before = energy[1];
    apply_agent_effects(w.row, 1, 2, 0, nullptr, false, w.events, &w.count, 0, 1, 0);
    assert(before - energy[1] == 1 + 4);

    // Every action can win an all-zero tie under the optional rule.
    World tie(33,32,0);
    auto* policy = field<std::int8_t>(tie.row, kPolicyAllelesOffset);
    for (int h = 0; h < 2; ++h) for (int l = 0; l < kPolicyLoci; ++l)
        policy[policy_allele_index(h,l,1)] = 0;
    express_genome(tie.row,1);
    int observed = 0;
    for (int i = 0; i < 128; ++i) {
        auto key = rng_tick_key(tie.header(), i);
        assert(controller_action(tie.row, 1, 0, key) == 0);
        observed |= 1 << controller_action(tie.row, 1, kRandomTies, key);
    }
    assert(observed == 127);
    // Whole copies segregate in either orientation, with no crossovers.
    for (int j : {0,1}) for (int h = 0; h < 2; ++h)
        for (int l = 0; l < kPolicyLoci; ++l) policy[policy_allele_index(h,l,j)] = 2*j+h;
    observed = 0;
    for (int i = 0; i < 128; ++i) {
        inherit_child_genome_reference(tie.row, 0, 1, 300, rng_tick_key(tie.header(), i),
                                       kWholeCopy, 257);
        int pair = 0;
        for (int h = 0; h < 2; ++h) {
            int value = policy[policy_allele_index(h, 0, 300)];
            assert(value == 2*h || value == 2*h+1);
            for (int l = 1; l < kPolicyLoci; ++l)
                assert(policy[policy_allele_index(h,l,300)] == value);
            pair = 2*pair + (value & 1);
        }
        observed |= 1 << pair;
    }
    assert(observed == 15 && tie.header()[kRecombinationCount] == 0);

    // An unaffordable birth must fail even at selection pressure zero.
    World poor(77);
    auto* balances = field<std::int16_t>(poor.row, kEnergyOffset);
    for (int j = 0; j < kInitialPopulation; ++j) {
        balances[j] = 29;
        auto* p = field<std::int8_t>(poor.row, kPolicyAllelesOffset);
        for (int h = 0; h < 2; ++h) p[policy_allele_index(h,12,j)] = 0;
        express_genome(poor.row, j);
    }
    World legacy = poor;
    legacy.step(kBirth, 1);
    poor.step(kBirth | kBalancedTransfer, 1);
    assert(legacy.header()[kBirthCount] > 0 && poor.header()[kBirthCount] == 0);
    for (int j = 0; j < kInitialPopulation; ++j) balances[j] = 30;
    poor.step(kBirth | kBalancedTransfer, 1);
    assert(poor.header()[kBirthCount] > 0);
    for (int j = 0; j < kCapacity; ++j) if (poor.alive(j))
        assert(balances[j] == (j >= kInitialPopulation ? 60 : (balances[j] ? 30 : 0)));

    // Compare the entire state (including RNG and inactive slots) against pre-change CPU rows.
    for (unsigned seed : {7200011u,7200624u}) {
        World world(seed);
        std::cout.write(reinterpret_cast<char*>(world.row), kStateBytes);
        for (int i = 0; i < 5000; ++i) world.step(kFullCapabilityMask | kBalancedTransfer);
        std::cout.write(reinterpret_cast<char*>(world.row), kStateBytes);
    }
}
