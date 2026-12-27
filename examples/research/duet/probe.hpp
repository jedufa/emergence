// Factorial intervention on a single agent before it has taken any actions.
#pragma once
#include "model.hpp"

namespace {
namespace duet {
struct Probe {
    long contexts{}, hits[4]{}, all{}, majority{}, lag_a[3]{}, lag_b[3]{};
    long masks[16]{}, joint_pairs{}, majority_pairs{};
    void emit() const {
        std::cout << ',' << contexts;
        for (auto v : hits) std::cout << ',' << v;
        std::cout << ',' << all << ',' << majority;
        for (auto v : lag_a) std::cout << ',' << v;
        for (auto v : lag_b) std::cout << ',' << v;
    }
};
// Enumerate 3 ticks of independent binary input pairs. Flip either target
// sign or both signs in exactly the same host state and irrelevant history.
// The action RNG is identical for the four counterfactuals.
Probe probe(State& s, bool feedback = true) {
    Probe z;
    assert(s.w.header()[kNextAbsoluteTick] == 0);
    const auto key = rng_tick_key(s.w.header(),0);
    auto* energy = field<std::int16_t>(s.w.row,kEnergyOffset);
    constexpr int bit_a = 1 << 1;
    const int bit_b = 1 << (s.env.b_lag+2);
    for (int j = 0; j < kCapacity; ++j) if (s.w.alive(j)) {
        const auto saved = energy[j];
        const auto& g = s.agents[j].g;
        int correct = 0, pairs = 0;
        for (int history = 0; history < 64; ++history) {
            if (history & (bit_a | bit_b)) continue;
            unsigned hit[7]{};
            for (int k = 0; k < 4; ++k) {
                const int v = history | ((k&2)?bit_a:0) | ((k&1)?bit_b:0);
                Hidden h{};
                for (int t = 2; t >= 0; --t)
                    h = g.next(h, -sign(v>>t)*s.env.map_a, -sign(v>>(3+t))*s.env.map_b, feedback);
                int extra[kActions];
                g.scores(h,s.env.gain,extra);
                for (int q = 0; q < 7; ++q) {
                    energy[j] = std::int16_t((q+1)*8);
                    if (controller_action(s.w.row,j,laws,key,0,extra) != 5) continue;
                    ++z.hits[k];
                    hit[q] |= 1u << k;
                    for (int lag = 0; lag < 3; ++lag) {
                        if (!(k&1)) z.lag_a[lag] -= sign(v>>lag);
                        if (!(k&2)) z.lag_b[lag] -= sign(v>>(lag+3));
                    }
                }
            }
            for (auto mask : hit) {
                ++z.masks[mask];
                correct += mask == 1;
                pairs += mask == 9;
            }
            z.contexts += 7;
        }
        energy[j] = saved;
        z.joint_pairs += pairs;
        z.majority_pairs += pairs > 56;
        z.all += correct;
        z.majority += correct > 56;
    }
    assert(z.lag_a[1] == z.hits[0] - z.hits[2]);
    assert(z.lag_b[s.env.b_lag-1] == z.hits[0] - z.hits[1]);
    return z;
}
}  // namespace duet
}  // namespace
