#pragma once
#include <cassert>
#include <cstdint>

// Independent of the observer, genomes and founding RNG. One CPU worker
// owns one world. A device implementation can pass Config by value.
namespace d4 {
struct Config {
    unsigned field{};
    bool regen{}, hidden{};
    unsigned period{}; // zero freezes the patch map and disables seasons
    bool operator==(const Config&) const = default;
};
inline Config current{};
inline void configure(Config c) {
    assert(c.period<=72000);
    current=c;
}

struct Schedule {
    // Epoch zero begins at birth of the world. Absolute ticks survive restart.
    static unsigned epoch(Config c,std::uint64_t tick) {
        return c.period ? unsigned(tick/c.period) : 0;
    }
    // Complementary 8-column bands trade one potential unit each season.
    static int delta(Config c,int site,std::uint64_t tick) {
        if (!c.period) return 0;
        return (((unsigned(site)+c.field)/8+epoch(c,tick))&1) ? 1 : -1;
    }
};

// Apply before clipping to the existing carrying capacity. No creation
// when waste eliminates growth in the stationary map. Depleted sites keep
// at least one unit of growth whenever the native net increment is positive.
inline int renewal(Config c,int site,std::uint64_t tick,int stock,int growth,int penalty) {
    const int net=growth+Schedule::delta(c,site,tick)-penalty;
    if (net<=0) return 0;
    return c.regen && stock<32 ? (net+1)/2 : net;
}
}
