#pragma once
#include "cell.hpp"

namespace {
using namespace memory;
static_assert(n==2);
constexpr Config ranked{1023,0,0,1,1,2,7,1,1};

void at_thirty(State& z,bool source) {
    auto* genes=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
    auto* e=field<std::int16_t>(z.w.row,kEnergyOffset);
    assert(z.live()==kInitialPopulation && !z.w.header()[kNextAbsoluteTick]);
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        e[j]=30;
        if (source) {
            for (int h:{0,1}) genes[policy_allele_index(h,5,j)]=64/8-16;
            express_genome(z.w.row,j);
        }
    }
}

// One independent phase per site and 32 ticks. Each site receives exactly
// k spoiled ticks per block. In B these are never neighbors within a block.
struct Season {
    unsigned seed;
    bool persistent;
    bool bad(int site,std::uint64_t t,int k) const {
        const auto shift=counter_rng32({seed,1u},0x71cf51u,site,t/32,0);
        const unsigned r=(unsigned(t)+shift)&31u;
        return (persistent ? r : (r*unsigned(k))&31u)<unsigned(k);
    }
};
}
