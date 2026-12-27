#pragma once
// An agreement task with no marginal information in a single sign.
// Supplementary upkeep, if present, applies to every resident before action.
#include "probe.hpp"

namespace {
using namespace duet;
struct Regime {
    unsigned seed, host;
    int a, b, mu;
    void step(State& z,int length,int risk,int cost,bool frozen=false,int intervention=0,int da=0,int db=0) const {
        z.reset();
        Trial q{length,risk,risk,frozen?0:mu,1,intervention==1,intervention==2,intervention==3,frozen,da,db};
        q.diagonal=0;
        if (!cost) return z.advance(q);
        q.ticks=1;
        auto* e=field<std::int16_t>(z.w.row,kEnergyOffset);
        for (int t=0;t<length && z.live();++t) {
            if (int(z.w.header()[kNextAbsoluteTick]%4)<cost)
                for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) --e[j];
            z.advance(q);
        }
    }
};
}
