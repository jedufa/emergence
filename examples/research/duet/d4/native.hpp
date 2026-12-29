#pragma once
#include "ecology.hpp"
#include "../autopilot/lifetime/durable/check.cpp"

namespace d4 {
// No new sensory input. Quality is hidden at decision time. Actual signed
// harvest changes energy via the existing effects kernel. The private
// circuit still gets only its existing end-of-tick energy observation.
namespace {
struct Environment : Habitat {
    explicit Environment(unsigned seed) : Habitat(seed,interleaved,2,limit,60) {}
    bool spoiled(int site,std::uint64_t tick,int risk) const {
        const auto c=current;
        if (!c.hidden) return Habitat::spoiled(site,tick,risk);
        const unsigned patch=(site/64)*16+(site%32)/2;
        const unsigned draw=counter_rng32({c.field,1u},0xd4000001u,patch,
                                           Schedule::epoch(c,tick),0);
        return int(draw&1023u)<risk;
    }
};
}
}
