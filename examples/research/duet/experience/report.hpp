#pragma once
#include "sense.hpp"
namespace {
using namespace experience;
struct Reporter {
    unsigned seed,host;
    int length,mu;
    void record(State& z,const Rig& r,const char* stage,Probe p={},bool measure=false) const {
        auto& v=r.m;
        std::cout << seed << ',' << host << ',' << length << ',' << mu << ',' << stage
                  << ',' << z.live() << ',' << z.m.births << ',' << z.m.breeders << ',' << z.m.mutations
                  << ',' << v.t << ',' << v.decisions << ',' << v.bad_sites << ',' << v.gathers
                  << ',' << v.risky_attempts << ',' << z.m.good << ',' << z.m.bad << ',' << v.positive
                  << ',' << v.negative;
        for (auto k:v.previous) std::cout << ',' << k;
        for (auto k:v.after) std::cout << ',' << k;
        std::cout << ',' << p.contexts;
        for (auto& row:p.g) for(auto k:row) std::cout << ',' << k;
        if (measure) r.audit.emit();
        std::cout << '\n';
    }
};
}
