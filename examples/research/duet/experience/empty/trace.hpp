#pragma once
#include "../launch/start.hpp"
namespace {
namespace launch {
struct TraceBirth : Ancestry {
    long first_unit{},first_path{},first_needed{},empty_births{};
    int need;
    explicit TraceBirth(int k) : need(k) {}
    void birth(Arena& w,int j,const LifecycleEventRow& e,uint2 key) {
        Ancestry::birth(w,j,e,key);
        const auto tick=w.w.header()[kNextAbsoluteTick];
        const auto& g=w.genes[j];
        const auto& net=w.net[j];
        if (!g.size()) {
            ++empty_births;
            assert(net.h.empty() && g.copy[0].bases.empty() && g.copy[1].bases.empty());
        } else if (!first_unit) {
            first_unit=tick;
            assert(g.size()==1);
            for (const auto& strand:g.copy)
                for (auto v:strand.bases) assert(!v);
        }
        if (!first_needed && g.size()) {
            const int d=net.depth();
            if (!first_path && d) first_path=tick;
            if (d>=need) first_needed=tick;
        }
    }
};
}
}
