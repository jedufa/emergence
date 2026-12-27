#pragma once
#include "../random_pair/setup.hpp"
#include "../aperiodic/garden.hpp"
#include <bitset>

namespace {
using namespace draw;
constexpr unsigned example=4011361055u;
using Roots=std::bitset<kInitialPopulation>;

// An ancestor contributed to the pedigree. Neither a guaranteed genetic
// contribution nor a surviving founder is implied.
struct Family : Tracker {
    Roots ancestors[kCapacity]{};
    int generation[kCapacity]{},longest{};
    long births{};
    Family() : Tracker(128) {
        for (int j=0;j<kInitialPopulation;++j) ancestors[j].set(j);
    }
    void birth(Arena& w,int j,const LifecycleEventRow& e,uint2 key) {
        Tracker::birth(w,j,e,key);
        const int a=w.by_id.at(e.parent_a_id),b=w.by_id.at(e.parent_b_id);
        assert(a!=j && b!=j && ancestors[a].any() && ancestors[b].any());
        ancestors[j]=ancestors[a]|ancestors[b];
        generation[j]=1+std::max(generation[a],generation[b]);
        longest=std::max(longest,generation[j]);
        ++births;
    }
    void report(Arena& w,std::ostream& out) {
        Roots any,common;
        if (w.live()) common.set();
        int max_alive=0;
        for (int j=0;j<kCapacity;++j) if (w.w.alive(j)) {
            any|=ancestors[j];
            common&=ancestors[j];
            max_alive=std::max(max_alive,generation[j]);
        }
        assert(births==long(w.w.header()[kBirthCount]));
        out<<first<<','<<grand<<','<<two<<','<<births<<','<<longest<<','<<max_alive<<','
           <<any.count()<<','<<common.count()<<','<<any<<','<<common<<'\n';
    }
};
}
