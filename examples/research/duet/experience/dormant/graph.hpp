#pragma once
#include "../upkeep/episode.hpp"
#include <bitset>

namespace {
namespace dormant {
using namespace upkeep;

// Strict index ordering permits two passes. Nonzero sensor ancestry
// and a downstream motor contrast are both required on the same unit.
inline int connected(const Circuit& net) {
    std::bitset<128> reach,motor;
    for (int i=0;i<net.size();++i) {
        const auto& u=net.units[i];
        if (u.sense) reach.set(i);
        for (int k=u.begin;k<u.end;++k) {
            assert(net.edges[k].from<i && net.edges[k].weight!=0);
            if (reach[net.edges[k].from]) reach.set(i);
        }
        for (int a=1;a<kActions;++a)
            if (u.out[a]!=u.out[0]) motor.set(i);
    }
    for (int i=net.size()-1;i>=0;--i) if (motor[i]) {
        const auto& u=net.units[i];
        for (int k=u.begin;k<u.end;++k) motor.set(net.edges[k].from);
    }
    return int((reach&motor).count());
}

struct Connected : Bill {
    int weight[kCapacity]{};
    long exposure{},payer{};
    explicit Connected(int cost): Bill{cost,false} {}
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Bill::birth(z,j,e,key);
        weight[j]=connected(z.net[j]);
    }
    void charge(Arena& z,uint2 key,int* scores) {
        collect(z,key,scores,[&](int j,int) {
            exposure+=weight[j];
            return weight[j];
        });
        for (int j=0;j<kCapacity;++j) if (fee[j] && z.w.alive(j)) {
            assert(weight[j]>0);
            payer+=weight[j];
        }
    }
    void report(Arena& z) {
        int total=0,silent=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const int n=connected(z.net[j]);
            assert(weight[j]==n && n>=z.net[j].depth());
            total+=n;
            silent+=!n;
        }
        assert(payer<=q.payer_width && exposure<=q.exposure);
        std::cerr<<exposure<<','<<payer<<','<<total<<','<<silent<<'\n';
        exposure=payer=0;
    }
};
}
}
