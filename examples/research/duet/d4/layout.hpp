#pragma once
#include "native.hpp"
// Geometry changes only the address submitted to the hidden-quality
// field. Rebuild the address tables from the field key after a restart.
// The stock, actor, terrain and ordinary sensor positions never move.
#include <numeric>

namespace {
struct Layout : d4::Environment {
    int sites[kSites], order[256], inverse[256];
    bool moving;
    unsigned rate;
    int hazards[2]{};

    template<std::size_t N>
    void shuffle(int (&a)[N],unsigned stream) {
        std::iota(a,a+N,0);
        for (int i=int(N)-1;i>0;--i) {
            unsigned n=i+1,word,attempt=0;
            do {
                word=counter_rng32({d4::current.field,1u},stream,i,attempt++,0);
            } while (word<((0u-n)%n));
            std::swap(a[i],a[word%n]);
        }
    }

    Layout(unsigned seed,bool scatter,bool rotate,unsigned step=8,bool verify=true)
        :Environment(seed),moving(rotate),rate(step) {
        assert(d4::current.hidden && rate>=1 && rate<=72000 && (moving || rate==8));
        if (scatter) shuffle(sites,0xd4000003u);
        else std::iota(sites,sites+kSites,0);
        shuffle(order,0xd4000004u);
        for (int i=0;i<256;++i) inverse[order[i]]=i;
        if (!verify) return;
        for (int k=0;k<2;++k) {
            const int pressure=k ? 384 : 144;
            for (int i=0;i<kSites;++i) hazards[k]+=Environment::spoiled(i,0,pressure);
        }
        // Verify the exact rank multiplicities over the whole scheduled
        // cycle, including every unmoved block-zero address.
        int tally[256]{};
        for (int b=0;b<(moving ? 256 : 1);++b) {
            int count[256]{};
            for (int i=0;i<kSites;++i) {
                int p=patch(i,rate*b);
                assert(p>=0 && p<256 && (b || p==16*(sites[i]/64)+sites[i]%32/2));
                ++count[p];
                if (!i) ++tally[p];
            }
            for (auto v:count) assert(v==4);
        }
        for (int p=0;p<256;++p) {
            assert(order[inverse[p]]==p);
            if (moving) assert(tally[p]==1);
        }
    }
    int patch(int i,std::uint64_t t) const {
        const int j=sites[i],p=16*(j/64)+(j%32)/2;
        return moving ? order[(inverse[p]+t/rate)%256] : p;
    }
    bool spoiled(int i,std::uint64_t t,int pressure) const {
        int p=patch(i,t);
        return Environment::spoiled(64*(p/16)+2*(p%16),t,pressure);
    }
};
}
