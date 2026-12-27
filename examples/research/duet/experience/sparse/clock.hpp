// A random two-action clock. No assigned food action or energy threshold.
#pragma once
#include "../launch/start.hpp"
namespace {
namespace sparse {
using namespace launch;

struct FounderCounts {
    int rest_food{},rest_first{},food_first{},adjacent{};
};
inline FounderCounts scramble(Arena& z,int seed,int span,int bias,bool separated,int gain) {
    auto& w=z.w;
    auto* genes=field<std::int8_t>(w.row,kPolicyAllelesOffset);
    std::array<int,kCapacity> parity{},actions[2]{};
    FounderCounts counts;
    assert(!separated || span==2);
    assert(span>0 && span<=256 && bias>=0 && bias<=2 && gain>=1 && gain<=127);
    for (int j=0;j<kInitialPopulation;++j) {
        const int family=separated && j%2 ? (j/2+64)%128 : j/span;
        const auto d=counter_rng4x32({unsigned(seed),1u},0x71d121u,unsigned(family),0,0);
        const int a=bias ? 0 : int(high_product(d.x,kActions));
        const int b=int(high_product(d.y,kActions));
        const bool flip=(bias==2) && (d.z&1);
        const int even=flip ? b : a, odd=flip ? a : b;
        actions[0][j]=even;
        actions[1][j]=odd;
        counts.rest_first+=even==0 && odd==5;
        counts.food_first+=even==5 && odd==0;
        parity[j]=(even==0 && odd==5) ? 1 : (even==5 && odd==0) ? 2 : 0;
        for (int h:{0,1}) for (int l=0;l<kPolicyLoci;++l) {
            int value=0;
            if (even==odd) {
                if (l==even) value=gain;
            } else {
                if (l==14*kActions+even) value=-gain;
                if (l==14*kActions+odd) value=gain;
            }
            genes[policy_allele_index(h,l,j)]=std::int8_t(value);
        }
        express_genome(w.row,j);
    }
    counts.rest_food=counts.rest_first+counts.food_first;
    for (int j=0;j+1<kInitialPopulation;j+=2) {
        const int here=w.positions()[j], there=w.positions()[j+1];
        counts.adjacent+=parity[j] && parity[j]==parity[j+1] && here/32==there/32 && there==here+1;
    }
    for (int t:{0,1}) {
        w.header()[kNextAbsoluteTick]=t;
        for (int j=0;j<kInitialPopulation;++j) {
            int a=controller_action(w.row,j,memory::mask,rng_tick_key(w.header(),t));
            assert(a==actions[t][j]);
        }
    }
    w.header()[kNextAbsoluteTick]=0;
    return counts;
}
}
}
