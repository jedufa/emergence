#pragma once
#include "../upkeep/episode.hpp"
namespace {
namespace draw {
using namespace upkeep;

void mask_time(Arena& w,int j) {
    auto* packed=field<std::int32_t>(w.w.row,kExpressedPolicyOffset);
    for (int k=0;k<kActions;++k) packed[expressed_policy_index(k,3,j)]&=0xff00ffffu;
}

struct Tracker : Bill {
    long grand{},two{},first{};
    explicit Tracker(int cost) : Bill{cost,false} {}
    void birth(Arena& w,int j,const LifecycleEventRow& e,uint2 key) {
        Bill::birth(w,j,e,key);
        mask_time(w,j);
        const auto step=w.w.header()[kNextAbsoluteTick];
        if (e.parent_a_id>kInitialPopulation || e.parent_b_id>kInitialPopulation) {
            if (!grand) first=step;
            ++grand;
        }
        two+=e.parent_a_id>kInitialPopulation && e.parent_b_id>kInitialPopulation;
    }
};

enum Model { single, dense, all };
struct Start { int food{}, neighbors{},energy{}; };
inline Start seed_policy(Arena& z,unsigned seed,Model m,bool split,int gain) {
    auto* genes=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
    Start counts;
    for (int j=0;j<kInitialPopulation;++j) {
        const int fam=(j/2+(split && (j%2) ? 64 : 0))%128;
        const auto d=counter_rng4x32({seed,1u},0x71d2e0u,fam,0,0);
        const int a=high_product(d.x,kActions),b=high_product(d.y,kActions);
        int feature=1+int(high_product(d.z,14));
        if (feature==14) feature=15;
        if ((a==5 && b==0) || (a==0 && b==5)) {
            ++counts.food;
            if (feature==1) ++counts.energy;
            if (!split && j%2==0 && z.w.positions()[j]+1==z.w.positions()[j+1]) ++counts.neighbors;
        }
        for (int l=0;l<kPolicyLoci;++l) {
            const int f=l/kActions,k=l%kActions;
            int value=0;
            if (m==all) value=int(counter_rng32({seed,1u},0x71d2e2u,fam,l,0)%5u)-2;
            else if (a==b) {
                if (l==a) value=gain;
            } else {
                const int dir=int(k==b)-int(k==a);
                if (m==single) value=f==feature ? gain*dir : 0;
                else {
                    const auto v=counter_rng32({seed,1u},0x71d2e1u,fam,f,0);
                    value=dir*(int(v%5u)-2)*gain;
                }
            }
            if (f==14) value=0;
            for (int h:{0,1}) genes[policy_allele_index(h,l,j)]=std::int8_t(value);
        }
        express_genome(z.w.row,j);
        mask_time(z,j);
    }
    return counts;
}
}
}
