// Cost is assessed on the current controller, before deaths or slot reuse.
#pragma once
#ifdef UPKEEP_DIRECT
static unsigned char direct_fee[512];
#endif
#include "../empty/trace.hpp"

namespace {
namespace upkeep {
using namespace launch;

// Exact uniform draw from [0,n) by rejecting the short tail.
inline unsigned pick(uint2 key,unsigned pos,unsigned n) {
    assert(n>=1 && n<=kCapacity);
    for (unsigned attempt=0;;++attempt) {
        const auto v=counter_rng32(key,0x71d2c1u,pos,attempt,0);
        const auto prod=std::uint64_t(v)*n;
        if (unsigned(prod)>=(-n)%n) return unsigned(prod>>32);
    }
}
inline void debit(std::uint8_t* row,int j,int* score) {
    // All choices see the uncharged balance. Only native feature 1
    // sees energy here. Undo the feature delta on all seven scores.
    auto& e=field<std::int16_t>(row,kEnergyOffset)[j];
    assert(e>0);
    const int old=clamp_i8(e/8-16);
    --e;
    const int delta=old-int(clamp_i8(e/8-16));
    if (delta) {
        const auto* policy=field<std::int32_t>(row,kExpressedPolicyOffset);
        for (int k=0;k<kActions;++k) {
            unsigned group=unsigned(policy[expressed_policy_index(k,0,j)]);
            score[k]+=delta*int(std::int8_t((group>>8)&255));
        }
    }
}

struct Totals {
    long exposure{},squared{},billed{},paid{},payer_width{},empty_payers{};
    long audited{},switches{},to_food{},to_rest{},other{},wins{},losses{},credit{},regret{};
    long parents{},siblings{},related{},third_paths{},zero_width{},at_cap{};
    void emit() const {
        for (long x:{exposure,squared,billed,paid,payer_width,empty_payers,audited,switches,
             to_food,to_rest,other,wins,losses,credit,regret,parents,siblings,related,
             third_paths,zero_width,at_cap}) std::cout << ',' << x;
    }
};
struct Bill {
    int denom;
    bool pool;
    Totals q{};
    unsigned char fee[kCapacity]{};
    int expected[kCapacity]{};
    long first_unit{},first_deep{};
    void value(const Arena& z,int j,const std::uint8_t* row,uint2 key,int action,bool bad) {
        // A private alternative at the real updated site. Nothing in
        // this observer is available to the controller.
        ++q.audited;
        int other=action;
        const auto& net=z.net[j];
        if (net.size()>2) {
            int v[128],score[kActions];
            z.record[j].replay(net,limit,v,2,0,0,true);
            net.scores(v,z.env.gain,score);
            other=controller_action(row,j,memory::mask,key,0,score);
        }
        const int site=field<std::uint16_t>(row,kPositionOffset)[j];
        const int resource=field<std::uint16_t>(row,kResourceOffset)[site];
        const auto* traits=field<std::int16_t>(row,kExpressedTraitOffset);
        const int amount=std::min(resource,4+(abs(int(traits[expressed_trait_index(2,j)]))&3));
        const int intake=bad ? -amount : amount;
        expected[j]=action==5 ? intake : 0;
        if (action==other) return;
        ++q.switches;
        if (!(action==5 && other==0) && !(action==0 && other==5)) {
            ++q.other;
            return;
        }
        q.to_food+=action==5;
        q.to_rest+=action==0;
        const int gain=(action==5 ? 1 : -1)*(intake-1);
        q.wins+=gain>0;
        q.losses+=gain<0;
        q.credit+=std::max(gain,0);
        q.regret+=std::max(-gain,0);
    }
    void realized(int j,int x) const { assert(expected[j]==x); }

    void charge(Arena& z,uint2 key,int* scores) {
        collect(z,key,scores,[](int,int width) { return width; });
    }

    template<class Size>
    void collect(Arena& z,uint2 key,int* scores,Size charged_width) {
        int slots[kCapacity],n=0,bill=0;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const int width=z.net[j].size();
            slots[n++]=j;
            q.exposure+=width;
            q.squared+=width*width;
            const int due=charged_width(j,width);
            assert(0<=due && due<=width);
            const bool owe=denom && due &&
                int(counter_rng32(key,0x71d2c0u,z.w.ids()[j],0,0)&(denom-1))<due;
            fee[j]=owe && !pool;
            bill+=owe;
        }
        assert(n==z.live());
        if (pool) for (int i=0;i<bill;++i) {
            int k=i+pick(key,i,n-i);
            std::swap(slots[i],slots[k]);
            assert(!fee[slots[i]]);
            fee[slots[i]]=1;
        }
        int paid=0;
        for (int i=0;i<n;++i) {
            const int j=slots[i];
#ifdef UPKEEP_DIRECT
            direct_fee[j]=fee[j];
#endif
            if (fee[j]) {
                ++paid;
                q.payer_width+=z.net[j].size();
                q.empty_payers+=!z.net[j].size();
#ifndef UPKEEP_DIRECT
                debit(z.w.row,j,scores+kActions*j);
#endif
            }
        }
        q.billed+=bill;
        q.paid+=paid;
        assert(bill==paid);
    }

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2) {
        const auto tick=z.w.header()[kNextAbsoluteTick];
        if (z.net[j].size() && !first_unit) first_unit=tick;
        if (z.net[j].size()>=3 && z.net[j].depth()>=3) {
            ++q.third_paths;
            if (!first_deep) first_deep=tick;
        }
        // Count parent-child and shared-parent unions. Zero is unknown.
        const auto* a=field<std::uint64_t>(z.w.row,kParentAIdOffset);
        const auto* b=field<std::uint64_t>(z.w.row,kParentBIdOffset);
        const auto x=e.parent_a_id,y=e.parent_b_id;
        const int u=z.by_id.at(x),v=z.by_id.at(y);
        assert(x && y && x!=y && z.w.ids()[u]==x && z.w.ids()[v]==y);
        bool parent=x==a[v] || x==b[v] || y==a[u] || y==b[u];
        bool shared=(a[u] && (a[u]==a[v] || a[u]==b[v])) ||
                    (b[u] && (b[u]==a[v] || b[u]==b[v]));
        q.parents+=parent;
        q.siblings+=shared;
        q.related+=parent || shared;
    }
    void after(Arena&,std::uint64_t) {}
};
}
}
