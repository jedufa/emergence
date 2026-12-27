// Included inside the private W32 namespace after native RNG and policy helpers.
#pragma once
#include "genes.hpp"

namespace duet {
struct Agent {
    mem::Genes genes;
    mem::Net net;
    int age,values[6],sites[2],amounts[2];

    __device__ void replay(int* out,bool replace) const {
        for (int k=0;k<6;++k) out[k]=0;
        for (int i=min(age,net.size());i>0;--i) {
            const int lag=replace && i==3 ? 2 : i;
            net.apply(out,out,values[(age-lag)%6]);
        }
    }
};
struct Tally {
    unsigned dev_decisions,dev_paid,decisions,paid,altered;
    unsigned dev_births,births;
    mem::GeneticCounts genetics;
};
struct Entry {
    unsigned width,deep,marks,removed;
};
struct Overlay {
    Case item;
    unsigned entry_tick,entry_active;
    std::uint64_t mutations;
    std::uint64_t digest[kThreads];
    Entry census[kCapacity];
    Agent agent[kCapacity];
    Tally tally[kCapacity];  // slot ownership continues across deaths
    std::uint8_t spoiled[kSites];  // scratch, read only on gather
};
static_assert(sizeof(Agent)==344 && sizeof(Tally)==96);
static_assert(kCapacity==2*kThreads && kSites==4*kThreads);
static_assert(sizeof(Overlay)+row_bytes+4<=512*1024);

__device__ inline std::uint64_t digest_lane(const std::uint8_t* row,const Overlay& s,int lane) {
    // Stripe the entry state over the block. The reducer is on the host.
    std::uint64_t h=14695981039346656037ull;
    for (int i=lane;i<row_bytes;i+=kThreads) h=(h^row[i])*1099511628211ull;
    auto* a=reinterpret_cast<const std::uint8_t*>(s.agent);
    for (unsigned i=lane;i<sizeof(s.agent);i+=kThreads) h=(h^a[i])*1099511628211ull;
    return h;
}

__device__ inline void branch(const std::uint8_t* row,Overlay& s,int j) {
    const auto* header=field<std::uint64_t>(row,kHeaderOffset);
    if (!j) {
        s.entry_tick=header[kNextAbsoluteTick];
        s.entry_active=header[kActiveCount];
        s.mutations=header[kMutationCount];
    }
    if (!is_alive(field<std::uint32_t>(row,kAliveWordsOffset),j)) return;
    auto& a=s.agent[j];
    auto& e=s.census[j];
    e.width=a.net.size();
    e.deep=a.net.depth()>=3;
    e.marks=a.genes.marks();
    if (e.marks && s.item.intervention>=1 && s.item.intervention<=3) {
        e.removed=a.genes.remove(s.item.intervention);
        if (e.removed) {
            a.net.express(a.genes);
            a.replay(a.net.h,false);
        }
    }
}

__device__ inline unsigned transport(const std::uint16_t* waste,int site) {
    int value=waste[site];
    for (int d=1;d<=4;++d)
        value+=(int(waste[movement_target(site,d)])-int(waste[site]))/4;
    return value;
}

__device__ inline bool spoiled(unsigned seed,int site,std::uint64_t tick,int risk) {
    const unsigned phase=tick%2;
    const auto offset=counter_rng32({seed,1u},0x71d114u,site,phase,0)&7u;
    const auto block=(tick/2+offset)/8;
    return int(counter_rng32({seed,1u},0x71d115u,site,block,phase)&1023u)<risk;
}

__device__ inline void scores(Overlay& s,int j,bool developing,int* out) {
    auto& a=s.agent[j];
    auto& t=s.tally[j];
    ++(developing ? t.dev_decisions : t.decisions);
    a.net.scores(a.net.h,96,out);
    if (!developing && s.item.intervention==4 && a.age>=3 && a.net.size()>=3) {
        int replay[6],alt[kActions];
        a.replay(replay,true);
        a.net.scores(replay,96,alt);
        bool changed=false;
        for (int k=0;k<kActions;++k) {
            changed|=out[k]!=alt[k];
            out[k]=alt[k];
        }
        t.altered+=changed;
    }
}

__device__ inline void observe(Overlay& s,const std::uint8_t* row,int j,int action,
                               std::uint64_t tick,bool developing) {
    const int site=field<std::uint16_t>(row,kPositionOffset)[j];
    auto& a=s.agent[j];
    a.sites[a.age%2]=site;
    int amount=0;
    if (action==5) {
        const bool bad=spoiled(developing ? s.item.seed : s.item.field,site,tick,
                               developing ? 144 : 384);
        s.spoiled[site]=bad;
        const auto* traits=field<std::int16_t>(row,kExpressedTraitOffset);
        const int uptake=4+(abs(int(traits[expressed_trait_index(2,j)]))&3);
        amount=min(uptake,int(field<std::uint16_t>(row,kResourceOffset)[site]));
        if (bad) amount=-amount;
    }
    a.amounts[a.age%2]=amount;
}

__device__ inline bool owes(const Overlay& s,const std::uint8_t* row,int j,uint2 key) {
    const unsigned n=s.agent[j].net.size();
    const auto uid=field<std::uint64_t>(row,kAgentIdOffset)[j];
    return n && (counter_rng32(key,0x71d2c0u,uid,0,0)&127u)<n;
}
__device__ inline unsigned pick(uint2 key,unsigned pos,unsigned n) {
    for (unsigned attempt=0;;++attempt) {
        const auto v=counter_rng32(key,0x71d2c1u,pos,attempt,0);
        const auto prod=std::uint64_t(v)*n;
        if (unsigned(prod)>=(-n)%n) return unsigned(prod>>32);
    }
}
// Rank-ordered sampling without replacement. Only use after all decisions.
// Copying the tail is unnecessary since the chosen index leaves the pool.
__device__ inline void pool(Overlay& s,std::uint8_t* row,uint2 key,int bill,
                            std::uint16_t* slots) {
    if (!bill) return;
    const auto* live=field<std::uint32_t>(row,kAliveWordsOffset);
    int count=0;
    for (int j=0;j<kCapacity;++j) if (is_alive(live,j)) slots[count++]=j;
    for (int i=0;i<bill;++i) {
        const int k=i+pick(key,i,count-i);
        const int j=slots[k];
        slots[k]=slots[i];
        --field<std::int16_t>(row,kEnergyOffset)[j];
        ++s.tally[j].dev_paid;
    }
}

__device__ inline void born(Overlay& s,std::uint8_t* row,int pa,int pb,int j,uint2 key,
                            bool developing) {
    auto& a=s.agent[j];
    auto& t=s.tally[j];
    const auto uid=field<std::uint64_t>(row,kAgentIdOffset)[j];
    // Two unique parents and one unique child per accepted pair.
    auto* energy=field<std::int16_t>(row,kEnergyOffset);
    energy[pa]+=15;
    energy[pb]+=15;
    energy[j]=30;
    auto* policy=field<std::int32_t>(row,kExpressedPolicyOffset);
    for (int k=0;k<kActions;++k) policy[expressed_policy_index(k,3,j)]&=0xff00ffffu;
    a.age=0;
    for (auto& v:a.values) v=0;
    for (auto& v:a.sites) v=0;
    for (auto& v:a.amounts) v=0;
    ++(developing ? t.dev_births : t.births);
    mem::inherit(a.genes,a.net,s.agent[pa].genes,s.agent[pb].genes,key,uid,
                 developing,s.item.mode,s.item.law,t.genetics);
}

__device__ inline void remember(Overlay& s,const std::uint8_t* row,int j) {
    // Age is incremented by native effects, then reset on same-tick slot reuse.
    if (!is_alive(field<std::uint32_t>(row,kAliveWordsOffset),j) ||
        !field<std::uint16_t>(row,kAgeOffset)[j]) return;
    auto& a=s.agent[j];
    int x=field<std::int16_t>(row,kEnergyOffset)[j];
    a.net.step(x);
    a.values[a.age++%6]=x;
}
} // namespace duet
