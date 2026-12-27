// Factor the native row into policy, starting balance and remaining founder setup.
#pragma once
#include "../growth/field.hpp"
namespace {
namespace launch {
using namespace growth;
enum Policy { bare, random_weights, forager };
inline std::unique_ptr<Arena> create(unsigned seed,int policy,bool low,bool scattered,
                                     Rule rule=Rule{1,6,24,24,8,false,false}) {
    auto z=std::make_unique<Arena>(seed,rule,60,64,low);
    World& w=z->w;
    alignas(64) std::uint8_t raw[kStateBytes]{};
    const std::int64_t uid=1;
    initialize_kernel(raw,sizeof(raw),&uid,seed,0,nullptr,0);
    if (!scattered) {
        const auto* occupancy=field<std::uint16_t>(raw,kOccupancyOffset);
        std::copy_n(occupancy,kSites,field<std::uint16_t>(w.row,kOccupancyOffset));
        std::copy_n(field<std::uint16_t>(raw,kPositionOffset),kCapacity,w.positions());
        const auto* traits=field<std::int16_t>(raw,kTraitAllelesOffset);
        auto* transfer=field<std::int16_t>(w.row,kTraitAllelesOffset);
        for (int j=0;j<kInitialPopulation;++j)
            for (int a:{0,1}) for (int l=0;l<kTraitLoci;++l) {
                const auto k=trait_allele_index(a,l,j);
                transfer[k]=traits[k];
            }
    }
    const auto* source=field<std::int8_t>(raw,kPolicyAllelesOffset);
    auto* genes=field<std::int8_t>(w.row,kPolicyAllelesOffset);
    const auto key=rng_tick_key(w.header(),0);
    for (int j=0;j<kInitialPopulation;++j) {
        assert(w.alive(j) && w.ids()[j]==unsigned(1+j) && z->record[j].age==0);
        if (policy!=forager) {
            for (int a:{0,1}) for (int l=0;l<kPolicyLoci;++l) {
                const auto k=policy_allele_index(a,l,j);
                genes[k]=source[k];
                if (policy==random_weights) {
                    const auto draw=counter_rng32(key,kDomainInitialPolicy,w.ids()[j],a,l);
                    const int value=int(draw%5u)-2;
                    assert(source[k]==value || (l<kActions && source[k]==100));
                    genes[k]=std::int8_t(value);
                }
            }
        }
        express_genome(w.row,j);
    }
    if (policy==bare && !low && !scattered)
        assert(std::memcmp(raw,w.row,sizeof(raw))==0);
    return z;
}

struct Ancestry {
    std::vector<int> generation=std::vector<int>(kInitialPopulation+1);
    long born{},first_parent_birth{},founder_pairs{},longest{},first_tick{};
    long first_grow{},first_memory{};
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2) {
        assert(generation.size()==e.agent_id);
        const int distance=1+std::max(generation.at(e.parent_a_id),generation.at(e.parent_b_id));
        generation.push_back(distance);
        const auto tick=z.w.header()[kNextAbsoluteTick];
        if (!born) first_tick=tick;
        ++born;
        if (distance==1) ++founder_pairs;
        else if (!first_parent_birth) first_parent_birth=tick;
        longest=std::max(longest,long(distance));
        if (!first_grow && z.genes[j].size()>1) first_grow=tick;
        if (!first_memory && z.net[j].depth()>1) first_memory=tick;
    }
    void after(Arena&,std::uint64_t) {}
};
}
}
