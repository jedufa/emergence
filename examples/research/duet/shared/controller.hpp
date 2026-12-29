// Included after W32 RNG and policy helpers in the native translation unit.
#pragma once
namespace duet {
enum Arm : unsigned { active, masked, inactive, uninformative, adaptive, baseline };
struct Config {
    unsigned origin, field, states, arm, cost, d4, gaps, gap[16];
};
struct Genome {
    std::uint8_t table[96];  // 8 x 3 x 3 transition, then 8 x 3 action
};
struct Observation {
    int tick, cue, feedback, before, after, action, masked_action, energy;
};
struct Overlay {
    Config config;
    Genome genome[kCapacity];
    unsigned state[kCapacity], paid[kCapacity], mutations[kCapacity];
    Observation last[kCapacity];  // pre-birth slot, including fatal decisions
    std::uint8_t spoiled[kSites]; // scratch, populated on demand
};
static_assert(sizeof(Config)==92 && sizeof(Genome)==96 && sizeof(Observation)==32);
static_assert(sizeof(Overlay)==92+kCapacity*(96+12+32)+kSites);
static_assert(kActions==7);

// Gaps are visible spans followed by one blank tick. The polarity changes
// exactly once after each blank. There is no mutable pending-toggle flag.
struct Phase { bool blank, reversed; };
__device__ inline Phase phase(const Config& c,unsigned tick) {
    unsigned period=0;
    for (unsigned i=0;i<c.gaps;++i) period+=c.gap[i]+1;
    unsigned flips=tick/period*c.gaps;
    tick%=period;
    for (unsigned i=0;i<c.gaps;++i) {
        if (tick<=c.gap[i]) return {tick==c.gap[i],bool(flips&1)};
        tick-=c.gap[i]+1;
        ++flips;
    }
    return {false,false}; // unreachable with a validated schedule
}

__device__ inline unsigned transition(const Genome& g,unsigned arm,unsigned state,
                                      int cue,int feedback) {
    if (arm==baseline) return 0;
    if (arm==adaptive) return cue && feedback ? unsigned(cue==feedback) : state;
    if (arm==uninformative) feedback=0;
    return g.table[9*state+3*(cue+1)+feedback+1];
}
__device__ inline int readout(const Genome& g,unsigned arm,unsigned state,int cue) {
    if (arm==inactive || arm==baseline) return -1;
    if (arm==masked) state=0;
    if (arm==adaptive) return !cue ? -1 : (state==unsigned(cue>0) ? 5 : 1);
    return g.table[72+3*state+cue+1];
}

__device__ inline int decide(Overlay& s,std::uint8_t* row,int j,uint2 key,
                             std::uint64_t mask,std::uint64_t tick) {
    const auto& c=s.config;
    const unsigned site=field<std::uint16_t>(row,kPositionOffset)[j];
    const unsigned patch=(site/64)*16+(site%32)/2;
    const Phase p=phase(c,tick);
    // D4's frozen hidden patch ranks. Only a coarse marker is visible.
    const unsigned rank=counter_rng32({c.field,1u},0xd4000001u,patch,0,0)&1023u;
    const int marker=rank<512 ? -1 : 1;
    const int cue=p.blank ? 0 : marker;
    const auto& g=s.genome[j];
    const unsigned before=s.state[j];
    const int favored=readout(g,c.arm,before,cue);
    int scores[kActions]={};
    if (favored>=0) scores[favored]=384;
    const int action=controller_action(row,j,mask,key,0,scores);
    int alternate=action;
    const int other=readout(g,c.arm,0,cue);
    if (other!=favored) {
        if (favored>=0) scores[favored]=0;
        if (other>=0) scores[other]=384;
        alternate=controller_action(row,j,mask,key,0,scores);
    }

    // Only a gatherer occupies its harvest site. The effects kernel debits
    // this same stock, with no competing writer before the harvest.
    const auto offset=counter_rng32({c.field,1u},0x71d114u,site,tick%2,0)&7u;
    const unsigned noise=counter_rng32({c.field,1u},0x71d115u,site,
                                      (tick/2+offset)/8,tick%2)&1023u;
    const bool bad=c.d4 ? (p.reversed ? rank>=880 : rank<144) : noise<144;
    s.spoiled[site]=bad;
    const int feedback=action==5 && field<std::uint16_t>(row,kResourceOffset)[site]
                       ? (bad ? -1 : 1) : 0;
    const unsigned after=transition(g,c.arm,before,cue,feedback);
    auto& energy=field<std::int16_t>(row,kEnergyOffset)[j];
    s.last[j]={int(tick),cue,feedback,int(before),int(after),action,alternate,energy};
    s.state[j]=after;
    const auto uid=field<std::uint64_t>(row,kAgentIdOffset)[j];
    if (c.arm!=baseline && (counter_rng32(key,0x71d2c0u,uid,0,0)&127u)<c.cost) {
        --energy;
        ++s.paid[j];
    }
    return action;
}

__device__ inline void born(Overlay& s,std::uint8_t* row,int a,int b,int child,
                            uint2 key,bool mutate) {
    auto* energy=field<std::int16_t>(row,kEnergyOffset);
    energy[a]+=15;
    energy[b]+=15;
    energy[child]=30;
    auto* policy=field<std::int32_t>(row,kExpressedPolicyOffset);
    for (int k=0;k<kActions;++k) policy[expressed_policy_index(k,3,child)]&=0xff00ffffu;
    const auto uid=field<std::uint64_t>(row,kAgentIdOffset)[child];
    const auto draw=counter_rng4x32(key,0xd2000002u,uid,0,0);
    auto& g=s.genome[child];
    g=s.genome[(draw.x&1) ? a : b];
    s.state[child]=0;
    // One point opportunity per birth. Only expressed rows are mutable.
    if (mutate && !(draw.y&7)) {
        const unsigned n=s.config.states;
        const unsigned k=(std::uint64_t(draw.z)*(12*n))>>32;
        const unsigned locus=k<9*n ? k : 72+k-9*n;
        const unsigned radix=k<9*n ? n : kActions;
        auto& v=g.table[locus];
        v=(v+1+((std::uint64_t(draw.w)*(radix-1))>>32))%radix;
        ++s.mutations[child];
    }
}

__device__ inline unsigned transport(const std::uint16_t* waste,int site) {
    int value=waste[site];
    for (int d=1;d<=4;++d)
        value+=(int(waste[movement_target(site,d)])-int(waste[site]))/4;
    return value;
}
}
