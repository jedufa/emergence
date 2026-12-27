// Artificial W32 world with unannounced, locally persistent harvest risk.
// No sign input. A circuit can observe its own realized change in energy.
#pragma once
#include "../flux.hpp"

namespace {
namespace experience {
using namespace duet;
enum Mode { own, blind, inverted, unrelated, immediate, delayed, food_only, no_food,
            first_only, last_only, swap_pair, flatten_food, drop_opposed, keep_opposed };
struct WorldRisk {
    unsigned seed;
    int length;
    unsigned stamp[kSites]{};
    WorldRisk(unsigned value,int interval) : seed(value), length(interval) {
        assert(length>=1 && length<=512);
        for (int j=0;j<kSites;++j)
            stamp[j]=high_product(counter_rng32({seed,1u},0x71cf23u,j,0,0),unsigned(length));
    }
    bool bad(int site,std::uint64_t t,int risk) const {
        const auto block=(t+stamp[site])/unsigned(length);
        const auto x=counter_rng32({seed,1u},0x71cf21u,site,block,0);
        return int(x&1023u)<risk;
    }
};
struct Observation {
    long bad_sites{},risky_attempts{},gathers{},positive{},negative{},t{},decisions{};
    long previous[3]{},after[3]{};
};
struct Audit {
    long checked{}, paired{}, up{}, down{}, both{}, neither{};
    void emit() const {
        std::cout << ',' << checked << ',' << paired << ',' << up << ',' << down << ',' << both << ',' << neither;
    }
};
struct Economy {
    int credit=60;
    bool symmetric=false;
    int fee=30;
};
// This option gives the circuit two unprocessed readings from one tick.
// The zero value leaves every original input mode unchanged.
enum ReadingPair { no_pair, full_pair, centered_pair, bin_pair, fine_pair };
inline int scale_energy(int e,ReadingPair sensor) {
    switch (sensor) {
        case full_pair: return e;
        case centered_pair: return e-32;
        case bin_pair: return clamp_i8(e/8-16)+12;
        case fine_pair: return e/2-16;
        default: std::abort();
    }
}
// Removing one channel from a particular class of units keeps all
// feedback terms and the other units' responses unchanged at this step.
inline Hidden pair_update(const Genes& g,const Hidden& h,int first,int last,int mode,bool intake) {
    if (mode==blind) first=last=0;
    if (mode==swap_pair) std::swap(first,last);
    if (mode==last_only || (mode==flatten_food && intake)) first=last;
    if (mode==first_only) last=first;
    Hidden y=g.next(h,first,last,mode!=immediate);
    if (mode==drop_opposed || mode==keep_opposed) {
        const auto flat=g.next(h,last,last);
        for (int i=0;i<n;++i) {
            const bool opposed=g.get(i)!=0 && g.get(i)==-g.get(i+n);
            if (opposed==(mode==drop_opposed)) y[i]=flat[i];
        }
    }
    return y;
}
struct Rig {
    std::array<int,kCapacity> prev{},lag{};
    Observation m;
    Audit audit;
    std::array<Hidden,kCapacity> before{};
    std::array<bool,kCapacity> sampled{};
    std::array<int,kCapacity> distance{};
    void play(State& z,const WorldRisk& env,int steps,int risk,int mu,int mode,bool freeze,int removal=1,bool observe=false,
              int transport=0,int minimum=30,Economy economy={},ReadingPair sensor=no_pair) {
        assert(1<=economy.fee && economy.fee<=30);
        assert(1<=economy.credit && economy.credit<=2*economy.fee);
        const auto active_laws=laws | (economy.symmetric ? std::uint64_t(kSymmetricJungle) : 0u);
        assert(!transport || (!removal && transport>=4));
        assert(minimum>=30 && minimum<=100);
        assert(!freeze || !mu);
        assert(sensor==no_pair ? mode<=no_food :
               (mode==own || mode==blind || mode==immediate || mode>=first_only));
        assert(0<=risk && risk<=1024 && steps>0 && mode>=own && mode<=keep_opposed);
        z.reset();
        bool gained[kCapacity]{};  // Positive intake and net gain in this window.
        m={};
        audit={};
        assert(!observe || (freeze && mode==own));
        auto& w=z.w;
        int score[kCapacity*kActions],intake[kCapacity],actions[kCapacity];
        int old[kCapacity];
        std::uint64_t uid[kCapacity];
        std::uint8_t spoiled[kSites]{};
        int old_site[kCapacity];
        const auto births=w.header()[kBirthCount];
        auto* e=field<std::int16_t>(w.row,kEnergyOffset);
        for (int k=0;k<steps && z.live();++k) {
            const auto tick=w.header()[kNextAbsoluteTick];
            if (transport) ecology::diffuse(field<std::uint16_t>(w.row,kWasteOffset),transport);
            if (removal && tick%removal==0) {
                auto* trash=field<std::uint16_t>(w.row,kWasteOffset);
                for (int i=0;i<kSites;++i) trash[i]-=trash[i]!=0;
            }
            const auto key=rng_tick_key(w.header(),tick);
            ++m.t;
            m.decisions+=z.live();
            for (int j=0;j<kCapacity;++j) {
                old_site[j]=-1;
                if (!w.alive(j)) continue;
                uid[j]=w.ids()[j];
                old[j]=e[j];
                const int site=w.positions()[j];
                old_site[j]=site;
                const auto& a=z.agents[j];
                a.g.scores(a.h,z.env.gain,score+j*kActions);
                spoiled[site]=env.bad(site,tick,risk);
                m.bad_sites+=spoiled[site];
                ++m.previous[1+prev[j]];
            }
            const bool check=observe && tick%19==7;
            int expected[kCapacity]{};
            if (check) {
                // Use the same native state as the actual action competition.
                alignas(64) std::uint8_t shadow[kStateBytes];
                std::memcpy(shadow,w.row,kStateBytes);
                const auto mask=active_laws & ~kMutation;
                for (int site=0;site<kSites;++site)
                    (void)update_site(shadow,site,tick,key,mask,nullptr,false);
                for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
                    expected[j]=controller_action(shadow,j,mask,key,0,score+j*kActions);
                    ++audit.checked;
                    if (!sampled[j]) continue;
                    // Sampled only after a nonempty gather by this same individual.
                    // Gathering precludes reproduction and movement in that tick.
                    const auto& a=z.agents[j];
                    if (sensor==no_pair) assert(a.g.next(before[j],prev[j],0)==a.h);
                    unsigned choices=0;
                    for (int i=0;i<2;++i) {
                        int extra[kActions];
                        const int d=i ? 1 : -1;
                        const int x=sensor==no_pair ? d : scale_energy(e[j]-d*distance[j],sensor);
                        const int y=sensor==no_pair ? 0 : scale_energy(e[j],sensor);
                        const auto after=a.g.next(before[j],x,y);
                        if (d==prev[j]) assert(after==a.h);
                        a.g.scores(after,z.env.gain,extra);
                        int action=controller_action(shadow,j,mask,key,0,extra);
                        if (d==prev[j]) assert(action==expected[j]);
                        choices |= unsigned(action==5)<<i;
                    }
                    ++audit.paired;
                    audit.neither+=choices==0;
                    audit.down+=choices==1;
                    audit.up+=choices==2;
                    audit.both+=choices==3;
                }
            }
            advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),
                w.events,kEventRowsPerTick,&w.count,1,freeze ? (active_laws & ~kMutation) : active_laws,
                minimum,nullptr,spoiled,actions,score,intake);
            assert(w.header()[kStatus]==0 && w.header()[kNextAbsoluteTick]==tick+1);
            assert(w.header()[kActiveCount]+w.header()[kDeathCount]==kInitialPopulation+w.header()[kBirthCount]);
            // All mating decisions have already committed. At minimum >=30
            // every selected parent could pay the kernel fee. Redistribute
            // within a recorded family before any new individual observes
            // its energy. No parent is identified by an obsolete slot.
            if (economy.fee<30) {
                for (int j=0;j<kCapacity;++j) {
                    const auto& birth=w.events[kCapacity+j];
                    if (birth.event_kind!=2) continue;
                    for (auto id : {birth.parent_a_id,birth.parent_b_id}) {
                        const int parent=z.by_id.at(id);
                        assert(w.alive(parent) && w.ids()[parent]==id && actions[parent]==0);
                        assert(e[parent]>=0 && e[parent]<=32767-30+economy.fee);
                        e[parent]=std::int16_t(e[parent]+30-economy.fee);
                    }
                }
            }
            z.by_id.resize(w.header()[kNextAgentId]);
            for (int j=0;j<kCapacity;++j) {
                if (old_site[j]>=0) {
                    if (check) assert(actions[j]==expected[j]);
                    if (actions[j]==5) {
                        ++m.gathers;
                        m.risky_attempts+=spoiled[old_site[j]];
                        ++m.after[1+prev[j]];
                    }
                    if (intake[j]) assert(actions[j]==5 && (intake[j]<0)==bool(spoiled[old_site[j]]));
                    if (intake[j]>0) { m.positive+=intake[j]; ++z.m.good; }
                    if (intake[j]<0) { m.negative-=intake[j]; ++z.m.bad; }
                    if (w.alive(j) && w.ids()[j]==uid[j]) {
                        // Only the same surviving individual observes its own energy delta.
                        const int delta=(e[j]>old[j])-(e[j]<old[j]);
                        if (intake[j]>0 && delta>0) gained[j]=true;
                        int x=delta;
                        if (mode==blind) x=0;
                        if (mode==inverted) x=-delta;
                        if (mode==unrelated && delta) x=sign(counter_rng32(key,0x71cf22u,uid[j],0,0));
                        if (mode==delayed) x=lag[j];
                        if (mode==food_only && !intake[j]) x=0;
                        if (mode==no_food && intake[j]) x=0;
                        lag[j]=delta;
                        if (observe) {
                            sampled[j]=intake[j] && delta;
                            if (sensor!=no_pair) {
                                distance[j]=abs(int(e[j])-old[j]);
                                sampled[j]=sampled[j] && e[j]-distance[j]>=1 && e[j]+distance[j]<=32767;
                            }
                            before[j]=z.agents[j].h;
                        }
                        prev[j]=delta;
                        auto& a=z.agents[j];
                        if (sensor==no_pair) {
                            a.h=a.g.next(a.h,x,0,mode!=immediate);
                        } else {
                            a.h=pair_update(a.g,a.h,scale_energy(old[j],sensor),
                                            scale_energy(e[j],sensor),mode,intake[j]!=0);
                        }
                    }
                }
                const auto& event=w.events[kCapacity+j];
                if (event.event_kind==2) {
                    if (economy.credit<minimum) {
                        for (auto id : {event.parent_a_id,event.parent_b_id}) {
                            const int parent=z.by_id.at(id);
                            // The counted breeders were born in this same window.
                            if (z.agents[parent].born) assert(gained[parent]);
                        }
                    }
                    z.birth(j,event,key,mu);
                    gained[j]=false;
                    // Optional one-time construction cost in the serial study only.
                    assert(e[j]==60);
                    e[j]=std::int16_t(economy.credit);
                    prev[j]=lag[j]=0;
                    sampled[j]=false;
                }
            }
        }
        assert(long(w.header()[kBirthCount]-births)==z.m.births);
        assert(m.previous[0]+m.previous[1]+m.previous[2]==m.decisions);
        assert(m.after[0]+m.after[1]+m.after[2]==m.gathers);
    }
};
struct Probe {
    long g[3][5]{};
    long contexts{};
    void run(State& z) {
        assert(z.w.header()[kNextAbsoluteTick]==0);
        const auto key=rng_tick_key(z.w.header(),0);
        auto* e=field<std::int16_t>(z.w.row,kEnergyOffset);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& gene=z.agents[j].g;
            const auto old=e[j];
            contexts+=7;
            for (int x:{-1,0,1}) {
                auto h=gene.next({},x,0);
                for (int t=1;t<=16;++t) {
                    if ((t&(t-1))==0) {
                        int extra[kActions];
                        gene.scores(h,z.env.gain,extra);
                        for (int energy=8;energy<=56;energy+=8) {
                            e[j]=energy;
                            g[x+1][__builtin_ctz(unsigned(t))]+=controller_action(z.w.row,j,laws,key,0,extra)==5;
                        }
                    }
                    h=gene.next(h,0,0);
                }
            }
            e[j]=old;
        }
    }
};
}  // namespace experience
}  // namespace
