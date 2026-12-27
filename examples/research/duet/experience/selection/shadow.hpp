// Artificial W32 agents. Silent copies follow the exact same chromosome pedigree.
#pragma once
#include "../memory/cell.hpp"

namespace {
namespace selection {
using namespace memory;
static_assert(n==2 && loci==22);
constexpr int copies=4;
constexpr Config cfg{1023,0,0,1,1,2,0,1,1};

inline Copy transmit(Copy x,uint2 key,std::uint64_t child,int parent,int domain,int mu) {
    for (int k=0;k<loci;k+=4) {
        const auto v=counter_rng4x32(key,domain,child,parent,k/4);
        const unsigned draws[]={v.x,v.y,v.z,v.w};
        for (int q=0;q<4 && k+q<loci;++q) {
            const unsigned v=draws[q];
            if (int(v&1023u)>=mu) continue;
            x[k+q]=std::int8_t(clamp_int(x[k+q]+(v&1024u ? 1 : -1),-3,3));
        }
    }
    return x;
}

struct Observed : State {
    using State::State;
    std::array<Genes,copies> silent[kCapacity]{};
    void birth(int slot,const LifecycleEventRow& e,uint2 key,int rate) {
        assert(rate==8);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        State::birth(slot,e,key,rate);
        for (int i:{0,1}) {
            const auto pid=i ? e.parent_b_id : e.parent_a_id;
            const int p=by_id.at(pid);
            const int h=(bits>>i)&1u;
            assert(slot!=p && w.ids()[p]==pid);
            // Recover every selected allele independently from the recorded pair.
            const auto active=transmit(agents[p].g.copy[h],key,e.agent_id,i,0x71cf03,rate);
            assert(active==agents[slot].g.copy[i]);
            for (int q=0;q<copies;++q)
                silent[slot][q].copy[i]=transmit(silent[p][q].copy[h],key,e.agent_id,i,0x71cf90+q,rate);
        }
    }
};

struct Census {
    long path{},motor{},gather{},loop{};
    void add(const Genes& g) {
        const auto delta=differences(cfg,g);
        loop+=cfg.incoming(g,0,0) || cfg.incoming(g,1,1) ||
              (cfg.incoming(g,0,1) && cfg.incoming(g,1,0));
        if (!delta[0] && !delta[1]) return;
        ++path;
        // Score change attributable only to the classified channels, for a
        // positive unit change relative to a tie. Includes cancellation.
        int scores[kActions]{};
        for (int k=0;k<kActions;++k) for (int i=0;i<n;++i) if (delta[i])
            scores[k]+=cfg.weight(g.get(i))*g.get(out+k*n+i);
        const auto [low,high]=std::minmax_element(scores,scores+kActions);
        motor+=*high!=*low;
        gather+=scores[5]>scores[0];
    }
    void emit() const {
        assert(gather<=motor && motor<=path);
        std::cout << ',' << path << ',' << motor << ',' << gather << ',' << loop;
    }
};
}  // namespace selection
}  // namespace
