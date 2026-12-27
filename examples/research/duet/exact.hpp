// Exhaust every older input history at the recipient's pre-selection native state.
#pragma once
#include "probe.hpp"
#include <map>
#include <set>

namespace {
namespace duet {
struct Exact {
    long decodes{},any{},all{},bins{},active{},widest{};
    void emit() const {
        std::cout << ',' << decodes << ',' << any << ',' << all << ',' << bins
                  << ',' << active << ',' << widest;
    }
};
// The value at a state records which categories can end there. Enumerating
// the previous two input pairs from every reachable state admits all prefixes.
std::map<Hidden,int> endings(const Genes& g,int a,int b,bool feedback) {
    std::set<Hidden> seen{Hidden{}};
    std::vector<Hidden> queue(1);
    for (size_t j=0;j<queue.size();++j) {
        const auto h=queue[j];
        for (int x:{-1,1}) for (int y:{-1,1}) {
            Hidden z=g.next(h,x,y,feedback);
            if (seen.insert(z).second) queue.push_back(z);
        }
    }
    assert(queue.size()<=2401);  // 4 units, each in [-3,3].
    std::map<Hidden,int> out;
    for (const auto& h:queue) for (int x:{-1,1}) for (int y:{-1,1}) {
        const auto earlier=g.next(h,x,y,feedback);
        for (int u:{-1,1}) for (int v:{-1,1}) {
            const int category=2*(x!=a)+(v!=b);
            out[g.next(earlier,u,v,feedback)] |= 1<<category;
        }
    }
    return out;
}

Exact exact(State& s, bool feedback=true) {
    static_assert(n==4 && loci==56);
    assert(s.env.b_lag==1 && s.w.header()[kNextAbsoluteTick]==0);
    Exact total;
    const auto key=rng_tick_key(s.w.header(),0);
    auto* e=field<std::int16_t>(s.w.row,kEnergyOffset);
    for (int j=0;j<kCapacity;++j) if (s.w.alive(j)) {
        const auto& g=s.agents[j].g;
        bool active=false;
        for (int i=0;i<n;++i) active |= g.get(intercept+i)!=0;
        total.active+=active;
        auto labels=endings(g,s.env.map_a,s.env.map_b,feedback);
        total.widest=std::max(total.widest,long(labels.size()));
        bool separates=true;
        for (auto& [h,label]:labels) if ((label&9) && (label&6)) separates=false;
        if (!separates) continue;
        ++total.decodes;
        const auto saved=e[j];
        int pass=0;
        for (int energy=8;energy<=56;energy+=8) {
            e[j]=std::int16_t(energy);
            bool ok=true;
            for (auto& [h,label]:labels) {
                int extra[kActions];
                g.scores(h,s.env.gain,extra);
                const bool gathers=controller_action(s.w.row,j,laws,key,0,extra)==5;
                if (gathers!=bool(label&9)) { ok=false; break; }
            }
            pass+=ok;
        }
        e[j]=saved;
        total.bins+=pass;
        total.all+=pass==7;
        total.any+=pass!=0;
    }
    return total;
}
}  // namespace duet
}  // namespace
