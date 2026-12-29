#pragma once
#include "native.hpp"

namespace {
struct Metrics {
    long actions[kActions]{}, earned{}, lost{}, empty{}, risk{}, bad{}, good{};
    long revisits{}, returns{}, returning_yield{}, repeated_yield{}, sites{}, relocated{};
    long gathers_after_good{}, after_good{}, gathers_after_bad{}, after_bad{};
    long probes{}, different{}, favors{}, avoids{};
    long at2400{}, at4800{}, entry_active{}, entry_units{}, entry_loops{};
    long memory_changes{}, gather_rest_changes{}, immediate_gain{}, immediate_loss{};
    long max_depth{}, max_active{}, births_with_memory{}, first_memory{}, low_stock{};
    long negative_experiences{}, alterations{};
};

// A visit means a nonempty harvest. A revisit repeats the individual's
// last harvested site. A return also requires leaving it in between.
// Stays, deaths, slot reuse and newborns are distinct events.
struct HistoryD4 {
    int last[kCapacity]{}, away[kCapacity]{}, previous[kCapacity]{}, depth[kCapacity]{};
    int used[kSites]{};
};

struct Census : Loop {
    using Loop::Loop;
    Metrics m{};
    HistoryD4 history{};
    // Pre-transition observation scratch, overwritten before every tick.
    int start[kCapacity]{}, alive{}, newborn[kCapacity]{};
    void charge(Arena& z,uint2 key,int* scores) {
        for (int j=0;j<kCapacity;++j) {
            start[j]=z.w.alive(j) ? z.w.positions()[j] : -1;
            newborn[j]=0;
        }
        alive=z.live();
        Loop::charge(z,key,scores);
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        Loop::birth(z,j,e,key);
        const auto a=z.by_id.at(e.parent_a_id), b=z.by_id.at(e.parent_b_id);
        newborn[j]=1+std::max(history.depth[a],history.depth[b]);
        m.max_depth=std::max(m.max_depth,long(newborn[j]));
        m.births_with_memory+=z.net[j].size()>0;
    }
    void value(const Arena& z,int j,const std::uint8_t* row,uint2 key,int action,bool bad) {
        Loop::value(z,j,row,key,action,bad);
        if (!z.net[j].size()) return;
        // Hold native scores, state and charge fixed. Replace only the
        // memory contribution at scoring by that from zero private state.
        int nil[kActions]{};
        int other=controller_action(row,j,memory::mask,key,0,nil);
        if (action==other) return;
        ++m.memory_changes;
        if (!((action==5 && !other) || (!action && other==5))) return;
        ++m.gather_rest_changes;
        const int site=field<std::uint16_t>(row,kPositionOffset)[j];
        const int stock=field<std::uint16_t>(row,kResourceOffset)[site];
        const auto* trait=field<std::int16_t>(row,kExpressedTraitOffset);
        const int bite=std::min(stock,4+(std::abs(int(trait[expressed_trait_index(2,j)]))&3));
        const int gain=(action==5 ? 1 : -1)*((bad ? -bite : bite)-1);
        m.immediate_gain+=std::max(0,gain);
        m.immediate_loss+=std::max(0,-gain);
    }
    void after(Arena& z,std::uint64_t t) {
        Loop::after(z,t);
        auto& w=z.w;
        m.max_active=std::max({m.max_active,long(alive),long(z.live())});
        for (int j=0;j<kCapacity;++j) {
            auto& h=history;
            if (start[j]>=0) {
                const int a=gate::action[j], bite=gate::amount[j], site=start[j];
                ++m.actions[a];
                const int stock=field<std::uint16_t>(w.row,kResourceOffset)[site]+std::abs(bite);
                m.low_stock+=stock<32;
                if (h.previous[j]>0) {
                    ++m.after_good;
                    m.gathers_after_good+=a==5;
                } else if (h.previous[j]<0) {
                    ++m.after_bad;
                    m.gathers_after_bad+=a==5;
                }
                h.previous[j]=bite;
                if (bite) {
                    if (!h.used[site]) ++m.sites;
                    h.used[site]=1;
                    if (h.last[j]==site+1) {
                        ++m.revisits;
                        m.repeated_yield+=bite;
                        if (h.away[j]) {
                            ++m.returns;
                            m.returning_yield+=bite;
                        }
                    }
                    h.last[j]=site+1;
                    h.away[j]=0;
                } else m.empty+=a==5;
                if (w.alive(j) && !newborn[j]) {
                    m.negative_experiences+=bite<0;
                    if (w.positions()[j]!=site) {
                        ++m.relocated;
                        h.away[j]=1;
                    }
                }
            }
            if (newborn[j]) {
                h.depth[j]=newborn[j];
                h.last[j]=h.away[j]=h.previous[j]=0;
            }
        }
    }
    void collect(const ReadingCounts& c) {
        m.risk+=c.risk; m.good+=c.good; m.bad+=c.bad;
        m.earned+=c.earned; m.lost+=c.lost;
        m.probes+=c.probes; m.different+=c.different;
        m.favors+=c.favors; m.avoids+=c.avoids;
        m.alterations+=c.altered;
        m.first_memory=first_unit;
        assert(m.good+m.bad+m.empty==m.actions[5] && m.returns<=m.revisits);
    }
};
}
