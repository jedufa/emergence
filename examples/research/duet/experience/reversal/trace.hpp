#pragma once
#include "weather.hpp"

namespace {
static_assert(loci==22);

// A sign of the algebraic difference aligned to the gather versus rest
// score. The competition with the other five actions is still native.
struct Orientation {
    int direction{};
    bool difference{};
    explicit Orientation(const Genes& g) {
        const auto d=differences(ranked,g);
        for (int i=0;i<n;++i) if (d[i]) {
            assert(!difference);
            difference=true;
            const int v=ranked.weight(g.get(i))*(g.get(out+5*n+i)-g.get(out+i));
            direction=(v>0)-(v<0);
        }
    }
};

struct Strand {
    std::uint64_t id{};
    unsigned side{},transmissions{},edits{};
};

struct Source : State {
    Strand map[kCapacity][2]{};
    bool tracking=false;
    explicit Source(unsigned seed) : State(seed,Env{1,1,1,96}) { at_thirty(*this,true); }

    void mark(bool trace) {
        tracking=trace;
        for (int j=0;j<kCapacity;++j) if (tracking && w.alive(j))
            for (unsigned k:{0u,1u}) map[j][k]={w.ids()[j],k,0,0};
    }

    void birth(int j,const LifecycleEventRow& e,uint2 key,int rate) {
        auto checkpoint=m.mutations;
        State::birth(j,e,key,rate);
        if (!tracking) return;
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        for (unsigned k:{0u,1u}) {
            const auto pid=k ? e.parent_b_id : e.parent_a_id;
            const int p=by_id.at(pid);
            assert(p!=j && w.alive(p) && w.ids()[p]==pid);
            const auto side=(bits>>k)&1u;
            auto& dst=map[j][k];
            dst=map[p][side];
            assert(dst.id);
            ++dst.transmissions;
            for (int i=0;i<loci;++i) {
                const int d=abs(agents[j].g.copy[k][i]-agents[p].g.copy[side][i]);
                assert(d<=1);
                dst.edits+=d;
                checkpoint+=d;
            }
        }
        assert(checkpoint==m.mutations);
    }

    void record(unsigned seed,const std::string& path) {
        assert(tracking);
        for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
            std::cout << "C," << seed << ',' << path << ',' << w.ids()[j];
            for (int k:{0,1}) {
                const auto& tag=map[j][k];
                std::cout << ',' << tag.id << ',' << tag.side << ',' << tag.transmissions
                          << ',' << tag.edits << ',';
                for (int v:agents[j].g.copy[k]) {
                    assert(v>=-3 && v<=3);
                    std::cout << v+3;
                }
            }
            std::cout << '\n';
        }
    }
};
}
