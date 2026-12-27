// Track two physical copies of a linked W32 circuit through sexual inheritance.
#pragma once
#include "../memory/cell.hpp"
namespace {
namespace contest {
using namespace memory;
static_assert(n==2 && loci==22 && kInitialPopulation==256);
constexpr Config cfg{1023,0,0,1,1,2,7,1,1};
constexpr int tag=rec; // A self connection, structurally inaccessible at any rank.
enum Kind { none, evolved, severed };

void set(Copy& c,int type) {
    if (type==none) c={};
    if (type==severed) {
        c[rec+1]=0;
        c[rec+2]=0;
    }
}

struct Arrangement {
    std::array<int,kCapacity> rank{};
    explicit Arrangement(State& z) {
        auto& w=z.w;
        std::vector<std::pair<unsigned,int>> order;
        const auto key=rng_tick_key(w.header(),0);
        for (int j=0;j<kCapacity;++j) if (w.alive(j))
            order.emplace_back(counter_rng32(key,0x71cf2bu,w.ids()[j],0,0),j);
        assert(order.size()==kInitialPopulation);
        std::sort(order.begin(),order.end());
        for (int j=0;j<kInitialPopulation;++j) rank[order[j].second]=j;
    }
    void assign(State& z,int num,int minority,int resident,bool half=false) const {
        auto& w=z.w;
        assert(num>=0 && num<=kInitialPopulation && z.live()==kInitialPopulation);
        const auto key=rng_tick_key(w.header(),0);
        for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
            auto& g=z.agents[j].g;
            auto draw=counter_rng32(key,0x71cf2cu,w.ids()[j],0,0);
            for (int h:{0,1}) {
                const bool marked=rank[j]<num && (!half || int(draw&1u)==h);
                auto& c=g.copy[h];
                set(c,marked ? minority : resident);
                c[tag]=std::int8_t(marked);
            }
            assert(!cfg.incoming(g,0,0));
        }
    }
};

struct Stats {
    int marked{},carriers{},two{},exact{},het_exact{},hom_exact{};
    explicit Stats(State& z) {
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& g=z.agents[j].g;
            for (int h:{0,1}) assert(g.copy[h][tag]==0 || g.copy[h][tag]==1);
            const int count=g.get(tag);
            marked+=count;
            carriers+=count>0;
            two+=count==2;
            auto ch=differences(cfg,g);
            if (ch[0] || ch[1]) {
                ++exact;
                het_exact+=count==1;
                hom_exact+=count==2;
            }
        }
        assert(marked==carriers+two && carriers<=z.live());
    }
    void print() const {
        for (int v:{marked,carriers,two,exact,het_exact,hom_exact}) std::cout << ',' << v;
    }
};
std::unique_ptr<State> source(unsigned seed) {
    auto src=std::make_unique<State>(seed,Env{1,1,1,96});
    Run r(cfg);
    const WorldRisk landscape(seed,8);
    for (int k=1;k<=6;++k) r.play(*src,landscape,2400,224,8,31);
    return src;
}
}  // namespace contest
}  // namespace
