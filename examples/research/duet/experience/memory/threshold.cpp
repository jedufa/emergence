// A separately evolving policy can use two mutable thresholds but no previous level.
#include "cell.hpp"

namespace {
using namespace memory;
static_assert(n==2 && loci==22);
constexpr Config cfg{1023,60,8,1,1,2,0,1,1};
void setup(State& z,bool donor) {
    auto* genes=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        field<std::int16_t>(z.w.row,kEnergyOffset)[j]=30;
        if (donor) {
            for (int h:{0,1}) genes[policy_allele_index(h,5,j)]=64/8-16;
            express_genome(z.w.row,j);
        }
    }
}
}
int main() {
    unsigned seed,host;
    if (!(std::cin>>seed>>host) || seed==host) return 2;
    auto src=std::make_unique<State>(seed,Env{1,1,1,96});
    setup(*src,true);
    const WorldRisk land(seed,8),garden(host,8);
    auto play=[&](State& z,std::string stage,int ticks,bool donor) {
        Run r(cfg);
        r.play(z,donor ? land : garden,ticks,donor ? 144 : 384,8,60,disconnect);
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& a=z.agents[j];
            const int e=field<std::int16_t>(z.w.row,kEnergyOffset)[j];
            const auto value=cfg.next(a.g,{1023,-1023},e,disconnect);
            assert(value==cfg.next(a.g,{-1023,1023},e,disconnect));
            for (int i=0;i<2;++i)
                assert(value[i]==clamp_int(cfg.weight(a.g.get(i))*(e-60)+8*a.g.get(i+n),-1023,1023));
        }
        std::cout << seed << ',' << host << ',' << n << ',' << stage;
        r.q.emit(z,true);
    };
    for (int i=1;i<=24;++i) {
        play(*src,"source"+std::to_string(i),2400,true);
        if (i!=6 && i!=24) continue;
        auto z=src->live() ? transplant(*src,host,entire) : std::make_unique<State>(*src);
        setup(*z,false);
        const std::string name=i==6 ? "early" : "late";
        play(*z,name+"_start",1800,false);
        play(*z,name,5400,false);
    }
    return std::cout.flush() ? 0 : 1;
}
