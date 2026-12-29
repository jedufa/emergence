// Diagnostic replay from founding. Same native controller and development
// protocol as world.cpp. No import or export of resumable reference saves.
#include "observe.hpp"
#include <numeric>

namespace {
struct Layout : d4::Environment {
    int sites[kSites], order[256], inverse[256];
    bool moving;
    int hazards[2]{};

    template<std::size_t N>
    void shuffle(int (&a)[N],unsigned stream) {
        std::iota(a,a+N,0);
        for (int i=int(N)-1;i>0;--i) {
            unsigned n=i+1,word,attempt=0;
            do {
                word=counter_rng32({d4::current.field,1u},stream,i,attempt++,0);
            } while (word<((0u-n)%n));
            std::swap(a[i],a[word%n]);
        }
    }

    Layout(unsigned seed,bool scatter,bool rotate):Environment(seed),moving(rotate) {
        if (scatter) shuffle(sites,0xd4000003u);
        else std::iota(sites,sites+kSites,0);
        shuffle(order,0xd4000004u);
        for (int i=0;i<256;++i) inverse[order[i]]=i;
        for (int k=0;k<2;++k) {
            const int pressure=k ? 384 : 144;
            for (int i=0;i<kSites;++i) hazards[k]+=Environment::spoiled(i,0,pressure);
        }
        // Verify the exact rank multiplicities over the whole scheduled
        // cycle, including every unmoved block-zero address.
        int tally[256]{};
        for (int b=0;b<(moving ? 256 : 1);++b) {
            int count[256]{};
            for (int i=0;i<kSites;++i) {
                int p=patch(i,8*b);
                assert(p>=0 && p<256 && (b || p==16*(sites[i]/64)+sites[i]%32/2));
                ++count[p];
                if (!i) ++tally[p];
            }
            for (auto v:count) assert(v==4);
        }
        for (int p=0;p<256;++p) {
            assert(order[inverse[p]]==p);
            if (moving) assert(tally[p]==1);
        }
    }
    int patch(int i,std::uint64_t t) const {
        const int j=sites[i],p=16*(j/64)+(j%32)/2;
        return moving ? order[(inverse[p]+t/8)%256] : p;
    }
    bool spoiled(int i,std::uint64_t t,int pressure) const {
        int p=patch(i,t);
        return Environment::spoiled(64*(p/16)+2*(p%16),t,pressure);
    }
};
}

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const int arm=std::stoi(argv[4]);
    assert(arm>=0 && arm<4);
    const auto path=std::string(argv[1])+"/";
    d4::configure({field_key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    auto& z=*model;
    initialize(z,seed,true);
    auto meter=std::make_unique<Census>(path+"prefix");
    auto& w=*meter;
    w.pool=true;
    w.mode=1;
    Layout env(seed,arm&1,arm&2);
    Budget b;
    Test audit;
    audit.inspect=true;
    for (int i=1;i<=blocks;++i) {
        w.q={};
        const auto c=play(z,env,span,144,true,audit,w);
        w.collect(c);
        assert(c.checks==w.q.audited && w.closed);
        ++b.completed;
        b.ticks+=c.ticks; b.decisions+=c.decisions; b.births+=c.births;
        b.paid+=w.q.paid; b.checks+=c.checks;
        if (i==1) w.m.at2400=c.active;
        if (i==2) w.m.at4800=c.active;
    }
    keep_state(z,path+"entry");
    const auto n=z.live(); const auto mutation=z.w.header()[kMutationCount];
    const auto before=w.m.risk;
    w.pool=false;
    w.frozen=true;
    w.q={};
    const auto c=play(z,env,challenge,384,false,Test{},w);
    w.collect(c);
    assert(z.w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w.audited_births);
    keep_state(z,path+"normal");
    std::cout<<env.hazards[0]<<' '<<env.hazards[1]<<' '<<w.m.at2400<<' '<<w.m.at4800
             <<' '<<n<<' '<<c.active<<' '<<b.ticks+c.ticks<<' '<<b.decisions+c.decisions
             <<' '<<b.births+c.births<<' '<<w.m.risk<<' '<<w.m.actions[5]<<' '<<w.m.earned
             <<' '<<w.m.lost<<' '<<b.paid+w.q.paid<<' '<<c.ticks<<' '<<c.births
             <<' '<<c.decisions<<' '<<w.m.risk-before<<'\n';
    return std::cout.flush() ? 0 : 1;
}
