// Serial, isolated diagnostic copies. Only the two natural equal rows
// verified against the terminal frame are in the scope of this test.
#include "upbringing.hpp"
namespace terminal {
constexpr int entry=72000;
#define main unused_garden_main
#include "garden.cpp"
#undef main
}

namespace {
enum Mode { intact, flatten, reflect, two, three, four, six, zero, parity, count_modes };
constexpr int depth[]{128,128,128,2,3,4,6,0,128};

struct Held : Layout {
    unsigned displacement,quarter;
    Held(unsigned seed,unsigned map,unsigned phase,unsigned step)
        :Layout(seed,false,true,step),displacement(7200+phase),quarter(map%4) {
        shuffle(sites,0xd4000030u+map);
    }
    bool spoiled(int site,std::uint64_t t,int pressure) const {
        return Layout::spoiled(site,t+displacement*rate+quarter*rate/4,pressure);
    }
};

struct Measure : Tracker {
    using Scores=std::array<int,kActions>;
    const Held& terrain;
    int j,mode,site{},changed{};
    Scores correction{},charged{},shift[2]{};
    Measure(const Held& env,int slot,int m):Tracker(128),terrain(env),j(slot),mode(m) {
        assert(!pool && !(memory::mask & kRandomTies));
    }
    void birth(Arena&,int,const LifecycleEventRow&,uint2) {std::abort();}
    void charge(Arena& z,uint2 key,int* scores) {
        auto* current=scores+kActions*j;
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        site=z.w.positions()[j];
        const int e=gate::before[j]=field<std::int16_t>(z.w.row,kEnergyOffset)[j];
        assert((!h.age || h.back(1)==e) && net.h[0]==net.h[1] && z.env.gain==96);
        auto output=[&](int value) {
            Scores out;
            const int v[2]{value,value};
            net.scores(v,z.env.gain,out.data());
            return out;
        };
        auto replay=[&](int keep,int lag=0,int value=0) {
            int v[6]{};
            h.replay(net,limit,v,keep,lag,value);
            assert(v[0]==v[1]);
            return output(v[0]);
        };
        const Scores real=output(net.h[0]);
        const Scores reading=replay(depth[mode]);
        assert(std::equal(reading.begin(),reading.end(),current));
        Scores use=reading;
        if (mode==parity) use=output(30*(h.age%2));
        if (mode<=reflect && h.age>=7) {
            const int replacement[]{h.back(6),std::max(1,2*h.back(7)-h.back(6))};
            for (int k=0;k<2;++k) {
                const auto probe=replay(128,7,replacement[k]);
                if (mode==k+1) use=probe;
                if (mode==intact)
                    for (int a=0;a<kActions;++a) shift[k][a]=probe[a]-real[a];
            }
        }
        changed=use!=real;
        // Apply only the private term. The host chooses the actual action.
        std::copy(use.begin(),use.end(),current);
        Tracker::charge(z,key,scores);
        gate::fee[j]=fee[j];
        std::copy_n(current,kActions,charged.begin());
        for (int a=0;a<kActions;++a) correction[a]=current[a]-use[a];
    }
    void after(Arena& z,std::uint64_t t) {
        const int a=gate::action[j],amount=gate::amount[j];
        assert(z.w.positions()[j]==movement_target(site,a));
        const int stock=field<std::uint16_t>(z.w.row,kResourceOffset)[site]+std::abs(amount);
        const int extra=a>=1 && a<=4 ? movement_debit(z.w.row,j,nullptr) : 0;
        std::cout<<site<<' '<<stock<<' '<<terrain.spoiled(site,t,384)<<' '<<gate::fee[j]
                 <<' '<<a<<' '<<amount<<' '<<extra<<' '<<gate::ready[j]
                 <<' '<<field<std::int16_t>(z.w.row,kHealthOffset)[j]<<' '<<z.live()<<' '<<changed;
        // Native scores including any bin correction, excluding private output.
        for (int i=0;i<kActions;++i) std::cout<<' '<<score_capture[i]+correction[i];
        if (mode==intact) for (auto& delta:shift) {
            Scores scores;
            for (int i=0;i<kActions;++i) scores[i]=score_capture[i]+charged[i]+delta[i];
            const int other=std::max_element(scores.begin(),scores.end())-scores.begin();
            std::cout<<' '<<(t<7 ? -1 : other+8*(delta!=Scores{}));
        }
        std::cout<<'\n';
    }
};

void run_copy(const Arena& src,int j,const Held& env,int mode) {
    auto z=std::make_unique<Arena>(src);
    Measure meter(env,j,mode);
    gate::stats={};
    Test test;
    test.keep=depth[mode];
    if (test.keep && test.keep<128) test.replace=test.from=1; // force replay even at width two
    const auto c=play(*z,env,terminal::horizon,384,false,test,meter);
    assert(c.ticks==c.decisions && c.ticks==gate::stats.checked && !c.births &&
           !z->w.header()[kMutationCount] && !z->w.header()[kBirthCount]);
    std::cout<<"end "<<c.ticks<<' '<<c.active<<' '<<c.earned<<' '<<c.lost<<' '<<c.gathers
             <<' '<<c.risk<<' '<<c.good<<' '<<c.bad<<' '<<meter.q.paid<<'\n';
}
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    std::ios::sync_with_stdio(false);
    constexpr unsigned seed=1140564972u;
    d4::configure({1325474834u,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto source=std::make_unique<terminal::Donors>(argv[1]);
    auto fresh=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*fresh,seed,true);
    int sites[6],slots[8];
    unsigned phases[12];
    std::uint64_t ids[8];
    for (auto& p:phases) if (!(std::cin>>p) || !p || p>255) return 2;
    for (auto& s:sites) if (!(std::cin>>s) || s<0 || s>=kSites) return 2;
    for (int k=0;k<8;++k)
        if (!(std::cin>>slots[k]>>ids[k]) || slots[k]<0 || slots[k]>=kCapacity) return 2;
    for (int map=0;map<12;++map) for (int rate:{4,32}) {
        Held env(seed,map,phases[map],rate);
        for (int rank=0;rank<8;++rank) for (int s=0;s<6;++s) {
            auto copy=std::make_unique<Arena>(*fresh);
            const int j=4+(s+rank+map)%6;
            terminal::isolate(*copy,j,sites[s]);
            source->express(*copy,j,slots[rank],ids[rank]);
            const auto& net=copy->net[j];
            assert(net.size()==2 && net.edges.empty() && copy->w.ids()[j]==std::uint64_t(j+1));
            for (auto u:net.units) assert(u.self==-1 && u.sense==1);
            std::cout<<"case "<<map<<' '<<rate<<' '<<rank<<' '<<s<<' '<<j<<'\n';
            for (int mode=0;mode<count_modes;++mode) run_copy(*copy,j,env,mode);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
