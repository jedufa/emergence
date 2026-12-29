// The terminal frame uses the same variable tail as a garden entry.
// Specialize the decoder's tick assertion without rewriting the evidence.
#include "upbringing.hpp"
namespace terminal {
constexpr int entry=72000;
#define main unused_garden_main
#include "garden.cpp"
#undef main
}

namespace {
constexpr int depths[]{128,0,1,2,3,6,128,128,128,128};
constexpr int lags[]{2,6,7};
constexpr int constant_mode=6, first_probe=7;

struct Withheld : Layout {
    unsigned interval;
    Withheld(unsigned seed,unsigned map,unsigned step):Layout(seed,false,true),interval(step) {
        shuffle(sites,0xd4000021u+map);
    }
    bool spoiled(int site,std::uint64_t t,int pressure) const {
        return Layout::spoiled(site,entry+8*(interval ? t/interval : 0),pressure);
    }
};

// Independently check the two equal rows on every real scoring decision.
int signal(const Trace& h,int keep,int lag) {
    const bool intact=keep==128;
    const int steps=std::min(h.age,intact ? 7 : keep);
    int value=intact && steps ? h.pre(steps)[0] : 0;
    for (int i=steps;i>0;--i)
        value=std::clamp(h.back(i==lag ? i-1 : i)-value,-limit,limit);
    return value;
}

struct Meter : Tracker {
    using Scores=std::array<int,kActions>;
    const Withheld& terrain;
    int j,mode,site{},changed{};
    Scores charged{},shift[3]{};
    Meter(const Withheld& env,int slot,int m):Tracker(128),terrain(env),j(slot),mode(m) {
        assert(!pool && !(memory::mask & kRandomTies));
    }
    void birth(Arena&,int,const LifecycleEventRow&,uint2) {std::abort();}
    void charge(Arena& z,uint2 key,int* scores) {
        auto* current=scores+kActions*j;
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        site=z.w.positions()[j];
        const int e=gate::before[j]=field<std::int16_t>(z.w.row,kEnergyOffset)[j];
        assert(!h.age || h.back(1)==e);
        auto output=[&](int value) {
            Scores out;
            const int v[2]{value,value};
            net.scores(v,z.env.gain,out.data());
            return out;
        };
        const int actual=signal(h,128,0);
        assert(net.h[0]==actual && net.h[1]==actual);
        const Scores real=output(actual);
        const int lag=mode>=first_probe ? lags[mode-first_probe] : 0;
        const auto expected=output(signal(h,depths[mode],lag));
        assert(std::equal(expected.begin(),expected.end(),current));
        if (mode==constant_mode) {
            const auto constant=output(30*(h.age%2));
            std::copy(constant.begin(),constant.end(),current);
        }
        changed=!std::equal(real.begin(),real.end(),current);
        if (!mode) for (int k=0;k<3;++k) if (h.age>=lags[k]) {
            const int l=lags[k], alt=signal(h,128,l);
            int v[6]{};
            h.replay(net,limit,v,128,l,h.back(l-1));
            assert(v[0]==alt && v[1]==alt);
            const auto other=output(alt);
            for (int a=0;a<kActions;++a) shift[k][a]=other[a]-real[a];
        }
        Tracker::charge(z,key,scores);
        gate::fee[j]=fee[j];
        std::copy_n(current,kActions,charged.begin()); // includes bin correction
    }
    void after(Arena& z,std::uint64_t t) {
        const int a=gate::action[j],amount=gate::amount[j];
        auto winner=[&](const Scores& offset) {
            Scores s;
            for (int i=0;i<kActions;++i) s[i]=score_capture[i]+charged[i]+offset[i];
            return int(std::max_element(s.begin(),s.end())-s.begin());
        };
        assert(a==winner({}) && z.w.positions()[j]==movement_target(site,a));
        const int stock=field<std::uint16_t>(z.w.row,kResourceOffset)[site]+std::abs(amount);
        const int extra=a>=1 && a<=4 ? movement_debit(z.w.row,j,nullptr) : 0;
        std::cout<<site<<' '<<stock<<' '<<terrain.spoiled(site,t,384)<<' '<<gate::fee[j]
                 <<' '<<a<<' '<<amount<<' '<<extra<<' '<<gate::ready[j]
                 <<' '<<field<std::int16_t>(z.w.row,kHealthOffset)[j]<<' '<<z.live()<<' '<<changed;
        if (!mode) for (int k=0;k<3;++k)
            std::cout<<' '<<(t<unsigned(lags[k]) ? -1 : winner(shift[k])+8*(shift[k]!=Scores{}));
        std::cout<<'\n';
    }
};

void isolated(const Arena& src,int j,const Withheld& env,int mode) {
    auto z=std::make_unique<Arena>(src);
    Meter meter(env,j,mode);
    gate::stats={};
    Test test;
    test.keep=depths[mode];
    if (mode>=first_probe) {
        test.replace=lags[mode-first_probe];
        test.from=test.replace-1;
    } else if (test.keep && test.keep<128) {
        test.replace=test.from=1; // also force replay if width <= depth
    }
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
    int sites[4],slots[16];
    std::uint64_t ids[16];
    for (auto& site:sites) if (!(std::cin>>site) || site<0 || site>=kSites) return 2;
    for (int k=0;k<16;++k)
        if (!(std::cin>>slots[k]>>ids[k]) || slots[k]<0 || slots[k]>=kCapacity) return 2;
    for (int map=0;map<3;++map) for (int rate:{0,4,8,16,32}) {
        Withheld env(seed,map,rate);
        for (int rank=0;rank<16;++rank) for (int s=0;s<4;++s) {
            auto copy=std::make_unique<Arena>(*fresh);
            const int j=4+s;
            terminal::isolate(*copy,j,sites[s]);
            source->express(*copy,j,slots[rank],ids[rank]);
            const auto& net=copy->net[j];
            assert(net.size()==2 && net.edges.empty() && copy->w.ids()[j]==std::uint64_t(j+1));
            for (auto u:net.units) assert(u.self==-1 && u.sense==1);
            std::cout<<"case "<<map<<' '<<rate<<' '<<rank<<' '<<s<<'\n';
            for (int mode=0;mode<10;++mode) isolated(*copy,j,env,mode);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
