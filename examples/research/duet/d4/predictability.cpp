// Isolated transfers with exactly matched site-level rank exposure.
#include "upbringing.hpp"
#define main garden_reference
#include "garden.cpp"
#undef main

namespace {
enum Reading { actual, latest_only, two_only, silent, opposite };
struct Exposure : Layout {
    bool grouped;
    Exposure(unsigned seed,int map,bool group):Layout(seed,false,true,8),grouped(group) {
        shuffle(sites,0xd4000040u+map);
    }
    bool spoiled(int site,std::uint64_t t,int pressure) const {
        return Layout::spoiled(site,grouped ? t : 8*(t%24),pressure);
    }
};

struct Cue : Tracker {
    using Scores=std::array<int,kActions>;
    const Exposure& env;
    int j,mode,site{},meal{},altered{};
    Scores charged{},shift{};
    Cue(const Exposure& e,int slot,int m):Tracker(128),env(e),j(slot),mode(m) {
        assert(!pool && !(memory::mask & kRandomTies));
    }
    void birth(Arena&,int,const LifecycleEventRow&,uint2) {std::abort();}
    void charge(Arena& z,uint2 key,int* scores) {
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        site=z.w.positions()[j];
        const int e=gate::before[j]=field<std::int16_t>(z.w.row,kEnergyOffset)[j];
        assert(!h.age || h.back(1)==e);
        auto* current=scores+j*kActions;
        auto read=[&](int n,int previous) {
            Scores out;
            int zero[6]{},prior[6]{},now[6]{};
            if (n>=2 && h.age>=2)
                net.apply(n==2 ? zero : h.pre(2),prior,previous,limit);
            if (n && h.age) net.apply(prior,now,e,limit);
            if (n==128 && (h.age<2 || previous==h.back(2)))
                assert(std::equal(net.h.begin(),net.h.end(),now));
            net.scores(now,z.env.gain,out.data());
            return out;
        };
        const int prior=h.age>=2 ? h.back(2) : 0;
        const auto normal=read(128,prior);
        assert(std::equal(normal.begin(),normal.end(),current));
        meal=0;
        auto reverse=normal;
        if (h.age>=2) {
            const int ix=(h.age-1)%2,c=1+h.fees[ix],bite=h.amounts[ix],k=std::abs(bite);
            if (bite) assert(h.sites[ix]==site && prior+bite-c==e);
            if (k>c && e+c-k>0 && e+c+k<=limit) {
                meal=bite;
                reverse=read(128,e+c+bite);
            }
        }
        const auto selected=mode==actual ? normal : mode==opposite ? reverse :
                            read(mode==silent ? 0 : mode,prior);
        for (int i=0;i<kActions;++i) {
            shift[i]=(mode==opposite ? normal[i] : reverse[i])-selected[i];
            current[i]=selected[i];
        }
        altered=selected!=normal;
        Tracker::charge(z,key,scores);
        gate::fee[j]=fee[j];
        std::copy_n(current,kActions,charged.begin());
    }
    void after(Arena& z,std::uint64_t t) {
        auto winner=[&](bool probe) {
            Scores s;
            for (int i=0;i<kActions;++i)
                s[i]=score_capture[i]+charged[i]+(probe ? shift[i] : 0);
            return int(std::max_element(s.begin(),s.end())-s.begin());
        };
        const int a=gate::action[j],amount=gate::amount[j];
        assert(a==winner(false) && z.w.positions()[j]==movement_target(site,a));
        const int stock=field<std::uint16_t>(z.w.row,kResourceOffset)[site]+std::abs(amount);
        const int extra=a>=1 && a<=4 ? movement_debit(z.w.row,j,nullptr) : 0;
        std::cout<<site<<' '<<stock<<' '<<env.spoiled(site,t,384)<<' '<<gate::fee[j]
                 <<' '<<a<<' '<<amount<<' '<<extra<<' '<<gate::ready[j]
                 <<' '<<field<std::int16_t>(z.w.row,kHealthOffset)[j]<<' '<<z.live()
                 <<' '<<altered<<' '<<((mode==actual || mode==opposite) && meal ? winner(true) : -1)<<'\n';
    }
};

void transfer(const Arena& src,int j,const Exposure& env,int mode) {
    auto z=std::make_unique<Arena>(src);
    Cue meter(env,j,mode);
    gate::stats={};
    const auto c=play(*z,env,horizon,384,false,Test{},meter);
    assert(c.ticks==c.decisions && c.ticks==gate::stats.checked && !c.births &&
           !z->w.header()[kMutationCount] && !z->w.header()[kBirthCount]);
    std::cout<<"end "<<c.ticks<<' '<<c.active<<' '<<c.earned<<' '<<c.lost<<' '<<c.gathers
             <<' '<<c.risk<<' '<<c.good<<' '<<c.bad<<' '<<meter.q.paid<<'\n';
}
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    std::ios::sync_with_stdio(false);
    const unsigned seed=std::stoul(argv[2]),key=std::stoul(argv[3]);
    d4::configure({key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto source=std::make_unique<Donors>(argv[1]);
    auto fresh=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*fresh,seed,true);
    int sites[4],slots[16];
    std::uint64_t ids[16];
    for (auto& site:sites) if (!(std::cin>>site) || site<0 || site>=kSites) return 2;
    for (int k=0;k<16;++k)
        if (!(std::cin>>slots[k]>>ids[k]) || slots[k]<0 || slots[k]>=kCapacity) return 2;
    for (int map:{0,1}) for (bool grouped:{true,false}) {
        Exposure env(seed,map,grouped);
        for (int rank=0;rank<16;++rank) for (int s=0;s<4;++s) {
            auto copy=std::make_unique<Arena>(*fresh);
            const int j=4+s;
            isolate(*copy,j,sites[s]);
            source->express(*copy,j,slots[rank],ids[rank]);
            assert(copy->w.ids()[j]==std::uint64_t(j+1));
            std::cout<<"case "<<map<<' '<<grouped<<' '<<rank<<' '<<s<<' '<<copy->net[j].size()<<'\n';
            for (auto mode:{actual,latest_only,two_only,silent,opposite}) transfer(*copy,j,env,mode);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
