// Isolated transfers only. The line-oriented tape stays in private storage.
#include "upbringing.hpp"
#define main garden_reference
#include "garden.cpp"
#undef main

namespace {
struct TransferMeter : Tracker {
    int j,mode,site{},meal{},altered{};
    const Layout& env;
    using Scores=std::array<int,kActions>;
    Scores adjustment{},delta{};
    TransferMeter(int slot,int m,const Layout& e):Tracker(128),j(slot),mode(m),env(e) {
        assert(!pool && !(memory::mask & kRandomTies));
    }
    void birth(Arena&,int,const LifecycleEventRow&,uint2) {std::abort();}
    void charge(Arena& z,uint2 key,int* scores) {
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        auto* current=scores+j*kActions;
        site=z.w.positions()[j];
        const int e=gate::before[j]=field<std::int16_t>(z.w.row,kEnergyOffset)[j];
        assert(!h.age || h.back(1)==e);
        int zero[6]{};
        // Check the physical scoring intervention, including recurrent width one.
        auto read=[&](int previous) {
            Scores out;
            int first[6]{},second[6]{};
            if (h.age>=2 && mode!=1)
                net.apply(mode==2 ? zero : h.pre(2),first,previous,limit);
            if (h.age) net.apply(first,second,e,limit);
            if (!mode && (h.age<2 || previous==h.back(2)))
                assert(std::equal(net.h.begin(),net.h.end(),second));
            net.scores(second,z.env.gain,out.data());
            return out;
        };
        auto factual=read(h.age>=2 ? h.back(2) : 0);
        assert(std::equal(factual.begin(),factual.end(),current));
        Scores original;
        net.scores(net.h.data(),z.env.gain,original.data());
        altered=original!=factual;
        meal=0;
        delta.fill(0);
        if (h.age>=2) {
            const int ix=(h.age-1)%2, signed_food=h.amounts[ix];
            const int k=std::abs(signed_food), c=1+h.fees[ix];
            if (signed_food) assert(h.sites[ix]==site && h.back(2)+signed_food-c==e);
            if (k>c && e+c-k>0 && e+c+k<=limit) {
                meal=signed_food;
                auto opposite=read(e+c+meal);
                for (int a=0;a<kActions;++a) delta[a]=opposite[a]-factual[a];
                assert((mode!=1 && net.size()) || opposite==factual);
            }
        }
        Tracker::charge(z,key,scores);
        gate::fee[j]=fee[j];
        // Includes the native energy-bin correction for the paid fee.
        std::copy_n(current,kActions,adjustment.begin());
    }
    void after(Arena& z,std::uint64_t t) {
        const int a=gate::action[j],amount=gate::amount[j];
        auto winner=[&](bool reverse) {
            Scores s;
            for (int i=0;i<kActions;++i)
                s[i]=score_capture[i]+adjustment[i]+(reverse ? delta[i] : 0);
            return int(std::max_element(s.begin(),s.end())-s.begin());
        };
        // One living actor, so score_capture belongs to this exact decision.
        assert(a==winner(false) && z.w.positions()[j]==movement_target(site,a));
        const int stock=field<std::uint16_t>(z.w.row,kResourceOffset)[site]+std::abs(amount);
        const int extra=a>=1 && a<=4 ? movement_debit(z.w.row,j,nullptr) : 0;
        std::cout<<site<<' '<<stock<<' '<<env.spoiled(site,t,384)<<' '<<gate::fee[j]
                 <<' '<<a<<' '<<amount<<' '<<extra<<' '<<gate::ready[j]
                 <<' '<<field<std::int16_t>(z.w.row,kHealthOffset)[j]<<' '<<z.live()
                 <<' '<<altered<<' '<<(delta!=Scores{})<<' '<<(meal ? winner(true) : -1)<<'\n';
    }
};

void transfer_trial(const Arena& src,int j,const Layout& env,int mode) {
    auto z=std::make_unique<Arena>(src);
    TransferMeter meter(j,mode,env);
    gate::stats={};
    Test test;
    if (mode) {
        test.keep=mode;
        test.replace=test.from=1; // force reconstruction for narrow recurrent networks
    }
    const auto c=play(*z,env,horizon,384,false,test,meter);
    assert(c.ticks==c.decisions && c.ticks==gate::stats.checked && !c.births &&
           !z->w.header()[kMutationCount] && !z->w.header()[kBirthCount]);
    std::cout<<"end "<<c.ticks<<' '<<c.active<<' '<<c.earned<<' '<<c.lost<<' '<<c.gathers
             <<' '<<c.risk<<' '<<c.good<<' '<<c.bad<<' '<<c.altered<<' '<<meter.q.paid<<'\n';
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
    for (unsigned rate:{4u,8u,16u}) {
        Layout env(seed,false,true,rate);
        env.shuffle(env.sites,0xd4000020u);
        int count[kSites]{};
        for (auto i:env.sites) assert(i>=0 && i<kSites && ++count[i]==1);
        for (int rank=0;rank<16;++rank) for (int s=0;s<4;++s) {
            auto copy=std::make_unique<Arena>(*fresh);
            const int j=4+s;
            isolate(*copy,j,sites[s]);
            source->express(*copy,j,slots[rank],ids[rank]);
            assert(copy->w.ids()[j]==std::uint64_t(j+1));
            std::cout<<"case "<<rate<<' '<<rank<<' '<<s<<' '<<copy->net[j].size()<<'\n';
            for (int mode:{0,1,2}) transfer_trial(*copy,j,env,mode);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
