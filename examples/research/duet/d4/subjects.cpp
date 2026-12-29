// Challenge entrants only. The supervisor checks all three parent frames
// before choosing any subject. No live state is shared between copies.
#include "observe.hpp"

namespace {
struct Displaced : d4::Environment {
    using Environment::Environment;
    bool spoiled(int site,std::uint64_t t,int risk) const {
        if (d4::current.hidden) site=site/32*32+(site+16)%32;
        return Environment::spoiled(site,t,risk);
    }
};

enum Probe { intact, sham, latest, harm, movement, probes };
struct Subject : Tracker {
    int j,site,adjust[kActions]{};
    bool cut{};
    explicit Subject(int slot):Tracker(128),j(slot) { assert(!pool); }
    void birth(Arena&,int,const LifecycleEventRow&,uint2) { std::abort(); }
    void charge(Arena& z,uint2 key,int* scores) {
        const auto& net=z.net[j];
        const auto& h=z.record[j];
        int zero[6]{},fresh[6]{},expected[kActions];
        if (h.age) net.apply(zero,fresh,h.back(1),limit);
        net.scores(cut ? fresh : net.h.data(),z.env.gain,expected);
        assert(std::equal(expected,expected+kActions,scores+j*kActions));
        site=z.w.positions()[j];
        gate::before[j]=field<std::int16_t>(z.w.row,kEnergyOffset)[j];
        Tracker::charge(z,key,scores);
        gate::fee[j]=fee[j];
        std::copy_n(scores+j*kActions,kActions,adjust);
    }
    void after(Arena&,std::uint64_t) {}
};

void evaluate(const Arena& src,int j,const Displaced& env,int p) {
    auto z=std::make_unique<Arena>(src);
    auto& w=z->w;
    const auto uid=w.ids()[j],births=w.header()[kBirthCount],mutations=w.header()[kMutationCount];
    Subject observation(j);
    for (int step=0;step<128 && z->live();++step) {
        Test test;
        const int prev=step ? gate::action[j] : 0;
        observation.cut=p==latest || (p==harm && step && gate::amount[j]<0)
                        || (p==movement && prev>=1 && prev<=4);
        // Force actual replay even for a single recurrent row. keep=1
        // alone can take the shortcut when the circuit has width one.
        if (p==sham || observation.cut) test.replace=test.from=1;
        if (observation.cut) test.keep=1;
        const auto c=play(*z,env,1,384,false,test,observation);
        assert(c.ticks==1 && c.decisions==1 && w.ids()[j]==uid && w.header()[kBirthCount]==births
               && w.header()[kMutationCount]==mutations && (!c.altered || observation.cut));
        const int a=gate::action[j],amount=gate::amount[j],site=observation.site;
        const int stock=field<std::uint16_t>(w.row,kResourceOffset)[site]+std::abs(amount);
        const int extra=a>=1 && a<=4 ? movement_debit(w.row,j,nullptr) : 0;
        assert(w.positions()[j]==movement_target(site,a));
        std::cout<<step<<' '<<site<<' '<<stock<<' '<<gate::before[j]<<' '<<gate::fee[j]
                 <<' '<<c.risk<<' '<<observation.cut<<' '<<c.altered;
        for (int k=0;k<kActions;++k) std::cout<<' '<<score_capture[k]+observation.adjust[k];
        std::cout<<' '<<a<<' '<<amount<<' '<<extra<<' '<<w.positions()[j]<<' '<<gate::ready[j]
                 <<' '<<field<std::int16_t>(w.row,kHealthOffset)[j]<<' '<<w.alive(j)<<'\n';
    }
}

void sample(const Arena& source,int j,std::uint64_t uid,unsigned seed) {
    auto z=std::make_unique<Arena>(source);
    auto& w=z->w;
    assert(j>=0 && j<kCapacity && w.alive(j) && w.ids()[j]==uid);
    auto* used=field<std::uint16_t>(w.row,kOccupancyOffset);
    auto* live=field<std::uint32_t>(w.row,kAliveWordsOffset);
    for (int k=0;k<kCapacity;++k) if (k!=j && w.alive(k)) {
        used[w.positions()[k]]=kEmpty;
        clear_alive(live,k);
        ++w.header()[kDeathCount]; // isolated peers only, outside measured deaths
    }
    w.header()[kActiveCount]=1;
    assert(std::count(used,used+kSites,kEmpty)==kSites-1 && used[w.positions()[j]]==j);
    const int life=384+(std::abs(int(field<std::int16_t>(w.row,kExpressedTraitOffset)
                                [expressed_trait_index(6,j)]))&127);
    const auto& net=z->net[j];
    const int loops=std::count_if(net.units.begin(),net.units.end(),[](auto u){return u.self!=0;});
    std::cout<<"uid "<<j<<' '<<uid<<' '<<z->record[j].age<<' '<<life<<' '<<net.size()<<' '<<loops<<'\n';
    Displaced env(seed);
    for (int p=0;p<probes;++p) {
        std::cout<<"arm "<<p<<'\n';
        evaluate(*z,j,env,p);
    }
}

}

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const int arm=std::stoi(argv[4]);
    assert(arm>=0 && arm<4);
    const std::string path=std::string(argv[1])+"/";
    d4::configure({field_key,bool(arm&1),bool(arm&2),0});
    diagonal::enabled=true;
    gate::duration=span;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    auto w=std::make_unique<Census>(path+"prefix");
    w->pool=true;
    w->mode=1;
    Test audit;
    audit.inspect=true;
    for (int i=0;i<blocks;++i) {
        w->q={};
        const auto c=play(*z,d4::Environment(seed),span,144,true,audit,*w);
        assert(c.active && c.checks==w->q.audited);
        w->collect(c);
    }
    keep_state(*z,path+"entry");
    std::cout<<"ready "<<z->live()<<std::endl;
    for (int i=0;i<std::min(8,z->live());++i) {
        int j;
        std::uint64_t uid;
        if (!(std::cin>>j>>uid)) return 3;
        sample(*z,j,uid,seed);
    }
    return std::cout.flush() ? 0 : 1;
}
