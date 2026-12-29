// Isolated common garden. Only inherited strands leave a verified entry.
// No donor can reproduce, compete or enter a reference simulation.
#include "upbringing.hpp"

namespace {
constexpr int horizon=192;
struct CleanMap : Geography {
    using Geography::Geography;
    bool spoiled(int site,std::uint64_t t,int risk) const {
        return Geography::spoiled(site,entry+t,risk);
    }
};

// Read the exact variable tail from experience/bias/replay.cpp. Skip every
// learned state and observation. The supervisor checks hashes before launch.
struct Donors {
    alignas(64) std::uint8_t row[kStateBytes];
    growth::Pair genes[kCapacity];
    explicit Donors(const char* path) {
        auto* file=std::fopen(path,"rb");
        assert(file);
        Transfer in{file,true};
        in(row);
        assert(field<std::uint64_t>(row,kHeaderOffset)[kNextAbsoluteTick]==entry);
        for (int j=0;j<kCapacity;++j) if (is_alive(field<std::uint32_t>(row,kAliveWordsOffset),j)) {
            auto& g=genes[j];
            for (auto& side:g.copy) {
                int n;
                in(n);
                assert(n>=0 && n<=6);
                side.reset(n);
                in.data(side.bases.data(),length(n));
            }
            int unused[10],age;
            in(g.silent);
            in.data(unused,g.size());
            in(age);
            assert(age==field<std::uint16_t>(row,kAgeOffset)[j]);
            in.data(unused,std::min(age,6)+2*std::min(age,2));
        }
        assert(std::fgetc(file)==EOF && !std::ferror(file) && !std::fclose(file));
    }
    void express(Arena& z,int j,int donor,std::uint64_t uid) const {
        assert(is_alive(field<std::uint32_t>(row,kAliveWordsOffset),donor));
        assert(field<std::uint64_t>(row,kAgentIdOffset)[donor]==uid);
        auto* dst=z.w.row;
        for (int h:{0,1}) {
            for (int l=0;l<kPolicyLoci;++l)
                field<std::int8_t>(dst,kPolicyAllelesOffset)[policy_allele_index(h,l,j)] =
                    field<std::int8_t>(row,kPolicyAllelesOffset)[policy_allele_index(h,l,donor)];
            for (int l=0;l<kTraitLoci;++l)
                field<std::int16_t>(dst,kTraitAllelesOffset)[trait_allele_index(h,l,j)] =
                    field<std::int16_t>(row,kTraitAllelesOffset)[trait_allele_index(h,l,donor)];
        }
        express_genome(dst,j);
        mask_time(z,j);
        for (int a=0;a<kActions;++a) for (int f=0;f<4;++f)
            assert(field<std::int32_t>(dst,kExpressedPolicyOffset)[expressed_policy_index(a,f,j)] ==
                   field<std::int32_t>(row,kExpressedPolicyOffset)[expressed_policy_index(a,f,donor)]);
        for (int l=0;l<kTraitLoci;++l)
            assert(field<std::int16_t>(dst,kExpressedTraitOffset)[expressed_trait_index(l,j)] ==
                   field<std::int16_t>(row,kExpressedTraitOffset)[expressed_trait_index(l,donor)]);
        z.genes[j]=genes[donor];
        z.net[j].express(z.genes[j],false);
        for (auto v:z.net[j].h) assert(!v);
    }
};

void isolate(Arena& z,int j,int site) {
    auto& w=z.w;
    auto* used=field<std::uint16_t>(w.row,kOccupancyOffset);
    auto* live=field<std::uint32_t>(w.row,kAliveWordsOffset);
    assert(z.live()==kInitialPopulation && w.alive(j) && !w.header()[kNextAbsoluteTick]);
    for (int k=0;k<kCapacity;++k) if (k!=j && w.alive(k)) clear_alive(live,k);
    std::fill_n(used,kSites,kEmpty);
    used[site]=j;
    w.positions()[j]=site;
    w.header()[kDeathCount]+=kInitialPopulation-1;
    w.header()[kActiveCount]=1;
    assert(field<std::int16_t>(w.row,kEnergyOffset)[j]==30 &&
           field<std::int16_t>(w.row,kHealthOffset)[j]==100 && !z.record[j].age);
}

struct Ledger : Tracker {
    int j,site,travel{},moves{},attempts{},negative{},feedback{};
    bool cut;
    int actions[horizon]{},fees[horizon]{};
    Ledger(int slot,bool latest):Tracker(128),j(slot),cut(latest) { assert(!pool); }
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
    }
    void after(Arena& z,std::uint64_t t) {
        assert(t<horizon);
        const int a=actions[t]=gate::action[j];
        fees[t]=fee[j];
        assert(z.w.positions()[j]==movement_target(site,a));
        if (a>=1 && a<=4) { ++moves; travel+=1+movement_debit(z.w.row,j,nullptr); }
        attempts+=a==6;
        feedback+=z.live() && gate::amount[j]!=0;
        negative+=z.live() && gate::amount[j]<0;
    }
};

void trial(const Arena& src,int j,const CleanMap& env) {
    Ledger intact(j,false),latest(j,true);
    int completed=0;
    for (Ledger* meter:{&intact,&latest}) {
        auto z=std::make_unique<Arena>(src);
        gate::stats={};
        Test test;
        if (meter->cut) { test.keep=1; test.replace=test.from=1; }
        const auto c=play(*z,env,horizon,384,false,test,*meter);
        assert(c.ticks==c.decisions && c.ticks==gate::stats.checked && !c.births &&
               !z->w.header()[kMutationCount] && !z->w.header()[kBirthCount]);
        const int energy=field<std::int16_t>(z->w.row,kEnergyOffset)[j];
        const int health=field<std::int16_t>(z->w.row,kHealthOffset)[j];
        assert(energy==30+c.earned-c.lost-c.gathers-meter->q.paid-meter->travel-meter->attempts);
        if (!meter->cut) completed=c.ticks;
        int first=-1;
        if (meter->cut) {
            for (int i=0;i<std::min<long>(completed,c.ticks);++i) {
                assert(intact.fees[i]==latest.fees[i]);
                if (first<0 && intact.actions[i]!=latest.actions[i]) first=i;
            }
            assert(first>0 || (first==-1 && completed==c.ticks));
        }
        std::cout<<' '<<int(env.map)<<' '<<meter->cut<<' '<<c.ticks<<' '<<c.active
                 <<' '<<energy<<' '<<health<<' '<<c.earned<<' '<<c.lost<<' '<<meter->q.paid
                 <<' '<<meter->travel<<' '<<meter->moves<<' '<<meter->attempts<<' '<<c.risk
                 <<' '<<c.gathers<<' '<<c.bad<<' '<<c.good<<' '<<meter->feedback
                 <<' '<<meter->negative<<' '<<c.altered<<' '<<meter->actions[0]<<' '<<first;
    }
}
}

int main(int argc,char** argv) {
    if (argc!=4) return 2;
    const unsigned seed=std::stoul(argv[2]),key=std::stoul(argv[3]);
    d4::configure({key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto donors=std::make_unique<Donors>(argv[1]);
    auto fresh=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*fresh,seed,true);
    int sites[4];
    for (int& s:sites) if (!(std::cin>>s) || s<0 || s>=kSites) return 2;
    for (int rank=0;rank<8;++rank) {
        int donor;
        std::uint64_t uid;
        if (!(std::cin>>donor>>uid) || donor<0 || donor>=kCapacity) return 2;
        for (int k=0;k<4;++k) {
            auto z=std::make_unique<Arena>(*fresh);
            const int j=4+k;
            isolate(*z,j,sites[k]);
            donors->express(*z,j,donor,uid);
            std::cout<<rank<<' '<<donor<<' '<<uid<<' '<<z->net[j].size()<<' '<<k<<' '<<sites[k];
            for (auto map:{fixed,front,remap}) trial(*z,j,CleanMap(seed,map));
            std::cout<<'\n';
        }
    }
    return std::cout.flush() ? 0 : 1;
}
