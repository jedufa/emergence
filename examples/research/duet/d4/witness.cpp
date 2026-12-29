// Designed isolated copies only. Never linked into world.cpp. All seven
// scores come from expressed alleles, paid native play and its own Test API.
#include "native.hpp"

namespace {
constexpr unsigned origin=3957669562u;
enum Rival { intact, replayed, latest, stock, energy_stock, gather, rest, naive, count };
constexpr const char* labels[]={"intact","replayed","latest","stock","energy_stock",
                                "gather","rest","naive"};

void alone(Arena& z,int j) {
    auto& w=z.w;
    auto* used=field<std::uint16_t>(w.row,kOccupancyOffset);
    auto* live=field<std::uint32_t>(w.row,kAliveWordsOffset);
    assert(z.live()==kInitialPopulation && w.alive(j));
    for (int k=0;k<kCapacity;++k) if (k!=j && w.alive(k)) {
        used[w.positions()[k]]=kEmpty;
        clear_alive(live,k);
    }
    w.header()[kDeathCount]+=kInitialPopulation-1;
    w.header()[kActiveCount]=1;
    assert(std::count(used,used+kSites,kEmpty)==kSites-1 && used[w.positions()[j]]==j);
}

// Both strands are homozygous. Copy only the input sign and links needed
// for (e,d,a)'=(x,x-e,x-e-d). Starting from zero makes the first difference
// include the zero initial state. No synthetic prehistory or new sensor.
void express(Arena& z,int j,int rival) {
    auto* p=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
    auto& g=z.genes[j];
    g.reset(3);
    for (int h:{0,1}) {
        auto set=[&](int a,int f,int v){ p[policy_allele_index(h,f*kActions+a,j)]=v; };
        for (int a=0;a<kActions;++a) for (int f=0;f<kFeatures;++f) set(a,f,0);
        if (rival==rest || rival==gather) set(rival==rest ? 0 : 5,0,1);
        else {
            set(2,0,1); set(5,0,2); set(5,3,5);
            set(1,0,-6);
            if (rival==energy_stock) { set(0,0,4); set(0,1,8); }
        }
        auto& b=g.copy[h].bases;
        for (int i=0;i<3;++i) {
            b[input(i)]=1;
            for (int k=0;k<i;++k) b[link(i,k)]=-1;
        }
        if (rival<=latest || rival==naive) {
            b[motor(1,1)]=rival==naive ? -3 : -2;
            if (rival!=naive) b[motor(2,1)]=-1;
        }
    }
    express_genome(z.w.row,j);
    z.net[j].express(g,false);
    assert(z.net[j].size()==3 && z.env.gain==96 && !(memory::mask&kRandomTies));
}

struct Tape : Tracker {
    int j,site,health,adjust[kActions];
    std::array<int,3> history{};
    explicit Tape(int slot):Tracker(128),j(slot) { assert(!pool); }

    void charge(Arena& z,uint2 key,int* scores) {
        auto* row=z.w.row;
        site=z.w.positions()[j];
        health=field<std::int16_t>(row,kHealthOffset)[j];
        gate::before[j]=field<std::int16_t>(row,kEnergyOffset)[j];
        std::copy_n(z.net[j].h.data(),3,history.begin());
        Tracker::charge(z,key,scores);  // standard unpooled, width-dependent challenge bill
        gate::fee[j]=fee[j];
        std::copy_n(scores+j*kActions,kActions,adjust);
    }
    void birth(Arena&,int,const LifecycleEventRow&,uint2) { std::abort(); }
    void after(Arena& z,std::uint64_t t) {
        auto& w=z.w;
        const int a=gate::action[j],amount=gate::amount[j];
        const int available=field<std::uint16_t>(w.row,kResourceOffset)[site]+std::abs(amount);
        const int move=a>=1 && a<=4 ? 1+movement_debit(w.row,j,nullptr) : 0;
        assert(w.ids()[j]==unsigned(1+j) && movement_target(site,a)==w.positions()[j]);
        assert(gate::ready[j]==field<std::int16_t>(w.row,kEnergyOffset)[j]);
        std::cout<<t<<' '<<site<<' '<<w.positions()[j]<<' '<<available<<' '
                 <<gate::before[j]<<' '<<health<<' '<<int(fee[j]);
        for (int x:history) std::cout<<' '<<x;
        for (int i=0;i<kActions;++i) std::cout<<' '<<score_capture[i]+adjust[i];
        std::cout<<' '<<a<<' '<<amount<<' '<<move<<' '<<gate::ready[j]<<' '
                 <<field<std::int16_t>(w.row,kHealthOffset)[j]<<' '<<w.alive(j)<<'\n';
    }
};
}

int main(int argc,char** argv) {
    if (argc!=3) return 2;
    const unsigned panel=std::stoul(argv[1]),period=std::stoul(argv[2]);
    assert(panel<=1 && (period==0 || period==64));
    diagonal::enabled=true;
    gate::duration=span;
    auto source=create(origin,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*source,origin,true);
    for (int j=0;j<64;++j) {
        auto subject=std::make_unique<Arena>(*source);
        alone(*subject,j);
        const unsigned key=(panel ? 0x6da70000u : 0xd4ca1000u)+257u*j;
        d4::configure({key,true,true,period});
        for (int rival=0;rival<count;++rival) {
            auto z=std::make_unique<Arena>(*subject);
            express(*z,j,rival);
            gate::stats={};
            Tape obs(j);
            Test probe;
            if (rival==latest) probe.keep=1;
            if (rival==replayed) probe.replace=probe.from=1;
            std::cout<<"copy "<<panel<<' '<<period<<' '<<j<<' '<<key<<' '<<labels[rival]<<'\n';
            const auto c=play(*z,d4::Environment(origin),128,384,false,probe,obs);
            assert(c.ticks==gate::stats.checked && c.ticks==c.decisions && !c.births &&
                   !z->w.header()[kBirthCount] && !z->w.header()[kMutationCount]);
            std::cout<<"end "<<c.ticks<<' '<<c.active<<' '<<c.gathers<<' '<<c.earned
                     <<' '<<c.lost<<' '<<obs.q.paid<<' '<<c.altered<<'\n';
        }
    }
    return std::cout.flush() ? 0 : 1;
}
