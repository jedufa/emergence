// Build through opening.run.build to apply the original founder mating rule.
#define main initial_world_main
#include "../../../opening/world.cpp"
#undef main
#define LINKAGE_PIVOT_NO_MAIN
#include "../find.cpp"
#undef LINKAGE_PIVOT_NO_MAIN

namespace {
struct Transmission {
    std::uint32_t id,step,a,b,before;
    std::uint8_t widths[4];
    bool operator==(const Transmission&) const =default;
};
static_assert(sizeof(Transmission)==24);
using Ledger=std::vector<Transmission>;

void record(Ledger& ledger,Arena& z,const LifecycleEventRow& e,long before) {
    const auto step=z.w.header()[kNextAbsoluteTick];
    assert(e.agent_id<=0xffffffffu && step<=72000 && before>=0 && before<=0xffffffffu);
    Transmission t{unsigned(e.agent_id),unsigned(step),unsigned(e.parent_a_id),
                   unsigned(e.parent_b_id),unsigned(before),{}};
    for (int h:{0,1}) {
        const auto pid=h ? t.b : t.a;
        const auto& g=z.genes[z.by_id.at(pid)];
        for (int side:{0,1}) t.widths[2*h+side]=g.copy[side].size;
    }
    ledger.push_back(t);
}

struct Early : Watch {
    Ledger history;
    using Watch::Watch;
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        record(history,z,e,0);
        Watch::birth(z,j,e,key);
    }
};
struct Late : Prefix {
    Ledger history;
    using Prefix::Prefix;
    void charge(Arena& z,uint2 key,int* scores) {
        // The private opening build checks the pre-charge balances.
        std::copy_n(field<std::int16_t>(z.w.row,kEnergyOffset),kCapacity,gate::before);
        Tracker::charge(z,key,scores);
        std::copy_n(fee,kCapacity,gate::fee);
    }
    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        record(history,z,e,proposals);
        Prefix::birth(z,j,e,key);
    }
};

void write_log(std::FILE* out,const Ledger& ledger) {
    if (std::fwrite(ledger.data(),sizeof(Transmission),ledger.size(),out)!=ledger.size()) std::abort();
}
}

int main(int argc,char** argv) {
    unsigned seed,food;
    long step,high;
    if (argc!=4 || !(std::cin>>seed>>food>>step>>high) || step<=57600 || step>=72000 || high<1) return 2;
    auto* out=std::fopen(argv[1],"wbx");
    auto* log=std::fopen(argv[2],"wbx");
    if (!out || !log) return 3;
    gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat source(seed,interleaved,2,limit,60);
    Early w(argv[3]);
    w.pool=true;
    for (int i=0;i<24;++i) play(*z,source,2400,144,true,Test{},w);
    assert(z->live() && z->w.header()[kNextAbsoluteTick]==57600 &&
           w.history.size()==z->w.header()[kBirthCount]);
    boundary(*z,out,out);
    write_log(log,w.history);
    Ledger previous;
    for (auto k:{high-1,high}) {
        auto copy=std::make_unique<Arena>(*z);
        const auto mutations=copy->w.header()[kMutationCount];
        Late p(k,high);
        const auto c=play(*copy,Habitat(food,interleaved,2,limit,60),int(step-57600),384,false,Test{},p);
        assert(c.active && p.event.step==step && p.applied==k && p.check.verified==2*c.births);
        assert(mutations==copy->w.header()[kMutationCount] && long(p.history.size())==c.births);
        boundary(*copy,out,out);
        if (k==high-1) previous=std::move(p.history);
        else {
            assert(previous==p.history);
            write_log(log,p.history);
        }
    }
    return (!std::fclose(out) && !std::fclose(log)) ? 0 : 4;
}
