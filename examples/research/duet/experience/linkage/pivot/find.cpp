// Isolate one donor switch by bounding the prefix of accepted packets.
#define LINKAGE_NO_MAIN
#include "../experiment.cpp"
#undef LINKAGE_NO_MAIN

namespace {
struct Focal {
    std::uint64_t child{},a{},b{};
    int side{},row{},original{};
    long step{};
};

struct Prefix : Tracker {
    long limit_count,target,proposals{},applied{};
    Focal event{};
    NoNew check{true};
    std::unique_ptr<Arena> snapshot;
    Prefix(long k,long focus):Tracker(128),limit_count(k),target(focus) {}

    void birth(Arena& z,int j,const LifecycleEventRow& e,uint2 key) {
        check.observe_birth(z,j,e,key);
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        auto& g=z.genes[j];
        for (int side:{0,1}) {
            const auto pid=side ? e.parent_b_id : e.parent_a_id;
            const auto& parent=z.genes[z.by_id.at(pid)];
            const int c=(bits>>side)&1u;
            auto& strand=g.copy[side];
            const auto& other=parent.copy[1-c];
            for (int i=1;i<std::min(strand.size,other.size);++i) {
                if (!switch_row(rows,key,e.agent_id,side,i)) continue;
                ++proposals;
                if (proposals==target)
                    event={e.agent_id,e.parent_a_id,e.parent_b_id,side,i,c,long(z.w.header()[kNextAbsoluteTick])};
                if (proposals<=limit_count) {
                    ++applied;
                    std::copy(other.bases.begin()+length(i),other.bases.begin()+length(i+1),
                              strand.bases.begin()+length(i));
                }
            }
        }
        z.net[j].express(g,false);
        Tracker::birth(z,j,e,key);
    }

    void after(Arena& z,std::uint64_t tick) {
        if (event.child && event.step==long(tick+1)) {
            assert(!snapshot);
            snapshot=std::make_unique<Arena>(z);
        }
    }
};

template<class T>
void finish(Arena& z,const Habitat& field,T& w,std::FILE* out) {
    const auto start=z.w.header()[kNextAbsoluteTick];
    assert(start<72000);
    const auto mutations=z.w.header()[kMutationCount];
    const auto c=play(z,field,int(72000-start),384,false,Test{},w);
    assert(z.w.header()[kMutationCount]==mutations && w.check.verified==2*c.births);
    std::cout<<start<<','<<c.ticks<<','<<c.active<<','<<c.births<<','<<c.decisions<<','<<w.q.paid;
    boundary(z,out,out);
}

// On the two adjacent replays, decode the first action difference. Capture
// the kernel action tape privately and check all resulting native bytes.
struct ActionTape : Tracker {
    const Habitat& habitat;
    std::unique_ptr<Arena> mirror;
    int decisions[kCapacity]{};
    std::uint64_t agents[kCapacity]{};
    int sites[kCapacity]{},balances[kCapacity]{};

    ActionTape(const Habitat& h,const Arena& z)
        :Tracker(128),habitat(h),mirror(std::make_unique<Arena>(z)) {}
    void charge(Arena& z,uint2 key,int* scores) {
        auto& w=mirror->w;
        std::uint8_t spoiled[kSites]{};
        const auto tick=z.w.header()[kNextAbsoluteTick];
        for (int j=0;j<kCapacity;++j) {
            decisions[j]=-1;
            agents[j]=z.w.alive(j) ? z.w.ids()[j] : 0;
            if (agents[j]) {
                sites[j]=z.w.positions()[j];
                balances[j]=field<std::int16_t>(z.w.row,kEnergyOffset)[j];
                spoiled[sites[j]]=habitat.spoiled(sites[j],tick,384);
            }
        }
        Tracker::charge(z,key,scores);
        std::memcpy(w.row,z.w.row,kStateBytes);
        int intake[kCapacity];
        advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),
            w.events,kEventRowsPerTick,&w.count,1,memory::mask & ~kMutation,
            habitat.minimum,nullptr,spoiled,decisions,scores,intake);
        auto* e=field<std::int16_t>(w.row,kEnergyOffset);
        for (int j=0;j<kCapacity;++j) {
            const auto& ev=w.events[kCapacity+j];
            if (ev.event_kind!=2) continue;
            for (auto pid:{ev.parent_a_id,ev.parent_b_id}) e[z.by_id.at(pid)]+=15;
            e[j]=30;
            mask_time(*mirror,j);
        }
    }
    void after(Arena& z,std::uint64_t) {
        assert(!std::memcmp(mirror->w.row,z.w.row,kStateBytes));
    }
};

void choice(const Arena& source,const Habitat& field,long high,long step) {
    auto lo=std::make_unique<Arena>(source),hi=std::make_unique<Arena>(source);
    Prefix a(high-1,high),b(high,high);
    for (auto p:{std::pair{lo.get(),&a},std::pair{hi.get(),&b}}) {
        play(*p.first,field,int(step-57600),384,false,Test{},*p.second);
        assert(p.second->event.step==step && p.second->snapshot);
    }
    ActionTape left(field,*lo),right(field,*hi);
    for (long tick=step;tick<72000;++tick) {
        assert(lo->live() && !std::memcmp(lo->w.row,hi->w.row,kStateBytes));
        play(*lo,field,1,384,false,Test{},left);
        play(*hi,field,1,384,false,Test{},right);
        int count=0;
        for (int j=0;j<kCapacity;++j) {
            assert(left.agents[j]==right.agents[j]);
            if (left.decisions[j]==right.decisions[j]) continue;
            assert(left.agents[j] && left.sites[j]==right.sites[j] && left.balances[j]==right.balances[j]);
            ++count;
            std::cout<<tick+1<<','<<left.agents[j]<<','<<left.sites[j]<<','<<left.balances[j]
                     <<','<<left.decisions[j]<<','<<right.decisions[j]<<'\n';
        }
        if (count) return;
    }
    std::abort();
}
}

#ifndef LINKAGE_PIVOT_NO_MAIN
int main(int argc,char** argv) {
    unsigned seed,field_key;
    long k,target,step;
    if (argc!=3 || !(std::cin>>seed>>field_key>>k>>target>>step) || k<0) return 2;
    const Habitat field(field_key,interleaved,2,limit,60);
    auto z=restore(seed,argv[1]);
    if (step) {
        choice(*z,field,k,step);
        return std::cout.flush() ? 0 : 3;
    }
    auto* out=std::fopen(argv[2],"wbx");
    if (!out) return 4;
    Prefix w(k,target);
    finish(*z,field,w,out);
    assert(w.applied==k);
    std::cout<<','<<w.proposals<<','<<w.applied<<'\n';
    if (target) {
        assert(w.snapshot && (target==k || target==k+1));
        const auto& e=w.event;
        std::cout<<e.child<<','<<e.a<<','<<e.b<<','<<e.side<<','<<e.row<<','<<e.original<<','<<e.step<<'\n';
        boundary(*w.snapshot,out,out);
        for (int r=0;r<=16;++r) {
            unsigned next;
            if (!(std::cin>>next) || (r==0)!=(field_key==next)) return 5;
            auto copy=std::make_unique<Arena>(*w.snapshot);
            Watcher ordinary(whole);
            finish(*copy,Habitat(next,interleaved,2,limit,60),ordinary,out);
            std::cout<<'\n';
        }
    }
    return (!std::fclose(out) && std::cout.flush()) ? 0 : 6;
}
#endif
