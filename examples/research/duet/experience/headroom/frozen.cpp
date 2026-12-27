// After the common mild phase, keep inheritance and selection
// but permit no new edits to native or memory loci in two copies.
#include "operator.hpp"
using namespace headroom;
using std::string;

namespace {
struct Inherit : Nothing {
    long copies{};
    void birth(Arena& w,int slot,const LifecycleEventRow& e,uint2 key) {
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        const auto& g=w.genes[slot];
        for (int side:{0,1}) {
            const auto pid=side ? e.parent_b_id : e.parent_a_id;
            const auto p=w.by_id.at(pid);
            const int src=(bits>>side)&1u;
            assert(p!=slot && w.w.ids()[p]==pid);
            const auto& original=w.genes[p];
            assert(g.copy[side].size==original.copy[src].size &&
                   g.copy[side].bases==original.copy[src].bases);
            for (int i=0; i<states; ++i) assert(g.silent[i][side]==original.silent[i][src]);
            ++copies;
        }
    }
};
}

int main() {
    unsigned seed;
    if (!(std::cin>>seed)) return 2;
    static_assert(memory::mask & kMutation);
    const Habitat env(seed,signal,7,limit,60);
    auto z=std::make_unique<Arena>(seed,Rule{0,12,24,24,0,false,false,0},60,64);
    auto window=[&](Arena& w,const string& name,int part) {
        const bool source=name=="source",mutate=source || name=="hard";
        Test t;
        if (name=="target") {
            t.replace=7;
            t.substitute=true;
        } else t.inspect=true;
        const auto start=w.w.header()[kNextAbsoluteTick];
        const auto before=w.w.header()[kMutationCount];
        Budget budget{Growth::move};
        Inherit inheritance;
        auto q=mutate ? play(w,env,source ? 2400 : 3600,source ? 336 : 768,true,t,budget)
                      : play(w,env,3600,768,false,t,inheritance);
        const auto native=w.w.header()[kMutationCount]-before;
        assert(budget.extended==q.changes.additions && !q.changes.point_changes);
        q.changes.point_changes=budget.changed;
        assert(start+q.ticks==w.w.header()[kNextAbsoluteTick]);
        if (!mutate) assert(!native && inheritance.copies==2*q.births &&
                            !q.changes.up_attempts && !q.changes.down_attempts);
        std::cout<<seed<<",move,"<<name<<','<<part<<','<<native<<','<<inheritance.copies
                 <<','<<start<<','<<budget.proposals<<','<<budget.applied<<','<<budget.linked
                 <<','<<budget.moved;
        q.emit();
    };
    for (int i=1; i<=24; ++i) window(*z,"source",i);
    for (string phase:{"fixed","target"}) {
        auto copy=std::make_unique<Arena>(*z);
        for (int i=1;i<=4;++i) window(*copy,phase,i);
    }
    for (int i=1; i<=4; ++i) window(*z,"hard",i);
    return std::cout.flush() ? 0 : 1;
}
