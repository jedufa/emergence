// The same episode schedule as seven/world.cpp at ceiling 12.
#include "../growth/field.hpp"
using namespace growth;
using std::string;

namespace {
bool connect(Strand& s,int old) {
    if (s.size<=old) return false;
    assert(s.size==old+1 && old>0);
    for (int k=length(old); k<length(s.size); ++k) assert(!s.bases[k]);
    s.bases[link(old,old-1)]=1;
    return true;
}

struct Relay {
    long additions{};
    void birth(Arena& w,int slot,const LifecycleEventRow& e,uint2 key) {
        const auto bits=counter_rng32(key,0x71cf02u,e.agent_id,0,0);
        auto& child=w.genes[slot];
        bool edit=false;
        for (int side:{0,1}) {
            const auto parent=side ? e.parent_b_id : e.parent_a_id;
            const auto p=w.by_id.at(parent);
            assert(p!=slot && w.w.ids()[p]==parent);
            const int old=w.genes[p].copy[(bits>>side)&1u].size;
            if (connect(child.copy[side],old)) {
                ++additions;
                edit=true;
            }
        }
        if (edit) w.net[slot].express(child,w.rule.by_rank);
    }
    void after(Arena&,std::uint64_t) {}
};
}

#ifndef RELAY_TEST
int main() {
    unsigned seed;
    int cap,solo;
    if (!(std::cin>>seed>>cap>>solo) || cap!=12 || solo!=0) return 2;
    const Habitat env(seed,signal,7,1023,60);
    auto z=std::make_unique<Arena>(seed,Rule{1,cap,24,24,8,false,false},60,64);
    auto window=[&](Arena& w,const string& name,int part) {
        Test t;
        if (name=="repeat" || name=="zero") { t.keep=6; t.pad=name=="repeat"; }
        else if (name=="target" || name=="older") {
            t.replace=name=="target" ? 7 : 8;
            t.substitute=true;
        } else t.inspect=true;
        const auto start=w.w.header()[kNextAbsoluteTick];
        const bool source=name=="source";
        Relay relay;
        auto q=play(w,env,source ? 2400 : 3600,source ? 336 : 768,true,t,relay);
        assert(relay.additions==q.changes.additions);
        assert(start+q.ticks==w.w.header()[kNextAbsoluteTick]);
        if (q.active) assert(start+q.ticks==unsigned(source ? 2400*part : 57600+3600*part));
        std::cout << seed << ',' << cap << ',' << name << ',' << part << ',' << start;
        q.emit();
    };
    for (int i=1;i<=24;++i) window(*z,"source",i);
    for (string name:{"repeat","zero","target","older"}) {
        auto alt=std::make_unique<Arena>(*z);
        for (int i=1;i<=4;++i) window(*alt,name,i);
    }
    for (int i=1;i<=4;++i) window(*z,"hard",i);
    return std::cout.flush() ? 0 : 1;
}
#endif
