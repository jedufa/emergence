// Independent cost check on every living decision. The existing play()
// checks sampled executed actions against the pre-charge winner in each
// intact window, including development. Do not feed probes to the world.
#include "../operator.hpp"
#include "../../upkeep/price.hpp"
using namespace headroom;
using std::string;

namespace {
struct Paid : Budget {
    upkeep::Bill bill{128,false};
    unsigned char fee[kCapacity]{};
    long assessed{},actual{};

    void charge(Arena& z,uint2 key,int* scores) {
        auto& w=z.w;
        auto* e=field<std::int16_t>(w.row,kEnergyOffset);
        std::int16_t before[kCapacity];
        std::copy_n(e,kCapacity,before);
        bill.charge(z,key,scores);
        for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
            ++assessed;
            const int due=(counter_rng32(key,0x71d2c0u,w.ids()[j],0,0)&127u)<unsigned(z.net[j].size());
            fee[j]=bill.fee[j];
            assert(fee[j]==due && before[j]-e[j]==due);
            actual+=before[j]-e[j];
        }
        assert(actual==bill.q.paid && bill.q.paid==bill.q.billed && !bill.q.empty_payers);
    }
};
}

int main() {
    unsigned seed;
    string arm;
    int lag;
    if (!(std::cin>>seed>>arm>>lag) || (lag!=5 && lag!=7) ||
        (arm!="blank" && arm!="link" && arm!="move" && arm!="six" && arm!="late")) return 2;
    const int cap=arm=="six" ? 6 : 12;
    const Growth mode=arm=="blank" ? Growth::blank : arm=="link" ? Growth::link_only : Growth::move;
    const Rule rule{0,cap,24,24,0,false,false,0};
    const Habitat env(seed,signal,lag,limit,60);
    auto z=std::make_unique<Arena>(seed,rule,60,64);
    assert(z->live()==256);
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        assert(z->net[j].size()==0 && z->genes[j].size()==0);
        assert(field<std::int16_t>(z->w.row,kEnergyOffset)[j]==30);
    }
    auto window=[&](Arena& w,const string& name,int part) {
        Test t;
        const bool source=name=="source",cost=(!source || arm!="late");
        if (source || name=="hard") t.inspect=true;
        else {
            t.replace=lag+(name=="recent" ? -1 : name=="older" ? 1 : 0);
            t.substitute=true;
        }
        const auto start=w.w.header()[kNextAbsoluteTick];
        Budget free{mode};
        Paid paid{{mode}};
        const int steps=source ? 2400 : 3600, risk=source ? 336 : 768;
        auto q=cost ? play(w,env,steps,risk,true,t,paid) : play(w,env,steps,risk,true,t,free);
        auto& b=cost ? static_cast<Budget&>(paid) : free;
        assert(b.extended==q.changes.additions && !q.changes.point_changes);
        q.changes.point_changes=b.changed;
        assert(start+q.ticks==w.w.header()[kNextAbsoluteTick]);
        if (q.active) assert(start+q.ticks==unsigned(source ? 2400*part : 57600+3600*part));
        if (cap<lag) assert(!q.wide && !q.deep && !q.different);
        if (cost) assert(paid.assessed==q.decisions);
        std::cout<<lag<<','<<seed<<','<<arm<<','<<name<<','<<part<<','<<paid.assessed
                 <<','<<paid.bill.q.exposure<<','<<paid.bill.q.billed<<','<<paid.actual
                 <<','<<start<<','<<b.proposals<<','<<b.applied<<','<<b.linked<<','<<b.moved;
        q.emit();
    };
    for (int i=1;i<=24;++i) window(*z,"source",i);
    if (arm=="move") for (string phase:{"recent","target","older"}) {
        auto copy=std::make_unique<Arena>(*z);
        for (int i=1;i<=4;++i) window(*copy,phase,i);
    }
    for (int i=1;i<=4;++i) window(*z,"hard",i);
    return std::cout.flush() ? 0 : 1;
}
