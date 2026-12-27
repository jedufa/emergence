// CPU-only extension. Rebuild development once, copy the complete state for
// each challenge, and test the very first decision on two disposable copies.
#include "../../../operator.hpp"
#include "../../../../upkeep/price.hpp"

using namespace headroom;
using std::string;

namespace {
struct Meter : Budget {
    upkeep::Bill bill;
    unsigned char fee[kCapacity]{};
    long assessed{}, actual{};

    explicit Meter(int denom) : Budget{Growth::move}, bill{denom,false} {
        assert(denom==128 || denom==256);
    }

    void charge(Arena& z,uint2 key,int* scores) {
        auto& w=z.w;
        auto* energy=field<std::int16_t>(w.row,kEnergyOffset);
        std::int16_t before[kCapacity];
        std::copy_n(energy,kCapacity,before);
        bill.charge(z,key,scores);
        for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
            ++assessed;
            const auto draw=counter_rng32(key,0x71d2c0u,w.ids()[j],0,0);
            const int due=(draw % unsigned(bill.denom)) < unsigned(z.net[j].size());
            fee[j]=bill.fee[j];
            assert(fee[j]==due && before[j]-energy[j]==due);
            actual+=before[j]-energy[j];
        }
        assert(actual==bill.q.paid && bill.q.paid==bill.q.billed && !bill.q.empty_payers);
    }
};

struct PriceProbe {
    string expected=string(kCapacity,'.');
    string actual=expected, fee=expected;
};

// Reconstruct the controller's site inputs after the resource update. Then
// run the native kernel with the debit, checking executed actions by slot.
// No branch consumes a probe state.
PriceProbe first(const Arena& initial,const Habitat& env,int denom) {
    PriceProbe p;
    auto copy=std::make_unique<Arena>(initial);
    Arena& z=*copy;
    if (!z.live()) return p;
    z.reset();
    z.tally={};
    auto& w=z.w;
    const auto tick=w.header()[kNextAbsoluteTick];
    assert(tick==57600);
    const auto key=rng_tick_key(w.header(),tick);
    ecology::diffuse(field<std::uint16_t>(w.row,kWasteOffset),4);
    alignas(64) std::uint8_t shadow[kStateBytes];
    std::memcpy(shadow,w.row,kStateBytes);
    for (int i=0;i<kSites;++i)
        (void)update_site(shadow,i,tick,key,memory::mask,nullptr,false);
    std::uint8_t poison[kSites]{};
    int score[kCapacity*kActions]{}, actions[kCapacity]{}, intake[kCapacity]{};
    for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
        const int site=w.positions()[j];
        poison[site]=env.spoiled(site,tick,768);
        const auto& net=z.net[j];
        int* dest=score+j*kActions;
        net.scores(net.h.data(),z.env.gain,dest);
        p.expected[j]=char('0'+controller_action(shadow,j,memory::mask,key,0,dest));
    }
    Meter meter(denom);
    meter.charge(z,key,score);
    advance_reference_kernel(w.row,kStateBytes,w.scratch,sizeof(w.scratch),
        w.events,kEventRowsPerTick,&w.count,1,memory::mask,env.minimum,nullptr,poison,actions,score,intake);
    assert(w.header()[kStatus]==0 && w.header()[kNextAbsoluteTick]==tick+1);
    for (int j=0;j<kCapacity;++j) if (p.expected[j]!='.') {
        assert(0<=actions[j] && actions[j]<kActions);
        p.actual[j]=char('0'+actions[j]);
        p.fee[j]=char('0'+meter.fee[j]);
    }
    assert(p.expected==p.actual);
    return p;
}

void audit_first(const Arena& z,const Habitat& env,int development) {
    const auto high=first(z,env,128),low=first(z,env,256);
    assert(high.expected==low.expected);
    for (int j=0;j<kCapacity;++j) assert(low.fee[j]<=high.fee[j]);
    std::cout<<env.seed<<','<<development<<','<<high.expected<<','<<high.actual<<','<<low.actual
             <<','<<high.fee<<','<<low.fee<<'\n';
}

void window(Arena& w,const Habitat& env,const string& name,int part,int denom) {
    Test t;
    const bool source=name=="source";
    if (source || name=="hard") t.inspect=true;
    else {
        t.replace=7+(name=="recent" ? -1 : name=="older" ? 1 : 0);
        t.substitute=true;
    }
    const auto start=w.w.header()[kNextAbsoluteTick];
    Meter paid(denom);
    auto q=play(w,env,source ? 2400 : 3600,source ? 336 : 768,true,t,paid);
    assert(paid.extended==q.changes.additions && !q.changes.point_changes);
    q.changes.point_changes=paid.changed;
    assert(start+q.ticks==w.w.header()[kNextAbsoluteTick]);
    if (q.active) assert(start+q.ticks==unsigned(source ? 2400*part : 57600+3600*part));
    assert(paid.assessed==q.decisions);
    std::cout<<"7,"<<env.seed<<",move,"<<name<<','<<part<<','<<paid.assessed
             <<','<<paid.bill.q.exposure<<','<<paid.bill.q.billed<<','<<paid.actual
             <<','<<start<<','<<paid.proposals<<','<<paid.applied<<','<<paid.linked<<','<<paid.moved;
    q.emit();
}
}

int main() {
    unsigned seed;
    int development;
    if (!(std::cin>>seed>>development) || (development!=128 && development!=256)) return 2;
    const Rule rule{0,12,24,24,0,false,false,0};
    const Habitat env(seed,signal,7,limit,60);
    auto z=std::make_unique<Arena>(seed,rule,60,64);
    assert(z->live()==256);
    for (int i=1;i<=24;++i) window(*z,env,"source",i,development);
    audit_first(*z,env,development);
    for (int price:{development,384-development}) {
        for (string phase:{"recent","target","older","hard"}) {
            auto copy=std::make_unique<Arena>(*z);
            for (int i=1;i<=4;++i) window(*copy,env,phase,i,price);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
