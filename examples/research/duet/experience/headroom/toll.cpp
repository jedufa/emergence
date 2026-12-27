// A new width-dependent energy charge only during high risk.
#include "operator.hpp"
#include "../upkeep/price.hpp"
using namespace headroom;
using std::string;

namespace {
struct Charge : Budget {
    upkeep::Bill bill{128,false};
    unsigned char fee[kCapacity]{};
    long assessed{},actual{},audited{},audited_paid{};

    void charge(Arena& z,uint2 key,int* scores) {
        auto& w=z.w;
        const auto tick=w.header()[kNextAbsoluteTick];
        const bool audit=tick%19==7;
        alignas(64) std::uint8_t shadow[kStateBytes];
        int choice[kCapacity];
        auto* energy=field<std::int16_t>(w.row,kEnergyOffset);
        std::int16_t before[kCapacity];
        std::copy_n(energy,kCapacity,before);
        if (audit) {
            std::memcpy(shadow,w.row,kStateBytes);
            for (int i=0; i<kSites; ++i)
                (void)update_site(shadow,i,tick,key,memory::mask,nullptr,false);
            for (int j=0; j<kCapacity; ++j) if (w.alive(j))
                choice[j]=controller_action(shadow,j,memory::mask,key,0,scores+j*kActions);
        }
        // Same per-agent lottery and pre-payment score correction as upkeep.
        bill.charge(z,key,scores);
        if (audit) std::copy_n(energy,kCapacity,field<std::int16_t>(shadow,kEnergyOffset));
        for (int j=0; j<kCapacity; ++j) if (w.alive(j)) {
            ++assessed;
            const int due=(counter_rng32(key,0x71d2c0u,w.ids()[j],0,0)&127u)<unsigned(z.net[j].size());
            fee[j]=bill.fee[j];
            assert(fee[j]==due && before[j]-energy[j]==due);
            actual+=before[j]-energy[j];
            if (audit) {
                ++audited;
                audited_paid+=due;
                assert(choice[j]==controller_action(shadow,j,memory::mask,key,0,scores+j*kActions));
            }
        }
        assert(actual==bill.q.paid && bill.q.paid==bill.q.billed);
    }
};
}

int main() {
    unsigned seed;
    if (!(std::cin>>seed)) return 2;
    const Habitat env(seed,signal,7,limit,60);
    auto z=std::make_unique<Arena>(seed,Rule{0,12,24,24,0,false,false,0},60,64);
    auto window=[&](Arena& w,const string& name,int part) {
        const bool source=name=="source",cost=name=="paid" || name=="target";
        Test t;
        if (name=="target") {
            t.replace=7;
            t.substitute=true;
        } else t.inspect=true;
        const auto start=w.w.header()[kNextAbsoluteTick];
        Budget free{Growth::move};
        Charge paid{{Growth::move}};
        auto q=cost ? play(w,env,3600,768,true,t,paid)
                    : play(w,env,source ? 2400 : 3600,source ? 336 : 768,true,t,free);
        auto& budget=cost ? static_cast<Budget&>(paid) : free;
        assert(budget.extended==q.changes.additions && !q.changes.point_changes);
        q.changes.point_changes=budget.changed;
        assert(start+q.ticks==w.w.header()[kNextAbsoluteTick]);
        if (cost) assert(paid.assessed==q.decisions && !paid.bill.q.empty_payers);
        if (name=="paid") assert(paid.audited==q.checks);
        std::cout<<seed<<",move,"<<name<<','<<part<<','<<paid.assessed<<','<<paid.bill.q.exposure
                 <<','<<paid.bill.q.billed<<','<<paid.actual<<','<<paid.audited<<','<<paid.audited_paid
                 <<','<<start<<','<<budget.proposals<<','<<budget.applied<<','<<budget.linked
                 <<','<<budget.moved;
        q.emit();
    };
    for (int i=1; i<=24; ++i) window(*z,"source",i);
    for (string phase:{"paid","target"}) {
        auto copy=std::make_unique<Arena>(*z);
        for (int i=1;i<=4;++i) window(*copy,phase,i);
    }
    for (int i=1; i<=4; ++i) window(*z,"hard",i);
    return std::cout.flush() ? 0 : 1;
}
