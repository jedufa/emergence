// Compile with a temporary earned.cpp and a read-only end-of-tick hook.
#include "report.hpp"
namespace {
namespace experience {
struct Account {
    int born=-1, good{}, bad{}, earned{}, lost{}, action{}, movement{}, paid{};
};
struct Ledger {
    int start{};
    unsigned seed{}, host{};
    std::string mode;
    std::vector<Account> accounts;
    long born{}, first{}, repeated{}, prior{}, reused{};
    void begin(unsigned donor, unsigned transfer, const char* arm, int step) {
        *this=Ledger{};
        seed=donor;
        host=transfer;
        mode=arm;
        start=step ? 1800 : 0;
    }
    void identify(const char* type) const {
        std::cout << type << ',' << seed << ',' << host << ',' << mode << ',' << start;
    }
    void end(State& z) {
        assert(first==z.m.breeders && born==z.m.births);
        assert(first+repeated+prior==2*born);
        identify("window");
        std::cout << ',' << born << ',' << first << ',' << repeated << ',' << prior << ','
                  << reused << ',' << z.live() << '\n';
        mode.clear();
    }
} ledger;

void finance_tick(State& z, const std::uint64_t* ids, const int* sites,
                  const int* old, const int* actions, const int* intake) {
    auto& l=ledger;
    if (l.mode.empty()) return; // Training.
    auto& w=z.w;
    const int tick=int(w.header()[kNextAbsoluteTick])-1;
    const auto* energy=field<std::int16_t>(w.row,kEnergyOffset);
    const auto* age=field<std::uint16_t>(w.row,kAgeOffset);
    const auto* born=field<std::uint64_t>(w.row,kAbsoluteBirthTickOffset);
    l.accounts.resize(w.header()[kNextAgentId]);
    for (int j=0;j<kCapacity;++j) {
        if (sites[j]<0 || !w.alive(j) || ids[j]!=w.ids()[j]) continue;
        auto& a=l.accounts.at(ids[j]);
        if (a.born<0 || a.paid) continue;
        assert(30+a.earned-a.lost-a.action-a.movement==old[j]);
        const int x=actions[j];
        a.action+=x!=0;
        if (x>=1 && x<=4) a.movement+=movement_debit(w.row,j,nullptr);
        a.good+=intake[j]>0;
        a.bad+=intake[j]<0;
        a.earned+=std::max(0,intake[j]);
        a.lost+=std::max(0,-intake[j]);
    }
    for (int j=0;j<kCapacity;++j) {
        const auto& event=w.events[kCapacity+j];
        if (event.event_kind!=2) continue;
        assert(w.alive(j) && w.ids()[j]==event.agent_id && age[j]==0 && energy[j]==30);
        auto& newborn=l.accounts.at(event.agent_id);
        assert(newborn.born<0 && tick>=l.start);
        newborn.born=tick;
        ++l.born;
        l.reused+=w.events[j].event_kind==1;
        for (auto id : {event.parent_a_id,event.parent_b_id}) {
            const int p=z.by_id.at(id);
            assert(w.alive(p) && w.ids()[p]==id && sites[p]>=0 && ids[p]==id && actions[p]==0);
            auto& a=l.accounts.at(id);
            if (a.born<0) {
                ++l.prior;
                continue;
            }
            if (a.paid++) {
                ++l.repeated;
                continue;
            }
            ++l.first;
            const int signed_food=a.earned-a.lost;
            const int net=signed_food-a.action-a.movement;
            assert(born[p]==unsigned(a.born) && age[p]==tick-a.born);
            assert(energy[p]+15==old[p] && 30+net==old[p]);
            l.identify("first");
            std::cout << ',' << id << ',' << a.born << ',' << tick << ',' << age[p]
                      << ',' << a.good << ',' << a.bad << ',' << a.earned << ',' << a.lost
                      << ',' << a.action << ',' << a.movement << ',' << signed_food
                      << ',' << net << ',' << energy[p] << '\n';
        }
    }
}
}  // namespace experience
}  // namespace

#include "earned.cpp"
