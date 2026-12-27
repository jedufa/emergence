// No changes to the trajectory before 1,800. Fork the same surviving
// population in place and stop new mutation in every treatment.
#include "place.hpp"

namespace {
constexpr Economy budget{30,true,15};
struct Study : Reporter {
    unsigned layout;

    void follow(State& start,WorldRisk& risk,int steps) const {
        auto p=std::make_unique<State>(start);
        Rig rig{};
        const auto before=p->w.header()[kMutationCount];
        rig.play(*p,risk,steps,384,0,own,true,0,false,4,60,budget,centered_pair);
        assert(!p->m.mutations && before==p->w.header()[kMutationCount]);
        const auto& m=rig.m;
        for (long x : {long(p->live()),p->m.births,p->m.breeders,p->m.mutations,m.t,m.decisions,
                       m.bad_sites,m.gathers,m.risky_attempts,p->m.good,p->m.bad,m.positive,m.negative})
            std::cout << ',' << x;
    }

    void run() const {
        auto donor=std::make_unique<State>(seed,Env{1,1,1,96});
        WorldRisk original(seed,8),risk(host,8);
        Rig r{};
        for (int phase=1;phase<=6;++phase) {
            r.play(*donor,original,2400,224,8,own,false,0,false,4,31,budget,centered_pair);
            record(*donor,r,std::to_string(phase).c_str());
        }
        auto garden=transplant(*donor,host,entire);
        auto fresh=std::make_unique<World>(garden->w);
        Rig host_rig{};
        host_rig.play(*garden,risk,1800,384,8,own,false,0,false,4,60,budget,centered_pair);
        record(*garden,host_rig,"ongoing_start");
        Placement plan(garden->w,layout);
        Snapshot baseline(garden->w,risk);
        std::vector<int> sites;
        for (auto change : {unchanged,translate,scatter,tiles,paired,clear_damage,
                            fresh_sites,redistribute,supplement,paired_clear}) {
            auto state=std::make_unique<State>(*garden);
            plan.apply(state->w,*fresh,change);
            Snapshot s(state->w,risk);
            assert(s.alive==baseline.alive && s.negative==baseline.negative);
            assert(s.ages==baseline.ages && s.health==baseline.health);
            assert(s.total==baseline.total+(change==supplement ? 30*s.alive : 0));
            if (change==tiles) sites=s.occupied;
            if (change==paired || change==paired_clear) {
                assert(s.occupied==sites);
                assert(s.opposite>=std::min(s.negative,s.alive-s.negative));
            }
            std::cout << "R," << seed << ',' << host << ',' << layout << ',' << names[change];
            s.emit();
            follow(*state,risk,128);
            follow(*state,risk,5400);
            std::cout << '\n';
        }
    }
};
}
int main() {
    Study s{};
    s.length=8; s.mu=8;
    if (!(std::cin>>s.seed>>s.host>>s.layout)) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
