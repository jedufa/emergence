// Diagnostic replay from founding. Same native controller and development
// protocol as world.cpp. No import or export of resumable reference saves.
#include "observe.hpp"
#include "layout.hpp"

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const int arm=std::stoi(argv[4]);
    assert(arm>=0 && arm<4);
    const auto path=std::string(argv[1])+"/";
    d4::configure({field_key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    auto& z=*model;
    initialize(z,seed,true);
    auto meter=std::make_unique<Census>(path+"prefix");
    auto& w=*meter;
    w.pool=true;
    w.mode=1;
    Layout env(seed,arm&1,arm&2);
    Budget b;
    Test audit;
    audit.inspect=true;
    for (int i=1;i<=blocks;++i) {
        w.q={};
        const auto c=play(z,env,span,144,true,audit,w);
        w.collect(c);
        assert(c.checks==w.q.audited && w.closed);
        ++b.completed;
        b.ticks+=c.ticks; b.decisions+=c.decisions; b.births+=c.births;
        b.paid+=w.q.paid; b.checks+=c.checks;
        if (i==1) w.m.at2400=c.active;
        if (i==2) w.m.at4800=c.active;
    }
    keep_state(z,path+"entry");
    const auto n=z.live(); const auto mutation=z.w.header()[kMutationCount];
    const auto before=w.m.risk;
    w.pool=false;
    w.frozen=true;
    w.q={};
    const auto c=play(z,env,challenge,384,false,Test{},w);
    w.collect(c);
    assert(z.w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w.audited_births);
    keep_state(z,path+"normal");
    std::cout<<env.hazards[0]<<' '<<env.hazards[1]<<' '<<w.m.at2400<<' '<<w.m.at4800
             <<' '<<n<<' '<<c.active<<' '<<b.ticks+c.ticks<<' '<<b.decisions+c.decisions
             <<' '<<b.births+c.births<<' '<<w.m.risk<<' '<<w.m.actions[5]<<' '<<w.m.earned
             <<' '<<w.m.lost<<' '<<b.paid+w.q.paid<<' '<<c.ticks<<' '<<c.births
             <<' '<<c.decisions<<' '<<w.m.risk-before<<'\n';
    return std::cout.flush() ? 0 : 1;
}
