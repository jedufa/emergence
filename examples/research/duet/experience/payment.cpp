// Stress existing paired-reading recipients by requiring 30 extra energy units.
#include "report.hpp"
namespace {
struct Study : Reporter {
    void run() const {
        assert(length==8 && mu==8);
        const Economy economy{30,true,15};
        WorldRisk risk(seed,length),recipient(host,length);
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        Rig r{};
        for (int level:{128,224,288,320,352,384}) {
            r.play(*z,risk,2400,level,mu,own,false,0,false,4,31,economy,centered_pair);
            record(*z,r,std::to_string(level).c_str());
        }
        auto garden=transplant(*z,host,entire);
        auto test=[&](std::string name,int threshold,int mode,bool mutate) {
            auto p=std::make_unique<State>(*garden);
            Rig rig{};
            for (int steps:{1800,5400,28800}) {
                if (steps==28800 && !mutate) return;
                rig.play(*p,recipient,steps,384,mutate?mu:0,mode,!mutate,
                         0,false,4,threshold,economy,centered_pair);
                record(*p,rig,(name+(steps==1800?"_start":steps==5400?"":"_long")).c_str());
            }
        };
        test("reference",31,own,true);
        test("intact",60,own,false);
        test("last",60,last_only,false);
        test("drop",60,drop_opposed,false);
        test("ongoing",60,own,true);
        test("repeat",60,last_only,true);
    }
};
}
int main() {
    Study s{};
    if (!(std::cin>>s.seed>>s.host>>s.length>>s.mu)) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
