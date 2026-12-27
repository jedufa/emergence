// Joint test of endogenous energy feedback and conservative waste movement.
#include "report.hpp"
namespace {
struct Study : Reporter {
    void run() const {
        assert(length==8 && mu==8);
        WorldRisk risk(seed,length);
        for (int rule : {0,1,4}) {
            auto z=std::make_unique<State>(seed,Env{1,1,1,96});
            Rig r{};
            auto emit=[&](State& q, const Rig& rig, std::string label) {
                record(q,rig,(std::to_string(rule)+"_"+label).c_str());
            };
            for (int level:{128,224,288,320,352,384}) {
                r.play(*z,risk,2400,level,mu,own,false,rule==1,false,rule==4?4:0);
                emit(*z,r,std::to_string(level));
            }
            auto garden=transplant(*z,host,entire);
            auto test=[&](const char* name,int env,int mode=own,bool mutate=false,int minimum=30) {
                auto p=std::make_unique<State>(*garden);
                Rig rig{};
                for (int step=0;step<2;++step) {
                    rig.play(*p,WorldRisk(host,8),step?5400:1800,384,mutate?mu:0,mode,
                             !mutate,env==1,false,env==4?4:0,minimum);
                    emit(*p,rig,std::string(name)+(step?"":"_start"));
                }
            };
            test("ordinary",0);
            test("extra",1);
            test("flux",4);
            if (rule!=4) continue;
            test("blind",4,blind);
            test("inverted",4,inverted);
            test("random",4,unrelated);
            test("immediate",4,immediate);
            test("ongoing",4,own,true);
            test("ongoing_blind",4,blind,true);
            test("pay31",4,own,false,31);
            test("pay61",4,own,false,61);
            test("pay100",4,own,false,100);
            test("blind61",4,blind,false,61);
        }
    }
};
}
int main() {
    Study s{};
    if (!(std::cin>>s.seed>>s.host>>s.length>>s.mu)) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
