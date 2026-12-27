// Can all counted breeding children be made to earn energy of their own?
#include "report.hpp"
namespace {
struct Study : Reporter {
    void run() const {
        assert(length==8 && mu==8);
        WorldRisk risk(seed,length);
        for (std::string law : {"full","asym","static"}) {
            const Economy economy{30,law!="asym",15};
            const int transport=law=="static"?0:4;
            auto z=std::make_unique<State>(seed,Env{1,1,1,96});
            Rig r{};
            auto emit=[&](State& q, const Rig& rig, std::string label) {
                record(q,rig,(law+"_"+label).c_str());
            };
            for (int level:{128,224,288,320,352,384}) {
                r.play(*z,risk,2400,level,mu,own,false,0,false,transport,31,economy);
                emit(*z,r,std::to_string(level));
            }
            auto garden=transplant(*z,host,entire);
            auto test=[&](const char* name,int mode=own,bool mutate=false,int period=8) {
                auto p=std::make_unique<State>(*garden);
                Rig rig{};
                for (int step=0;step<2;++step) {
                    rig.play(*p,WorldRisk(host,period),step?5400:1800,384,mutate?mu:0,mode,
                             !mutate,0,false,transport,31,economy);
                    emit(*p,rig,std::string(name)+(step?"":"_start"));
                }
            };
            test("own");
            if (law!="full") continue;
            test("blind",blind);
            test("inverted",inverted);
            test("random",unrelated);
            test("immediate",immediate);
            test("iid",own,false,1);
            test("ongoing",own,true);
            test("ongoing_blind",blind,true);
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
