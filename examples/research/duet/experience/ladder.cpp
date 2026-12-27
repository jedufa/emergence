#include "report.hpp"
namespace {
struct Study : Reporter {
    void run() const {
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        WorldRisk risk(seed,length);
        Rig r{};
        for (int level:{128,224,288,320,352,384,416,448,480,512}) {
            r.play(*z,risk,2400,level,mu,own,false);
            record(*z,r,"evolve");
            auto garden=transplant(*z,host,entire);
            Probe p;
            p.run(*garden);
            record(*garden,Rig{},"probe",p);
            if (level<288) continue;
            auto test=[&](const char* name,int interval,int mode) {
                auto g=std::make_unique<State>(*garden);
                Rig rig{};
                rig.play(*g,WorldRisk(host,interval),1800,level,0,mode,true);
                record(*g,rig,name);
            };
            test("own",length,own);
            test("blind",length,blind);
            test("inverted",length,inverted);
            test("unrelated",length,unrelated);
            test("immediate",length,immediate);
            test("iid",1,own);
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
