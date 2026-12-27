#include "report.hpp"
namespace {
struct Study : Reporter {
    void run() const {
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        WorldRisk risk(seed,length);
        Rig r{};
        for (int k=1;k<=4;++k) {
            r.play(*z,risk,3000,128*k,mu,own,false);
            record(*z,r,k==1?"warm":k==2?"second":k==3?"third":"hard");
        }
        auto garden=transplant(*z,host,entire);
        Probe p;
        p.run(*garden);
        record(*garden,Rig{},"probe",p);
        auto test=[&](const char* name,int interval,int mode,int cleanup=1) {
            auto g=std::make_unique<State>(*garden);
            Rig rig{};
            rig.play(*g,WorldRisk(host,interval),2400,512,0,mode,true,cleanup);
            record(*g,rig,name);
        };
        test("own",length,own);
        test("blind",length,blind);
        test("inverted",length,inverted);
        test("unrelated",length,unrelated);
        test("immediate",length,immediate);
        test("delayed",length,delayed);
        test("iid",1,own);
        test("ordinary",length,own,0);
    }
};
}
int main() {
    Study s{};
    if (!(std::cin>>s.seed>>s.host>>s.length>>s.mu)) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
