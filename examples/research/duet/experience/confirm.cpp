// Test post-action feedback without either of the externally supplied signs.
#include "report.hpp"
namespace {
struct Study : Reporter {
    void run() const {
        assert(length==8 && mu==8);
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        Rig r{};
        WorldRisk risk(seed,length);
        for (int level:{128,224,288,320,352,384}) {
            r.play(*z,risk,2400,level,mu,own,false);
            record(*z,r,std::to_string(level).c_str(),{},true);
        }
        auto garden=transplant(*z,host,entire);
        Probe p;
        p.run(*garden);
        record(*garden,Rig{},"probe",p,true);
        const auto test=[&](const char* name,int interval,int mode,int level=384,int removal=1,bool mutate=false) {
            auto g=std::make_unique<State>(*garden);
            Rig rig{};
            const bool audit=mode==own && interval==8 && level==384 && removal==1 && !mutate;
            rig.play(*g,WorldRisk(host,interval),3600,level,mutate?mu:0,mode,!mutate,removal,audit);
            record(*g,rig,name,{},true);
        };
        test("own",8,own);
        test("blind",8,blind);
        test("inverted",8,inverted);
        test("unrelated",8,unrelated);
        test("delayed",8,delayed);
        test("immediate",8,immediate);
        test("only_food",8,food_only);
        test("no_food",8,no_food);
        test("iid",1,own);
        test("short",4,own);
        test("short_blind",4,blind);
        test("long",16,own);
        test("long_blind",16,blind);
        test("ordinary",8,own,384,0);
        test("ongoing",8,own,384,1,true);
        test("ongoing_blind",8,blind,384,1,true);
        test("half",8,own,512);
    }
};
}
int main() {
    Study s{};
    if (!(std::cin>>s.seed>>s.host>>s.length>>s.mu)) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
