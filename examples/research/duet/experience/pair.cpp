// Can selection find a comparison from two consecutive energy levels?
#include "report.hpp"
namespace {
struct Study : Reporter {
    void run(ReadingPair sensor) const {
        assert(length==8 && mu==8);
        WorldRisk risk(seed,length);
        const Economy economy{30,true,15};
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        Rig r{};
        auto emit=[&](State& q, const Rig& rig, std::string label) {
            record(q,rig,(std::to_string(int(sensor))+"_"+label).c_str(),{},
#ifdef DEVELOP
                   false
#else
                   true
#endif
            );
        };
        for (int level:{128,224,288,320,352,384}) {
            r.play(*z,risk,2400,level,mu,own,false,0,false,4,31,economy,sensor);
            emit(*z,r,std::to_string(level));
        }
        auto garden=transplant(*z,host,entire);
        auto test=[&](const char* name,int mode=own,bool mutate=false,int period=8) {
            bool audit=false;
#ifndef DEVELOP
            audit=mode==own && !mutate && period==8;
#endif
            auto p=std::make_unique<State>(*garden);
            Rig rig{};
            for (int step=0;step<2;++step) {
                rig.play(*p,WorldRisk(host,period),step?5400:1800,384,mutate?mu:0,mode,
                         !mutate,0,audit,4,31,economy,sensor);
                emit(*p,rig,std::string(name)+(step?"":"_start"));
            }
        };
        test("own");
        test("last",last_only);
        test("first",first_only);
        test("cut",immediate);
        test("ongoing",own,true);
#ifndef DEVELOP
        test("blind",blind);
        test("swap",swap_pair);
        test("food",flatten_food);
        test("drop",drop_opposed);
        test("keep",keep_opposed);
        test("iid",own,false,1);
        test("ongoing_last",last_only,true);
#endif
    }
};
}
int main() {
    Study s{};
    if (!(std::cin>>s.seed>>s.host>>s.length>>s.mu)) return 2;
#ifdef DEVELOP
    for (auto k:{full_pair,centered_pair,bin_pair,fine_pair}) s.run(k);
#else
    s.run(centered_pair);
#endif
    return std::cout.flush() ? 0 : 1;
}
