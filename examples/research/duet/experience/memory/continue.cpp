// Delayed transfer. All transplants are copies, the source never sees any host.
#include "acquisition.hpp"

int main() {
    unsigned seed,host;
    if (!(std::cin>>seed>>host) || seed==host) return 2;
    auto src=std::make_unique<State>(seed,Env{1,1,1,96});
    Run r(cfg);
    const WorldRisk landscape(seed,8),challenge(host,8);
    report(seed,host,"initial",*src,r);
    for (int k=1;k<=24;++k) {
        r.play(*src,landscape,2400,224,8,31);
        report(seed,host,std::to_string(k),*src,r);
        if (k!=12 && k!=24) continue;
        auto garden=transplant(*src,host,entire);
        auto test=[&](std::string name,Change op,int minimum,int mu,bool audit=false) {
            auto z=std::make_unique<State>(*garden);
            Run a(cfg);
            for (int steps:{1800,5400}) {
                if (src->live()) a.play(*z,challenge,steps,384,mu,minimum,op,audit);
                report(seed,host,std::to_string(k)+"_"+name+(steps==1800 ? "_start" : ""),
                       src->live() ? *z : *src,a);
            }
        };
        test("own",normal,31,0,true);
        test("same",duplicate,31,0);
        test("strict",normal,60,0,true);
        test("erased",duplicate,60,0);
        test("ongoing",normal,60,8);
        test("control",duplicate,60,8);
    }
    return std::cout.flush() ? 0 : 1;
}
