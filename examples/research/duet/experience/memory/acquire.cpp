// Frozen two-unit test of an acquired comparison with a single input.
#include "acquisition.hpp"

int main() {
    unsigned seed,host;
    if (!(std::cin>>seed>>host) || seed==host) return 2;
    auto src=std::make_unique<State>(seed,Env{1,1,1,96});
    Run r(cfg);
    const WorldRisk landscape(seed,8);
    report(seed,host,"initial",*src,r);
    for (int k=1;k<=6;++k) {
        r.play(*src,landscape,2400,224,8,31);
        report(seed,host,std::to_string(k),*src,r);
    }
    // Extinct sources are counted as failures in every arm.
    auto garden=transplant(*src,host,entire);
    const WorldRisk challenge(host,8);
    auto test=[&](std::string name,Change op,int minimum=31,int mu=0,bool audit=false) {
        auto z=std::make_unique<State>(*garden);
        Run a(cfg);
        for (int steps:{1800,5400}) {
            if (src->live()) a.play(*z,challenge,steps,384,mu,minimum,op,audit);
            report(seed,host,name+(steps==1800 ? "_start" : ""),src->live() ? *z : *src,a);
        }
    };
    test("own",normal,31,0,true);
    test("cut",disconnect,31,0,true);
    test("same",duplicate);
    test("drop",disable_delta);
    test("keep",preserve_delta);
    test("food",without_food);
    test("other",except_food);
    test("blank",mute);
    test("strict",normal,60,0,true);
    test("erased",duplicate,60);
    test("ongoing",normal,60,8);
    test("control",duplicate,60,8);
    return std::cout.flush() ? 0 : 1;
}
