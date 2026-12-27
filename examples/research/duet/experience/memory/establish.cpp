// Is the main remaining loss preventable during early establishment?
#include "acquisition.hpp"

int main() {
    unsigned seed,host;
    int arm;
    if (!(std::cin>>seed>>host>>arm) || seed==host || arm<0 || arm>2) return 2;
    auto src=std::make_unique<State>(seed,Env{1,1,1,96});
    Run r(cfg);
    const WorldRisk landscape(seed,8),challenge(host,8);
    auto print=[&](State& z,Run& run,const std::string& stage) {
        report(seed,host,std::to_string(arm)+","+stage,z,run);
    };
    int exposure=0;
    for (int k=1;k<=24;++k) {
        const int risk=arm==0 ? 224 : arm==1 ? (k<=2 ? 128 : 224) : 216;
        exposure+=risk;
        r.play(*src,landscape,2400,risk,8,31);
        print(*src,r,std::to_string(k));
    }
    assert(exposure==24*(arm==0 ? 224 : 216));
    auto garden=transplant(*src,host,entire);
    for (Change op:{normal,duplicate}) {
        auto z=std::make_unique<State>(*garden);
        Run a(cfg);
        for (int steps:{1800,5400}) {
            if (src->live()) a.play(*z,challenge,steps,384,8,60,op);
            std::string key=op==normal ? "own" : "same";
            print(src->live() ? *z : *src,a,key+(steps==1800 ? "_start" : ""));
        }
    }
    return std::cout.flush() ? 0 : 1;
}
