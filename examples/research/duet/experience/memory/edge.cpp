// Independent replication of schedule 2 with a short matched 224 control.
#include "acquisition.hpp"

int main() {
    unsigned seed,host;
    if (!(std::cin>>seed>>host) || seed==host) return 2;
    constexpr int arm=2;
    auto src=std::make_unique<State>(seed,Env{1,1,1,96});
    Run r(cfg);
    const WorldRisk landscape(seed,8),challenge(host,8);
    auto print=[&](State& z,Run& run,const std::string& stage) {
        report(seed,host,std::to_string(arm)+","+stage,z,run);
    };
    auto reference=std::make_unique<State>(*src);
    Run control(cfg);
    for (int k=1;k<=6;++k) {
        control.play(*reference,landscape,2400,224,8,31);
        print(*reference,control,"ref"+std::to_string(k));
    }
    for (int k=1;k<=24;++k) {
        r.play(*src,landscape,2400,216,8,31);
        print(*src,r,std::to_string(k));
    }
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
