// Development comparison with a conservative family transfer and local waste transport.
#include "study.hpp"

namespace {
using namespace levels;
struct Strict {
    unsigned seed,host;
    Reading model;
    void record(State& z,const Observer& r,const char* stage) const {
        const auto& v=r.m;
        std::cout << seed << ',' << host << ',' << names[model] << ',' << stage
                  << ',' << z.live() << ',' << z.m.births << ',' << z.m.breeders << ',' << z.m.mutations
                  << ',' << v.t << ',' << v.decisions << ',' << v.bad_sites << ',' << v.gathers
                  << ',' << v.risky_attempts << ',' << z.m.good << ',' << z.m.bad << ',' << v.positive
                  << ',' << v.negative;
        for (auto k:v.previous) std::cout << ',' << k;
        for (auto k:v.after) std::cout << ',' << k;
        r.pairs.emit();
        std::cout << '\n';
    }
    void transfer(State& z,int risk,bool ramp) const {
        auto garden=transplant(z,host,entire);
        const auto prefix=ramp ? std::to_string(risk)+"_" : std::string{};
        const auto test=[&](const char* name,Intervention op,int interval=8,int mutation=0) {
            auto g=std::make_unique<State>(*garden);
            Observer rig{};
            const bool audit=model!=native && !mutation && interval==8 && (op==intact || op==cut);
            rig.run(*g,WorldRisk(host,interval),7200,risk,mutation,model,op,audit,true);
            record(*g,rig,(prefix+name).c_str());
        };
        test("own",intact);
        test("immediate",cut);
        test("blind",blank);
        if (ramp) return;
        test("iid",intact,1);
        test("ongoing",intact,8,8);
        test("ongoing_blind",blank,8,8);
    }
    void run(bool ramp) const {
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        Observer r{};
        WorldRisk risk(seed,8);
        const auto stages=ramp ? std::vector<int>{128,224,256,272,288}
                               : std::vector<int>{128,224,288,320,352,384};
        for (int k:stages) {
            r.run(*z,risk,2400,k,8,model,intact,false,true);
            record(*z,r,std::to_string(k).c_str());
            if (ramp && k>=224) transfer(*z,k,true);
        }
        if (!ramp) transfer(*z,384,false);
    }
};
}
int main(int argc,char** argv) {
    unsigned i,k;
    if (!(std::cin>>i>>k) || i>=4 || k>=3 || argc>2 ||
        (argc==2 && std::string(argv[1])!="--ramp")) return 2;
    constexpr Reading models[]={centered,raw,native};
    Strict{1050000013u+2111*i,1060000019u+2179*i,models[k]}.run(argc==2);
    return std::cout.flush() ? 0 : 1;
}
