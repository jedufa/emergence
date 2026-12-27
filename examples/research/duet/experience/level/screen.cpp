#include "study.hpp"

namespace {
using namespace levels;
constexpr unsigned source(unsigned i) { return 1050000013u+2111*i; }
constexpr unsigned host_seed(unsigned i) { return 1060000019u+2179*i; }

struct Run : Reporter {
    void replay(Reading model) const {
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        Observer r{};
        WorldRisk risk(seed,length);
        for (int k:{128,224,288,320,352,384}) {
            r.run(*z,risk,2400,k,mu,model);
            record(*z,r,std::to_string(k).c_str());
        }
        auto garden=transplant(*z,host,entire);
        const auto test=[&](const char* name,Intervention op,int interval=8) {
            auto g=std::make_unique<State>(*garden);
            Observer rig{};
            rig.run(*g,WorldRisk(host,interval),3600,384,0,model,op);
            record(*g,rig,name);
        };
        test("own",intact);
        test("blind",blank);
        test("zero",zero);
        test("immediate",cut);
        test("delayed",stale);
        test("iid",intact,1);
    }
};
}

int main() {
    unsigned i,k;
    if (!(std::cin>>i>>k) || i>=4 || k>=std::size(names)) return 2;
    Run run{};
    run.seed=source(i);
    run.host=host_seed(i);
    run.mu=run.length=8;
    run.replay(Reading(k));
    return std::cout.flush() ? 0 : 1;
}
