#include "contest.hpp"

int main() {
    using namespace contest;
    unsigned seed,host;
    if (!(std::cin>>seed>>host)) return 2;
    auto src=source(seed);
    assert(src->live());
    for (auto payload:{circuit,entire}) {
        auto garden=transplant(*src,host,payload);
        Arrangement plan(*garden);
        for (auto [risk,period]:{std::pair{0,8},{128,8},{224,8},{224,1},{384,8}}) {
            WorldRisk env(host,period);
            for (auto [rare,res]:{std::pair{none,none},{evolved,evolved},{evolved,none},
                                {none,evolved},{evolved,severed},{severed,severed}}) {
                auto p=std::make_unique<State>(*garden);
                plan.assign(*p,16,rare,res);
                Run r(cfg);
                for (int steps:{600,1200,1800}) {
                    r.play(*p,env,steps,risk,0,31);
                    std::cout << seed << ',' << host << ',' << int(payload) << ',' << risk << ','
                              << period << ',' << rare << ',' << res << ',' << steps;
                    Stats(*p).print();
                    r.q.emit(*p);
                }
            }
        }
    }
    return std::cout.flush() ? 0 : 1;
}
