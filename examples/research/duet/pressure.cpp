#include "upkeep.hpp"
namespace {
struct Study : Regime {
    void record(State& z, int cost, const char* label, Probe p = {}) const {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ','
                  << (DUET_ACTIVATION+1) << ',' << mu << ',' << cost;
        z.emit(label);
        for (auto v:p.masks) std::cout << ',' << v;
        std::cout << ',' << p.majority_pairs << '\n';
    }
    void run() const {
        auto z=std::make_unique<State>(seed,Env{1,a,b,96});
        for (int k=1;k<=4;++k) {
            step(*z,4800,256*k,0);
            record(*z,-1,k==1?"warm":k==2?"second":k==3?"third":"hard");
        }
        auto start=transplant(*z,host,entire);
        record(*start,-1,"probe",probe(*start));
        for (int cost:{0,2,3}) {
            auto g=std::make_unique<State>(*z);
            for (int k=1;k<=3;++k) {
                step(*g,4800,1024,std::min(k,cost));
                record(*g,cost,k==1?"extend1":k==2?"extend2":"extend3");
            }
            auto garden=transplant(*g,host,entire);
            record(*garden,cost,"probe",probe(*garden));
            for (int j=0;j<4;++j) {
                auto p=std::make_unique<State>(*garden);
                step(*p,1800,1024,cost,true,j);
                record(*p,cost,j==0?"intact":j==1?"noise_a":j==2?"noise_b":"cut");
            }
        }
    }
};
}
int main() {
    Study s{};
    if (!(std::cin>>s.seed>>s.host>>s.a>>s.b>>s.mu)) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
