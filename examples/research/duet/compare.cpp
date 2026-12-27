// Distinguish joint temporal agreement from safe single-pair specialization.
#include "upkeep.hpp"
#include "exact.hpp"

namespace {
struct Comparison : Regime {
    void record(State& z, int cost, const char* stage, int test=0) const {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ','
                  << (DUET_ACTIVATION+1) << ',' << cost;
        z.emit(stage);
        auto p = test ? probe(z,test==1) : Probe{};
        for (auto v:p.masks) std::cout << ',' << v;
        std::cout << ',' << p.majority_pairs;
        (test ? exact(z,test==1) : Exact{}).emit();
        std::cout << '\n';
    }
    void run() const {
        auto z=std::make_unique<State>(seed,Env{1,a,b,96});
        for (int k=1;k<=4;++k) {
            step(*z,4800,256*k,0);
            record(*z,-1,k==1?"warm":k==2?"second":k==3?"third":"hard");
        }
        auto start=transplant(*z,host,entire);
        record(*start,-1,"probe",1);
        for (int cost:{0,2}) {
            auto g=std::make_unique<State>(*z);
            for (int k=1;k<=3;++k) {
                step(*g,4800,1024,std::min(k,cost));
                record(*g,cost,k==1?"extend1":k==2?"extend2":"extend3");
            }
            auto garden=transplant(*g,host,entire);
            record(*garden,cost,"probe",1);
            const auto test=[&](const char* name,int fee,int change=0,int da=0,int db=0) {
                auto p=std::make_unique<State>(*garden);
                step(*p,1800,1024,fee,true,change,da,db);
                record(*p,cost,name);
            };
            test("free",0);
            test("intact",2);
            if (DUET_ACTIVATION!=8 || cost!=2) continue;
            record(*garden,cost,"cut_probe",2);
            test("noise_a",2,1);
            test("noise_b",2,2);
            test("cut",2,3);
            test("a1",2,0,-1);
            test("a3",2,0,1);
            test("b0",2,0,0,-1);
            test("b2",2,0,0,1);
            for (auto& agent:garden->agents) for (auto& chromosome:agent.g.copy)
                std::fill(chromosome.begin()+intercept,chromosome.end(),0);
            record(*garden,cost,"reset_probe",1);
            test("reset",2);
        }
    }
};
}
int main() {
    Comparison s{};
    if (!(std::cin>>s.seed>>s.host>>s.a>>s.b)) return 2;
    s.mu=2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
