// Expose the mating threshold during evolution and reset the initial forager
// in the source only. This changes neither transfer fees nor offspring credit.
#include "report.hpp"
namespace {
struct Study : Reporter {
    int rule,minimum,cutoff;
    Economy policy_cost{};
    void run() const {
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        assert(cutoff>=8 && cutoff<=128 && cutoff%8==0);
        auto* policy=field<std::int8_t>(z->w.row,kPolicyAllelesOffset);
        for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
            for (int h:{0,1}) policy[policy_allele_index(h,5,j)]=std::int8_t(cutoff/8-16);
            express_genome(z->w.row,j);
        }
        auto emit=[&](State& y,const Rig& r,const char* name) {
            std::cout << rule << ',' << minimum << ',' << cutoff << ',';
#ifdef EXPENSE
            std::cout << policy_cost.credit << ',' << policy_cost.symmetric << ',';
#ifdef SPLIT
            std::cout << policy_cost.fee << ',';
#endif
#endif
            record(y,r,name);
        };
        WorldRisk risk(seed,length);
        Rig r{};
        for (int level:{128,224,288,320,352,384}) {
            r.play(*z,risk,2400,level,mu,own,false,rule==1,false,rule==4?4:0,minimum,policy_cost);
            emit(*z,r,std::to_string(level).c_str());
        }
        auto garden=transplant(*z,host,entire);
        auto test=[&](const char* name,int mode=own,bool mutate=false) {
            auto g=std::make_unique<State>(*garden);
            Rig rig{};
            rig.play(*g,WorldRisk(host,length),3600,384,mutate?mu:0,mode,!mutate,
                     rule==1,false,rule==4?4:0,minimum,policy_cost);
            emit(*g,rig,name);
        };
        test("own");
        test("blind",blind);
        test("ongoing",own,true);
    }
};
}
int main() {
    Study s{};
    if (!(std::cin>>s.seed>>s.host>>s.length>>s.mu>>s.rule>>s.minimum>>s.cutoff)) return 2;
#ifdef EXPENSE
    if (!(std::cin>>s.policy_cost.credit>>s.policy_cost.symmetric)) return 2;
#ifdef SPLIT
    if (!(std::cin>>s.policy_cost.fee) || s.policy_cost.credit!=2*s.policy_cost.fee) return 2;
#endif
#endif
    s.run();
    return std::cout.flush() ? 0 : 1;
}
