// No changes to the W32 kernel. The paired-reading study supplies the
// identical transfer and training driver in every source environment.
#ifdef RECORD_PAYMENTS
#include "payments.hpp"
#else
#include "../report.hpp"
#endif
namespace {
struct Setting {
    int threshold;
    int cutoff;
    bool low_reserves;
    bool frozen;
    int slope;
    int levels[6];
};

void configure(State& z, const Setting& s) {
    const int slope=s.slope;
    assert(slope>0 && slope<=128);
    auto* genes=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
    auto* energy=field<std::int16_t>(z.w.row,kEnergyOffset);
    assert(z.w.header()[kNextAbsoluteTick]==0 && z.live()==256);
    assert(s.cutoff>=8 && s.cutoff<=128 && s.cutoff%8==0);
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        if (s.low_reserves) energy[j]=30;
        for (int h : {0,1}) {
            assert((s.cutoff/8-16)*slope%32==0);
            genes[policy_allele_index(h,5,j)]=std::int8_t((s.cutoff/8-16)*slope/32);
            genes[policy_allele_index(h,12,j)]=std::int8_t(-slope);
        }
        express_genome(z.w.row,j);
    }
}

struct Experiment : Reporter {
    void run(Setting s) const {
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        configure(*z,s);
        const Economy economy{30,true,15};
        const WorldRisk source(seed,length),recipient(host,length);
        Rig r{};
        auto play=[&](State& q,Rig& rig,std::string name,int steps,int mode,bool mutate,bool train) {
            const int threshold=train?s.threshold:60;
#ifdef RECORD_PAYMENTS
            payments.begin(q,threshold);
#endif
            const int risk=train?s.levels[std::stoi(name)-1]:384;
            rig.play(q,train?source:recipient,steps,risk,mutate?mu:0,mode,!mutate,
                     0,false,4,threshold,economy,centered_pair);
            std::cout << s.slope << ',' << risk << ',' << s.threshold << ',' << s.cutoff << ',' << s.low_reserves << ',' << s.frozen << ',';
#ifdef RECORD_PAYMENTS
            payments.emit(q);
#endif
            record(q,rig,name.c_str());
        };
        for (int phase=1;phase<=6;++phase)
            play(*z,r,std::to_string(phase),2400,own,!s.frozen,true);
        auto garden=transplant(*z,host,entire);
        auto test=[&](std::string name, int mode, bool mutate) {
            auto g=std::make_unique<State>(*garden);
            Rig rig{};
            play(*g,rig,name+"_start",1800,mode,mutate,false);
            play(*g,rig,name,5400,mode,mutate,false);
        };
        test("intact",own,false);
        test("last",last_only,false);
        test("drop",drop_opposed,false);
        test("ongoing",own,true);
        test("repeat",last_only,true);
    }
};
}
#ifndef FOUNDING_TEST
int main() {
    Experiment z{};
    z.length=z.mu=8;
    Setting s{};
    if (!(std::cin>>z.seed>>z.host>>s.threshold>>s.cutoff>>s.low_reserves>>s.frozen>>s.slope>>z.mu)) return 2;
    for (auto& level : s.levels) if (!(std::cin>>level)) return 2;
    if (s.threshold!=31 && s.threshold!=60) return 2;
    z.run(s);
    return std::cout.flush() ? 0 : 1;
}
#endif
