// One environment. No refounding, reproduction subsidies or mutation pause.
#include "acquisition.hpp"

namespace {
void initialize_low(State& z) {
    auto* genes=field<std::int8_t>(z.w.row,kPolicyAllelesOffset);
    auto* energy=field<std::int16_t>(z.w.row,kEnergyOffset);
    assert(z.live()==256);
    int balance=0;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        energy[j]=30;
        balance+=energy[j];
        for (int h:{0,1}) {
            genes[policy_allele_index(h,5,j)]=64/8-16;
            for (auto v:z.agents[j].g.copy[h]) assert(v==0);
        }
        express_genome(z.w.row,j);
    }
    assert(balance==7680);
}
}

int main() {
    unsigned seed,background;
    if (!(std::cin>>seed>>background) || background!=144) return 2;
    auto src=std::make_unique<State>(seed,Env{1,1,1,96});
    initialize_low(*src);
    const WorldRisk landscape(seed,8);
    Run r(cfg);
    for (int k=1;k<=24;++k) {
        r.play(*src,landscape,2400,background,8,60);
        report(seed,background,"source"+std::to_string(k),*src,r);
        if (k!=6 && k!=24) continue;
        auto test=[&](std::string name,int risk,Change op) {
            auto z=std::make_unique<State>(*src);
            Run a(cfg);
            for (int part=1;part<=4;++part) {
                if (z->live())
                    assert(z->w.header()[kNextAbsoluteTick]==unsigned(k*2400+3600*(part-1)));
                a.play(*z,landscape,3600,risk,8,60,op);
                report(seed,background,name+std::to_string(part),*z,a);
            }
        };
        if (k==6) test("early",384,normal);
        else {
            test("hard",384,normal);
            test("repeat",384,duplicate);
            test("mild",background,normal);
            test("mild_repeat",background,duplicate);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
