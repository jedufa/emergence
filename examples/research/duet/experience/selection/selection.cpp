#include "shadow.hpp"
namespace {
using namespace selection;

struct SelectionStudy {
    unsigned seed,host;
    int period;
    void play() const {
        assert(period==1 || period==8);
        auto src=std::make_unique<Observed>(seed,Env{1,1,1,96});
        Run r(cfg);
        const WorldRisk landscape(seed,period),challenge(host,8);
        auto report=[&](State& z,Run& runner,int stage,std::string name,bool donor=false) {
            Census active,silent[copies];
            for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
                active.add(z.agents[j].g);
                if (donor) for (int q=0;q<copies;++q) silent[q].add(src->silent[j][q]);
            }
            std::cout << seed << ',' << host << ',' << n << ',' << period
                      << ',' << stage << ',' << name;
            active.emit();
            for (auto v:silent) v.emit();
            runner.q.emit(z,true);
        };
        for (int k=1;k<=12;++k) {
            r.play(*src,landscape,2400,224,8,31);
            report(*src,r,k,"train",true);
            if (k!=6 && k!=12) continue;
            auto garden=transplant(*src,host,entire);
            auto assay=[&](State& start,std::string name,Change op,int minimum,int mu) {
                auto p=std::make_unique<State>(start);
                Run test(cfg);
                for (int steps:{1800,5400}) {
                    if (src->live()) test.play(*p,challenge,steps,384,mu,minimum,op,!mu && op==normal);
                    report(src->live() ? *p : static_cast<State&>(*src),test,k,
                           name+(steps==1800 ? "_start" : ""));
                }
            };
            assay(*garden,"own",normal,31,0);
            assay(*garden,"same",duplicate,31,0);
            assay(*garden,"ongoing",normal,60,8);
            assay(*garden,"control",duplicate,60,8);
            // Substitute shadow zero in the same source slots. The normal
            // transplant uses the exact same sampling, native genes and host.
            if (k==12) {
                auto shadow=std::make_unique<State>(*src);
                for (int j=0;j<kCapacity;++j) if (src->w.alive(j))
                    shadow->agents[j].g=src->silent[j][0];
                auto other=transplant(*shadow,host,entire);
                assert(!std::memcmp(other->w.row,garden->w.row,kStateBytes));
                assay(*other,"silent",normal,31,0);
            }
        }
    }
};
}
int main() {
    SelectionStudy t{};
    if (!(std::cin>>t.seed>>t.host>>t.period) || t.host==t.seed) return 2;
    t.play();
    return std::cout.flush() ? 0 : 1;
}
