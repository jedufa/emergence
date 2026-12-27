// Separate development and prospective runs use the same executable.
#include "study.hpp"

namespace {
using namespace levels;
struct Compare {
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
    void run() const {
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        Observer r{};
        WorldRisk risk(seed,8);
        for (int k:{128,224,288,320,352,384}) {
            r.run(*z,risk,2400,k,8,model);
            record(*z,r,std::to_string(k).c_str());
        }
        auto garden=transplant(*z,host,entire);
        Observer probe{};
        auto& w=garden->w;
        auto* e=field<std::int16_t>(w.row,kEnergyOffset);
        const auto key=rng_tick_key(w.header(),0);
        for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
            const auto saved=e[j];
            History h{};
            for (int value=8;value<=56;value+=8) {
                e[j]=std::int16_t(value);
                h.to=value;
                probe.pairs.compare(w.row,j,key,garden->agents[j],h,model,true,4);
            }
            e[j]=saved;
        }
        record(*garden,probe,"probe");
        const auto test=[&](const char* name,Intervention op,int interval=8) {
            auto g=std::make_unique<State>(*garden);
            Observer rig{};
            rig.run(*g,WorldRisk(host,interval),3600,384,0,model,op,
                    interval==8 && (op==intact || op==cut));
            record(*g,rig,name);
        };
        test("own",intact);
        test("blind",blank);
        test("immediate",cut);
        test("delayed",stale);
        test("repeat",repeat);
        test("iid",intact,1);
    }
};
}
int main() {
    unsigned s,h,k;
    if (!(std::cin>>s>>h>>k) || k>1) return 2;
    Compare{s,h,k ? raw : centered}.run();
    return std::cout.flush() ? 0 : 1;
}
