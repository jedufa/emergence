// Fixed-bin prospective tests alongside the four-origin development check.
#include "experiment.hpp"
namespace {
using namespace internal;
struct Compare {
    unsigned seed,host;
    Sensor x;
    void record(State& z,const Experiment& r,const std::string& stage) const {
        const auto& v=r.m;
        std::cout << seed << ',' << host << ',' << x.width << ',' << stage
                  << ',' << z.live() << ',' << z.m.births << ',' << z.m.breeders << ',' << z.m.mutations
                  << ',' << v.t << ',' << v.decisions << ',' << v.bad_sites << ',' << v.gathers
                  << ',' << v.risky_attempts << ',' << z.m.good << ',' << z.m.bad << ',' << v.positive
                  << ',' << v.negative;
        r.a.emit();
        r.a.emit_more();
        std::cout << '\n';
    }
    void founders(State& z) const {
        // A standardized grid from an empty hidden state, before selection
        // in the host. A six-unit signed harvest is hypothetical here.
        Experiment r{x,true};
        auto& w=z.w;
        auto* e=field<std::int16_t>(w.row,kEnergyOffset);
        const auto mask=(laws | std::uint64_t(kSymmetricJungle)) & ~kMutation;
        const auto key=rng_tick_key(w.header(),0);
        for (int j=0;j<kCapacity;++j) if (w.alive(j)) {
            const auto saved=e[j];
            assert(z.agents[j].h==Hidden{});
            for (int middle=12;middle<=60;middle+=8) {
                e[j]=std::int16_t(middle);
                History h{};
                h.seen=2;
                h.food=true;
                h.to=middle;
                h.from=middle-5;
                r.a.measure(w.row,j,key,mask,z.agents[j],h,x,intact,-1,6,0,true);
            }
            e[j]=saved;
        }
        record(z,r,"founders");
    }
    void run() const {
        auto z=std::make_unique<State>(seed,Env{1,1,1,96});
        Experiment r{x,true};
        WorldRisk site(seed,8),recipient(host,8);
        for (int i=1;i<=6;++i) {
            r.run(*z,site,2400,224,31,8,intact,false);
            record(*z,r,std::to_string(i));
        }
        auto garden=transplant(*z,host,entire);
        founders(*garden);
        for (int minimum:{31,60}) {
            if (minimum==60 && x.width!=8) continue;
            const int risk=minimum==31 ? 384 : 320;
            auto test=[&](std::string name,Intervention op,bool food=false) {
                auto p=std::make_unique<State>(*garden);
                Experiment t{x,true};
                for (int steps:{1800,5400}) {
                    t.run(*p,recipient,steps,risk,minimum,0,op,op==intact || op==cut,food);
                    record(*p,t,std::to_string(minimum)+"_"+name+(steps==1800?"_start":""));
                }
            };
            test("intact",intact);
            test("cut",cut);
            test("repeat",repeat);
            test("after",repeat,true);
            test("blind",blank);
        }
    }
};
}
int main() {
    unsigned seed,host;
    int width;
    if (!(std::cin>>seed>>host>>width) || (width!=8 && width!=6)) return 2;
    Compare{seed,host,{width,32}}.run();
    return std::cout.flush() ? 0 : 1;
}
