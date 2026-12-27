// Using both a two- and a three-tick forecast, without a delay line.
#include "probe.hpp"

namespace {
using namespace duet;
struct Study {
    unsigned seed, host;
    int a, b, mu, profile, extended;
    void record(State& z, const char* name, bool query=false) const {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ',' << n << ','
                  << mu << ',' << profile << ',' << extended;
        z.emit(name);
        (query ? probe(z) : Probe{}).emit();
        std::cout << '\n';
    }
    void run() const {
        auto z = std::make_unique<State>(seed,Env{3,a,b,96});
        const auto phase = [&](int steps, int ra, int rb, const char* name) {
            z->reset();
            z->advance({steps,ra,rb,mu,1});
            record(*z,name);
        };
        // Same total time and summed risk levels at matched stages.
        assert(profile>=0 && profile<=5);
        const int skew = profile==0 ? 0 : profile==1 ? 32 : profile==2 ? 64 :
                         profile==3 ? 96 : profile==4 ? -64 : -96;
        phase(4800,128-skew,128+skew,"warm");
        phase(3600,224-skew,224+skew,"first");
        phase(5400,320-skew,320+skew,"add");
        phase(5400,464-skew,464+skew,"middle");
        phase(3600,672,672,"rise");
        phase(2400,1024,1024,"hard");
        const auto recipient = [&](const char* name, int noise, int da=0, int db=0, bool cut=false) {
            auto g = transplant(*z,host,entire);
            g->advance({1800,1024,1024,0,1,noise==1,noise==2,cut,true,da,db});
            record(*g,name);
        };
        auto g = transplant(*z,host,entire);
        record(*g,"probe",true);
        recipient("intact",0);
        recipient("noise_a",1);
        recipient("noise_b",2);
        if (!extended) return;
        recipient("cut",0,0,0,true);
        recipient("a1",0,-1);
        recipient("a3",0,1);
        recipient("b2",0,0,-1);
        recipient("b4",0,0,1);
        recipient("swap_lags",0,1,-1);
    }
};
}
int main() {
    Study s{};
    if (!(std::cin >> s.seed >> s.host >> s.a >> s.b >> s.mu >> s.profile >> s.extended)) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
