// No marginal predictive value of either individual sign at full exposure.
#include "probe.hpp"

namespace {
using namespace duet;
static_assert(n==4);
#ifdef DUET_ACTIVATION
constexpr int profile = DUET_ACTIVATION+1;
#else
constexpr int profile = (loci-intercept);
#endif
struct Origin {
    unsigned seed, host;
    int a, b, mu, arm;
    void emit(State& x, const char* stage, Probe p = {}) const {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ',' << profile
                  << ',' << mu << ',' << arm;
        x.emit(stage);
        for (auto count:p.masks) std::cout << ',' << count;
        std::cout << ',' << p.majority_pairs << '\n';
    }
    void run() const {
        auto z=std::make_unique<State>(seed,Env{1,a,b,96});
        const int schedules[][4][3] = {
            {{256,256,0},{512,512,0},{768,768,0},{1024,1024,0}},
            {{192,192,192},{448,448,448},{704,704,352},{1024,1024,0}},
            {{256,0,256},{640,0,640},{672,448,336},{1024,1024,0}},
        };
        assert(arm>=0 && arm<3);
        const char* label[]={"warm","second","third","hard"};
        for (int k=0;k<4;++k) {
            const auto& c=schedules[arm][k];
            Trial q{4800,c[0],c[1],mu,1};
            q.diagonal=c[2];
            z->reset();
            z->advance(q);
            emit(*z,label[k]);
        }
        auto fresh=transplant(*z,host,entire);
        emit(*fresh,"probe",probe(*fresh));
        emit(*fresh,"cut_probe",probe(*fresh,false));
        auto test = [&](const char* name,bool na=false,bool nb=false,bool cut=false,
                        int da=0,int db=0,int diag=0) {
            auto g=std::make_unique<State>(*fresh);
            Trial q{1800,1024,1024,0,1,na,nb,cut,true,da,db};
            q.diagonal=diag;
            g->advance(q);
            emit(*g,name);
        };
        test("intact");
        test("noise_a",true);
        test("noise_b",false,true);
        test("cut",false,false,true);
        test("a1",false,false,false,-1);
        test("a3",false,false,false,1);
        test("b0",false,false,false,0,-1);
        test("b2",false,false,false,0,1);
        test("only_gg",false,false,false,0,0,1024);
    }
};
}
int main() {
    Origin s{};
    if (!(std::cin>>s.seed>>s.host>>s.a>>s.b>>s.mu>>s.arm)) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
