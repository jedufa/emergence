// Explore changes to the abrupt transition that preceded most losses.
// Never inspect a state to decide what exposure an individual receives.
#include "probe.hpp"

namespace {
using namespace duet;
static_assert(n==4);
struct Origin {
    unsigned seed, host;
    int a, b;
    void emit(State& x, int curve, const char* stage) const {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ',' << curve;
        x.emit(stage);
        std::cout << '\n';
    }
    void start(State& x) const {
        const auto step = [&](int t,int ra,int rb,const char* label) {
            x.reset();
            x.advance({t,ra,rb,2,1});
            emit(x,-1,label);
        };
        step(4800,32,224,"warm");
        step(3600,128,320,"first");
        step(5400,224,416,"add");
        step(5400,368,560,"middle");
    }
    void continue_one(State& shared, int curve, bool extra_tests=false) const {
        auto z=std::make_unique<State>(shared);
        z->reset();
        const auto interval = [&](int t,int ra,int rb,int mu=2) {
            z->advance({t,ra,rb,mu,1});
        };
        if (curve==0) { /* retain the abrupt step */ }
        else if (curve==1) interval(9600,512,512);
        else if (curve==2) interval(9600,592,496);
        else if (curve==3) interval(9600,496,592);
        else if (curve==4) {
            for (int k=0;k<5;++k) interval(1920,440+40*k,552+16*k);
        } else if (curve==5) {
            for (int k=0;k<75;++k) {
                interval(32,896,896);
                interval(96,384,384);
            }
        } else if (curve==6) interval(9600,512,512,8);
        else if (curve==7) interval(9600,512,512,1);
        else if (curve==8) interval(9600,512,512,0);
        else throw std::invalid_argument("invalid schedule");
        emit(*z,curve,"extra");
        z->reset();
        interval(3600,672,672);
        emit(*z,curve,"rise");
        z->reset();
        interval(2400,1024,1024);
        emit(*z,curve,"hard");
        auto fresh = transplant(*z,host,entire);
        for (int i=0;i<3;++i) {
            auto g=std::make_unique<State>(*fresh);
            g->advance({1800,1024,1024,0,1,i==1,i==2,false,true});
            emit(*g,curve,i==0?"intact":i==1?"noise_a":"noise_b");
        }
        if (extra_tests && curve==3) {
            const auto test = [&](const char* name,int da,int db,bool cut=false,int removal=1) {
                auto p=std::make_unique<State>(*fresh);
                p->advance({1800,1024,1024,0,removal,false,false,cut,true,da,db});
                emit(*p,curve,name);
            };
            test("cut",0,0,true);
            test("a1",-1,0);
            test("a3",1,0);
            test("b2",0,-1);
            test("b4",0,1);
            test("swap_lags",1,-1);
            test("ordinary",0,0,false,0);
            test("fourth",0,0,false,4);
        }
    }
};
}
int main(int argc, char**) {
    Origin s{};
    if (!(std::cin >> s.seed >> s.host >> s.a >> s.b)) return 2;
    auto z=std::make_unique<State>(s.seed,Env{3,s.a,s.b,96});
    s.start(*z);
    int curve;
    while (std::cin >> curve) s.continue_one(*z,curve,argc>1);
    return std::cout.flush() ? 0 : 1;
}
