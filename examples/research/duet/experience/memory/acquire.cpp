// Frozen two-unit test of an acquired comparison with a single input.
#include "cell.hpp"

namespace {
using namespace memory;
static_assert(n==2);
constexpr Config cfg{1023,0,0,1,1,2,7,1,1};

void report(unsigned seed,unsigned host,const std::string& stage,State& z,Run& run) {
    long connected=0,carry=0,opposing=0,motor=0;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const auto& g=z.agents[j].g;
        const auto delta=differences(cfg,g);
        for (int i=0;i<n;++i) {
            const int link=cfg.incoming(g,i,1-i);
            connected+=link!=0;
            carry+=link && g.get(1-i);
            if (!delta[i]) continue;
            ++opposing;
            bool varied=false;
            for (int k=1;k<kActions;++k) varied|=g.get(out+k*n+i)!=g.get(out+i);
            motor+=varied;
        }
    }
    assert(motor<=opposing && opposing<=carry && carry<=connected && connected<=z.live());
    std::cout << seed << ',' << host << ',' << n << ',' << stage << ',' << connected
              << ',' << carry << ',' << opposing << ',' << motor;
    run.q.emit(z,true);
}
}

int main() {
    unsigned seed,host;
    if (!(std::cin>>seed>>host) || seed==host) return 2;
    auto src=std::make_unique<State>(seed,Env{1,1,1,96});
    Run r(cfg);
    const WorldRisk landscape(seed,8);
    report(seed,host,"initial",*src,r);
    for (int k=1;k<=6;++k) {
        r.play(*src,landscape,2400,224,8,31);
        report(seed,host,std::to_string(k),*src,r);
    }
    // Extinct sources are counted as failures in every arm.
    auto garden=transplant(*src,host,entire);
    const WorldRisk challenge(host,8);
    auto test=[&](std::string name,Change op,int minimum=31,int mu=0,bool audit=false) {
        auto z=std::make_unique<State>(*garden);
        Run a(cfg);
        for (int steps:{1800,5400}) {
            if (src->live()) a.play(*z,challenge,steps,384,mu,minimum,op,audit);
            report(seed,host,name+(steps==1800 ? "_start" : ""),src->live() ? *z : *src,a);
        }
    };
    test("own",normal,31,0,true);
    test("cut",disconnect,31,0,true);
    test("same",duplicate);
    test("drop",disable_delta);
    test("keep",preserve_delta);
    test("food",without_food);
    test("other",except_food);
    test("blank",mute);
    test("strict",normal,60,0,true);
    test("erased",duplicate,60);
    test("ongoing",normal,60,8);
    test("control",duplicate,60,8);
    return std::cout.flush() ? 0 : 1;
}
