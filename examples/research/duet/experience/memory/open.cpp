// Compare flexible and ordered two-unit controllers under matched source and host keys.
#include "cell.hpp"

namespace {
using namespace memory;
struct Series {
    unsigned seed,host;
    int model;
    void print(const std::string& stage,State& z,Run& run) const {
        long self=0,cycle=0,short_path=0,simple=0;
        const auto& net=run.net;
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& g=z.agents[j].g;
            if (model>=6) {
                for (int i=0;i<n;++i) if (g.get(i) && g.get(i)==-g.get(i+n)) {
                    ++short_path;
                    break;
                }
                continue;
            }
            bool loop=net.incoming(g,0,0) || net.incoming(g,1,1);
            bool both=net.incoming(g,0,1) && net.incoming(g,1,0);
            self+=loop;
            cycle+=loop || both;
            if (!net.bias) {
                const auto ch=differences(net,g);
                short_path+=ch[0] || ch[1];
                simple+=(ch[0] || ch[1]) && !(loop || both);
            }
        }
        std::cout << seed << ',' << host << ',' << n << ',' << model << ',' << stage
                  << ',' << self << ',' << cycle << ',' << short_path << ',' << simple;
        run.q.emit(z,true);
    }
    void run() const {
        assert(model>=0 && model<=7 && n==(model==7 ? 3 : 2));
        const int center=(model==1 || model==5) ? 0 : 32;
        // 0 dense, 1 raw, 2 integer, 3 ordered, 4 bias, 5 ordered raw,
        // 6/7 paired benchmark with two or three units.
        Config cfg{1023,center,int(model==4),1,1,n,
                   (model==3 || model==5) ? 7 : 0,int(model!=2),1};
        auto src=std::make_unique<State>(seed,Env{1,1,1,96});
        WorldRisk landscape(seed,8),challenge(host,8);
        Run r(cfg);
        auto play=[&](State& z,Run& runner,WorldRisk& env,int steps,int level,
                      int risk,int mu,Change op,bool audit) {
            if (model<6) {
                runner.play(z,env,steps,risk,mu,level,op,audit);
            } else {
                assert(op==normal || op==duplicate);
                Rig previous{};
                previous.play(z,env,steps,risk,mu,op==normal ? own : last_only,
                              !mu,0,false,4,level,Economy{30,true,15},centered_pair);
                const auto& m=previous.m;
                runner.q=Totals{m.t,m.decisions,m.bad_sites,m.gathers,m.risky_attempts,
                                z.m.good,z.m.bad,m.positive,m.negative,z.m.breeders};
            }
        };
        for (int k=1;k<=6;++k) {
            play(*src,r,landscape,2400,31,224,8,normal,false);
            print(std::to_string(k),*src,r);
        }
        auto garden=transplant(*src,host,entire);
        auto test=[&](std::string name,Change op,int minimum=31,int mu=0,bool audit=false) {
            auto z=std::make_unique<State>(*garden);
            Run a(cfg);
            for (int steps:{1800,5400}) {
                if (src->live()) play(*z,a,challenge,steps,minimum,384,mu,op,audit);
                print(name+(steps==1800 ? "_start" : ""),src->live() ? *z : *src,a);
            }
        };
        test("own",normal,31,0,true);
        test("same",duplicate);
        test("strict",normal,60,0,true);
        test("erased",duplicate,60);
        test("ongoing",normal,60,8);
        test("control",duplicate,60,8);
        if (model==0) {
            test("cut",disconnect,31,0,true);
            test("recent",forget_old);
            test("drop",disable_delta);
            test("keep",preserve_delta);
            test("food",without_food);
            test("other",except_food);
        }
    }
};
}
int main() {
    Series s{};
    if (!(std::cin>>s.seed>>s.host>>s.model) || s.seed==s.host) return 2;
    s.run();
    return std::cout.flush() ? 0 : 1;
}
