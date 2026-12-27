// Compare an extra sink, local transport and native turnover from zero weights.
#include "flux.hpp"

namespace {
using namespace duet;
struct Study {
    unsigned seed, host;
    int a, b;
    void record(State& z, const char* path, const char* stage) const {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ',' << path;
        z.emit(stage);
        long total=0,local=0,empty=0;
        auto* waste=field<std::uint16_t>(z.w.row,kWasteOffset);
        for (int j=0;j<kSites;++j) total+=waste[j];
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            local+=waste[z.w.positions()[j]];
            empty+=field<std::uint16_t>(z.w.row,kResourceOffset)[z.w.positions()[j]]==0;
        }
        std::cout << ',' << total << ',' << local << ',' << empty << '\n';
    }
    static void evolve(State& z, Trial q, int rule) {
        z.reset();
        q.cleanup = rule==1 ? 1 : 0;
        if (rule==0 || rule==1) return z.advance(q);
        const int steps=q.ticks;
        q.ticks=1;
        for (int k=0;k<steps && z.live();++k) {
            ecology::diffuse(field<std::uint16_t>(z.w.row,kWasteOffset),rule);
            z.advance(q);
        }
    }
    void run(const char* path, int rule) const {
        auto z=std::make_unique<State>(seed,Env{1,a,b,96});
        const char* stages[]={"warm","first","add","rise","hard"};
        int stage=0;
        for (auto q : {Trial{3600,256,0,8,0},Trial{2400,640,0,8,0},Trial{3000,576,288,8,0},
                       Trial{3000,704,576,8,0},Trial{2400,1024,1024,8,0}}) {
            evolve(*z,q,rule);
            record(*z,path,stages[stage++]);
        }
        auto fresh=transplant(*z,host,entire);
        const auto test=[&](const char* short_name,const char* name,int env,int mu,
                            int disruption=0,int da=0,int db=0) {
            auto g=std::make_unique<State>(*fresh);
            Trial q{1800,1024,1024,mu,0,disruption==1,disruption==2,disruption==3,mu==0,da,db};
            evolve(*g,q,env);
            record(*g,path,short_name);
            q.ticks=5400;
            evolve(*g,q,env);
            record(*g,path,name);
        };
        test("native_start","native",0,0);
        test("flux_start","flux",4,0);
        test("extra_start","extra",1,0);
        if (rule!=4) return;
        test("low_start","low",4,1);
        test("on_start","on",4,8);
        test("weaker_start","weaker",8,0);
        test("noise_a_start","noise_a",4,0,1);
        test("noise_b_start","noise_b",4,0,2);
        test("cut_start","cut",4,0,3);
        test("a1_start","a1",4,0,0,-1);
        test("a3_start","a3",4,0,0,1);
        test("b0_start","b0",4,0,0,0,-1);
        test("b2_start","b2",4,0,0,0,1);
    }
};
}
int main() {
    Study s{};
    if (!(std::cin>>s.seed>>s.host>>s.a>>s.b)) return 2;
    s.run("ordinary",0);
    s.run("sink",1);
    s.run("transport",4);
    return std::cout.flush() ? 0 : 1;
}
