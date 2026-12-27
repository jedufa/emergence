// Keep all agents, relationships, ground conditions and counters across a change.
#include "acquisition.hpp"

namespace {
struct Scenario {
    const char* name;
    int first[4];
    int last;
    int minimum;
    Change op=normal;
};
constexpr Scenario conditions[]={
    {"hold",    {224,224,224,224},224,31},
    {"price",   {224,224,224,224},224,60},
    {"risk",    {384,384,384,384},384,31},
    {"risk_off",{384,384,384,384},384,31,duplicate},
    {"both",    {384,384,384,384},384,60},
    {"both_off",{384,384,384,384},384,60,duplicate},
    {"step",    {224,224,384,384},384,60},
    {"ramp",    {244,284,324,364},384,60},
    {"ramp_off",{244,284,324,364},384,60,duplicate},
};
}
int main() {
    unsigned seed,training;
    if (!(std::cin>>seed>>training) || training!=28800) return 2;
    auto src=std::make_unique<State>(seed,Env{1,1,1,96});
    Run r(cfg);
    const WorldRisk landscape(seed,8);
    auto print=[&](State& z,Run& run,const std::string& stage) {
        report(seed,training,stage,z,run);
    };
    for (int k=1;k<=12;++k) {
        r.play(*src,landscape,2400,224,8,31);
        print(*src,r,"source"+std::to_string(k));
    }
    for (const auto& arm:conditions) {
        auto z=std::make_unique<State>(*src);
        Run a(cfg);
        for (int k=0;k<8;++k) {
            const int risk=k<4 ? arm.first[k] : arm.last;
            if (z->live()) assert(z->w.header()[kNextAbsoluteTick]==training+1800u*k);
            a.play(*z,landscape,1800,risk,8,arm.minimum,arm.op);
            print(*z,a,std::string(arm.name)+std::to_string(k+1));
        }
    }
    return std::cout.flush() ? 0 : 1;
}
