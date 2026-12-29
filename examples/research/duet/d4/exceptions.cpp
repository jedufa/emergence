#include "observe.hpp"
#define main structure_reference
#include "structure.cpp"
#undef main

namespace {
void measure(const Arena& src,const Census& meter,const Layout& environment,
             int code,const std::string& path) {
    auto z=std::make_unique<Arena>(src);
    auto w=std::make_unique<Census>(meter);
    w->pool=false;
    w->frozen=true;
    w->q={};
    const auto mutation=z->w.header()[kMutationCount];
    auto env=environment;
    if (code>=3) {
        for (int j=0;j<kSites;++j) env.sites[j]=environment.sites[j^16];
    }
    Test test;
    if (code%3==1) {
        test.keep=1;
        test.replace=test.from=1;
    } else if (code%3==2) test.keep=0;
    const auto c=play(*z,env,challenge,384,false,test,*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    keep_state(*z,path+std::to_string(code));
    std::cout<<code<<' '<<c.ticks<<' '<<c.active<<' '<<c.decisions<<' '<<c.births<<' '<<c.risk
             <<' '<<c.gathers<<' '<<c.earned<<' '<<c.lost<<' '<<w->q.paid<<' '<<c.altered<<'\n';
}
}

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const int arm=std::stoi(argv[4]);
    assert(arm>=1 && arm<4);
    const auto path=std::string(argv[1])+"/";
    d4::configure({field_key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*model,seed,true);
    auto meter=std::make_unique<Census>(path+"prefix");
    meter->pool=true;
    meter->mode=1;
    Layout env(seed,arm&1,arm&2);
    Test audit;
    audit.inspect=true;
    for (int i=1;i<=blocks;++i) {
        meter->q={};
        const auto c=play(*model,env,span,144,true,audit,*meter);
        meter->collect(c);
        assert(c.active && c.checks==meter->q.audited && meter->closed);
    }
    keep_state(*model,path+"entry");
    const auto original=gate::stats;
    for (int code=0;code<6;++code) {
        gate::stats=original;
        measure(*model,*meter,env,code,path);
    }
    return std::cout.flush() ? 0 : 1;
}
