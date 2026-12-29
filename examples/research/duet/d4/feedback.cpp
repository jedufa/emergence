#include "observe.hpp"
#define main structure_reference
#include "structure.cpp"
#undef main

#include "readout.hpp"

namespace {
void run_trial(const Arena& src,const Census& meter,const Layout& environment,
               int shift,int code,const std::string& path) {
    auto z=std::make_unique<Arena>(src);
    auto w=std::make_unique<Rescore>(meter,code);
    const auto mutation=z->w.header()[kMutationCount];
    auto env=environment;
    if (shift) for (int j=0;j<kSites;++j) env.sites[j]=environment.sites[j^16];
    const auto c=play(*z,env,challenge,384,false,Test{},*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    keep_state(*z,path+std::to_string(shift)+"-"+std::to_string(code));
    std::cout<<shift<<' '<<code<<' '<<c.ticks<<' '<<c.active<<' '<<c.decisions<<' '<<c.births<<' '<<c.risk
             <<' '<<c.gathers<<' '<<c.earned<<' '<<c.lost<<' '<<w->q.paid<<' '<<w->probes<<' '<<w->altered
             <<' '<<w->first<<' '<<w->uid<<' '<<w->before<<' '<<w->after_action<<' '<<w->amount<<'\n';
}
}

int main(int argc,char** argv) {
    if (argc!=5) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const int arm=std::stoi(argv[4]);
    assert(arm==3);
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
    for (int shift:{0,1}) for (int code=0;code<count;++code) {
        gate::stats=original;
        run_trial(*model,*meter,env,shift,code,path);
    }
    return std::cout.flush() ? 0 : 1;
}
