// Challenge-only scan. Every setting starts from one intact development.
#include "layout.hpp"
#include "observe.hpp"

namespace {
struct Gradient : Census {
    int early{},later{};
    explicit Gradient(const Census& src):Census(src) {
        pool=false;
        frozen=true;
        q={};
    }
    void after(Arena& z,std::uint64_t t) {
        Census::after(z,t);
        if (t+1==blocks*span+512) early=z.live();
        if (t+1==blocks*span+2400) later=z.live();
    }
};

void assess(const Arena& src,const Census& meter,const Layout& env,
            int pressure,int latest,int hazards,const std::string& path) {
    auto z=std::make_unique<Arena>(src);
    auto w=std::make_unique<Gradient>(meter);
    const auto mutation=z->w.header()[kMutationCount],next=z->w.header()[kNextAgentId];
    Test test;
    if (latest) {
        test.keep=1;
        test.replace=test.from=1;
    }
    const auto c=play(*z,env,challenge,pressure,false,test,*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    keep_state(*z,path+std::to_string(pressure)+"-"+std::to_string(latest));
    int retained=0;
    for (int j=0;j<kCapacity;++j) retained+=z->w.alive(j) && z->w.ids()[j]<next;
    w->collect(c);
    const auto& m=w->m;
    const auto& a=meter.m;
    std::cout<<pressure<<' '<<latest<<' '<<hazards<<' '<<c.ticks<<' '<<c.active<<' '<<c.decisions
             <<' '<<c.births<<' '<<c.risk<<' '<<c.gathers<<' '<<c.earned<<' '<<c.lost<<' '<<w->q.paid
             <<' '<<w->early<<' '<<w->later<<' '<<retained<<' '<<c.altered<<' '<<m.revisits-a.revisits
             <<' '<<m.returns-a.returns<<' '<<m.relocated-a.relocated<<' '<<m.good-a.good
             <<' '<<m.bad-a.bad<<' '<<m.empty-a.empty<<' '<<m.returning_yield-a.returning_yield<<'\n';
}
}
int main(int argc,char** argv) {
    if (argc<5) return 2;
    const auto seed=unsigned(std::stoul(argv[2])),field_key=unsigned(std::stoul(argv[3]));
    const auto root=std::string(argv[1])+"/";
    d4::configure({field_key,true,true,0});
    diagonal::enabled=true;
    gate::duration=span;
    auto model=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*model,seed,true);
    auto meter=std::make_unique<Census>(root+"prefix");
    meter->pool=true;
    meter->mode=1;
    Layout env(seed,true,true);
    Test audit;
    audit.inspect=true;
    for (int i=1;i<=blocks;++i) {
        meter->q={};
        const auto c=play(*model,env,span,144,true,audit,*meter);
        meter->collect(c);
        assert(c.active && c.checks==meter->q.audited && meter->closed);
    }
    keep_state(*model,root+"entry");
    const auto original=gate::stats;
    for (int i=4;i<argc;++i) {
        const int pressure=std::stoi(argv[i]);
        assert(pressure>=144 && pressure<=384 && pressure%48==0);
        int bad=0;
        for (int j=0;j<kSites;++j) bad+=env.spoiled(j,blocks*span,pressure);
        for (int latest:{0,1}) {
            gate::stats=original;
            assess(*model,*meter,env,pressure,latest,bad,root);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
