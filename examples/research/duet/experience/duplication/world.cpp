#define main original_opening_main
#include "../opening/world.cpp"
#undef main
#define main original_boundary_main
#include "../bias/replay.cpp"
#undef main
#include <bitset>

namespace {
#include "spare.hpp"
void snapshot(const Arena& z,const std::string& path) {
    auto* out=std::fopen(path.c_str(),"wbx");
    assert(out);
    boundary(z,out,out);
    if (std::fclose(out)) std::abort();
}
void trial(const Arena& source,const Spare& parent,const Habitat& env,
           int branch,const std::string& path,long marks) {
    auto z=std::make_unique<Arena>(source);
    auto w=std::make_unique<Spare>(parent);
    w->pool=false;
    w->frozen=true;
    w->q={};
    Test test;
    if (branch==1) { test.replace=3; test.from=2; }
    if (branch==2) {
        const auto removed=w->remove(*z);
        assert(removed==marks);
    }
    const auto mutation=z->w.header()[kMutationCount];
    const auto c=play(*z,env,14400,384,false,test,*w);
    assert(z->w.header()[kMutationCount]==mutation && !c.changes.point_changes &&
           !c.changes.up_attempts && !c.changes.down_attempts && c.births==w->audited_births);
    std::cout<<','<<c.active<<','<<c.ticks<<','<<c.decisions<<','<<c.births<<','
             <<w->q.paid<<','<<c.altered;
    snapshot(*z,path+"."+std::to_string(branch));
}
}

int main(int argc,char** argv) {
    unsigned seed;
    int mode;
    if (argc!=2 || !(std::cin>>seed>>mode) || mode<0 || mode>2) return 2;
    gate::duration=2400;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    initialize(*z,seed,true);
    const Habitat env(seed,interleaved,2,limit,60);
    Spare w(argv[1]);
    w.pool=true;
    w.mode=mode;
    Test test;
    test.inspect=true;
    long born=0,ticks=0,decisions=0,paid=0,growths=0,probes=0,changes=0;
    ReadingCounts c;
    std::cout<<seed<<','<<mode;
    for (int i=1;i<=24;++i) {
        w.q={};
        c=play(*z,env,2400,144,true,test,w);
        assert(c.checks==w.q.audited && w.closed);
        born+=c.births; ticks+=c.ticks; decisions+=c.decisions; paid+=w.q.paid;
        growths+=c.changes.additions;
        if (i==1 || i==2) std::cout<<','<<c.active;
        if (i>=22) { probes+=c.probes; changes+=c.different; }
    }
    assert(w.donated==w.inherited+w.lost && born==long(z->w.header()[kBirthCount]));
    long carriers=0,marks=0;
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        carriers+=w.family[j].any();
        for (const auto& m:w.family[j].side) marks+=m.count();
    }
    for (long a:{ticks,decisions,born,paid,growths,w.eligible,w.populated,w.placed,
                w.inherited,w.lost,w.twin_checks,w.first_mark,w.first_inherited,w.first_open,
                c.active,c.power,c.deep,probes,changes,carriers,marks})
        std::cout<<','<<a;
    const std::string base=argv[1];
    snapshot(*z,base+".entry");
    for (int b=0;b<=2;++b) trial(*z,w,env,b,base,marks);
    std::cout<<'\n';
    return std::cout.flush() ? 0 : 1;
}
