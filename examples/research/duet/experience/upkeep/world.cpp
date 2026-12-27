// Empty chromosomes. The primary panel charges for all expressed units.
#include "price.hpp"
using namespace upkeep;
using std::string;

int main() {
    unsigned seed;
    string name;
    int solo;
    if (!(std::cin>>seed>>name>>solo) || (solo!=0 && solo!=1)) return 2;
    if (name!="free" && name!="own128" && name!="pool128" && name!="own32" && name!="pool32") return 2;
    const bool own=name.starts_with("own");
    Bill bill{name=="free" ? 0 : (name.ends_with("128") ? 128 : 32),name.starts_with("pool")};
    const Rule rule{0,6,24,24,8,false,false,0};
    auto z=create(seed,forager,true,true,rule);
    const Habitat env(seed,interleaved,2,limit,60);
    auto step=[&](Arena& w,Bill& b,string phase,int part) {
        b.q={};
        const auto start=w.w.header()[kNextAbsoluteTick];
        bool mild=phase=="source";
        Test test;
        if (phase=="short" || phase=="zero") {
            test.keep=2;
            test.pad=phase=="short";
        } else if (phase=="third") {
            test.replace=3;
            test.from=2;
        } else test.inspect=true;
        const auto c=play(w,env,mild ? 2400 : 3600,mild ? 144 : 384,true,test,b);
        for (int j=0;j<kCapacity;++j) if (w.w.alive(j)) {
            b.q.zero_width+=w.net[j].size()==0;
            b.q.at_cap+=w.net[j].size()==6;
        }
        assert(c.checks==b.q.audited && start+c.ticks==w.w.header()[kNextAbsoluteTick]);
        std::cout << seed << ',' << name << ',' << phase << ',' << part << ',' << start
                  << ',' << b.first_unit << ',' << b.first_deep;
        b.q.emit();
        c.emit();
    };
    for (int part=1;part<=24;++part) step(*z,bill,"source",part);
    if (!solo) for (string phase:{"short","zero","third"}) {
        if (phase!="short" && !own) continue;
        auto w=std::make_unique<Arena>(*z);
        auto b=bill;
        for (int part=1;part<=4;++part) step(*w,b,phase,part);
    }
    for (int part=1;part<=4;++part) step(*z,bill,"hard",part);
    return std::cout.flush() ? 0 : 1;
}
