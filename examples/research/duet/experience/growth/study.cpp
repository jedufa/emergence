// Compare developmental capacity, evolutionary opportunity and causal use.
#include "field.hpp"
using namespace growth;
using std::string;

namespace {
struct Snap {
    long widths[7]{},depths[7]{},silent[7]{},saturated{};
    Snap(Arena& z) {
        for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
            const auto& g=z.genes[j];
            ++widths[g.size()];
            ++depths[z.net[j].depth()];
            for (const auto& pair:g.silent) ++silent[std::max(pair[0],pair[1])];
            for (int x:z.net[j].h) saturated+=abs(x)==limit;
        }
    }
    void emit() const {
        for (int k=1;k<=6;++k) std::cout << ',' << widths[k];
        for (int k=0;k<=6;++k) std::cout << ',' << depths[k];
        for (int k=1;k<=6;++k) std::cout << ',' << silent[k];
        std::cout << ',' << saturated;
    }
};
}

int main() {
    unsigned seed;
    string task,arm;
    int solo;
    if (!(std::cin>>seed>>task>>arm>>solo)) return 2;
    if ((task!="blocks" && task!="alternating" && task!="cue") ||
        (arm!="grow" && arm!="cap" && arm!="recent") || (solo!=0 && solo!=1)) return 2;
    const auto kind=task=="blocks" ? energy : (task=="cue" ? signal : interleaved);
    const int lag=kind==energy ? 1 : (kind==signal ? 4 : 2);
    const int need=kind==signal ? lag : lag+1;
    const int mild=kind==signal ? 336 : 144, hard=kind==signal ? 768 : 384;
    const int cap=arm=="cap" ? need-1 : 6;
    const Rule rule{1,cap,24,24,8,false,false};
    const Habitat env(seed,kind,lag,1023,60);
    auto z=std::make_unique<Arena>(seed,rule,60,64);
    Test intact;
    intact.inspect=true;
    Test recent;
    recent.keep=need-1;
    recent.pad=true;
    auto window=[&](Arena& w,string phase,int part,Test test) {
        const auto start=w.w.header()[kNextAbsoluteTick];
        const bool source=phase=="source";
        ReadingCounts c=run(w,env,source ? 2400 : 3600,source ? mild : hard,true,test);
        assert(start+c.ticks==w.w.header()[kNextAbsoluteTick]);
        if (c.active)
            assert(start+c.ticks==unsigned(source ? 2400*part : 57600+3600*part));
        if (arm=="cap") assert(!c.deep && !c.different && !c.wide);
        std::cout << seed << ',' << task << ',' << arm << ',' << phase << ',' << part
                  << ',' << start << ',' << cap << ',' << need;
        Snap(w).emit();
        c.emit();
    };
    for (int part=1;part<=24;++part)
        window(*z,"source",part,arm=="recent" ? recent : intact);
    auto challenge=[&](Arena& w,string name,Test test) {
        for (int i=1;i<=4;++i) window(w,name,i,test);
    };
    if (!solo && arm=="grow") {
        for (string name:{"short","target","older"}) {
            Test test;
            if (name=="short") test=recent;
            else {
                test.replace=need+(name=="older");
                test.from=test.replace-1;
                test.substitute=kind==signal;
            }
            auto other=std::make_unique<Arena>(*z);
            challenge(*other,name,test);
        }
    }
    challenge(*z,"hard",arm=="recent" ? recent : intact);
    return std::cout.flush() ? 0 : 1;
}
