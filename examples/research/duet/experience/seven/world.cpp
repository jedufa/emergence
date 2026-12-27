// A deliberately delayed positive control for the old six-unit ceiling.
#include "../growth/field.hpp"
using namespace growth;
using std::string;

int main() {
    unsigned seed;
    int cap,solo;
    if (!(std::cin>>seed>>cap>>solo) || (cap!=6 && cap!=12) || (solo!=0 && solo!=1)) return 2;
    const Habitat env(seed,signal,7,1023,60);
    auto z=std::make_unique<Arena>(seed,Rule{1,cap,24,24,8,false,false},60,64);
    auto window=[&](Arena& w,const string& name,int part) {
        Test t;
        if (name=="repeat" || name=="zero") { t.keep=6; t.pad=name=="repeat"; }
        else if (name=="target" || name=="older") {
            t.replace=name=="target" ? 7 : 8;
            t.substitute=true;
        } else t.inspect=true;
        const auto start=w.w.header()[kNextAbsoluteTick];
        const bool source=name=="source";
        auto q=run(w,env,source ? 2400 : 3600,source ? 336 : 768,true,t);
        assert(start+q.ticks==w.w.header()[kNextAbsoluteTick]);
        if (q.active) assert(start+q.ticks==unsigned(source ? 2400*part : 57600+3600*part));
        if (cap==6) assert(!q.deep && !q.different && !q.wide);
        std::cout << seed << ',' << cap << ',' << name << ',' << part << ',' << start;
        q.emit();
    };
    for (int i=1;i<=24;++i) window(*z,"source",i);
    if (!solo && cap==12) for (string name:{"repeat","zero","target","older"}) {
        auto alt=std::make_unique<Arena>(*z);
        for (int i=1;i<=4;++i) window(*alt,name,i);
    }
    for (int i=1;i<=4;++i) window(*z,"hard",i);
    return std::cout.flush() ? 0 : 1;
}
