// Keep every native initialization draw except the overwritten intercept.
#include "../launch/start.hpp"
using namespace launch;
using std::string;

int main() {
    unsigned seed;
    int solo;
    if (!(std::cin>>seed>>solo) || (solo!=0 && solo!=1)) return 2;
    const Habitat env(seed,energy,1,1023,60);
    Test intact;
    intact.inspect=true;
    Test latest;
    latest.keep=1;
    latest.pad=true;
    for (string arm:{"free","recent","one","bare"}) {
        if (solo && arm!="free") break;
        auto z=create(seed,arm=="bare" ? bare : random_weights,false,false);
        if (arm=="one") z->rule.ceiling=1;
        Ancestry a;
        auto measure=[&](Arena& w,Ancestry& hist,string phase,int part,Test test) {
            const bool source=phase=="source";
            const auto start=w.w.header()[kNextAbsoluteTick];
            auto o=play(w,env,source ? 2400 : 3600,source || phase=="mild" ? 144 : 384,
                        true,test,hist);
            assert(start+o.ticks==w.w.header()[kNextAbsoluteTick]);
            assert(!w.live() || start+o.ticks==unsigned(source ? 2400*part : 57600+3600*part));
            assert(hist.born==long(w.w.header()[kBirthCount]));
            assert(arm!="one" || (!o.changes.additions && !o.deep && !o.different));
            std::cout << seed << ',' << arm << ',' << phase << ',' << part
                      << ',' << start << ',' << hist.first_tick << ',' << hist.first_parent_birth
                      << ',' << hist.first_grow << ',' << hist.first_memory << ',' << hist.founder_pairs
                      << ',' << hist.longest;
            o.emit();
        };
        for (int i=1;i<=24;++i)
            measure(*z,a,"source",i,arm=="recent" ? latest : intact);
        if (!solo && arm=="free") {
            for (string name:{"short","mild","target","older"}) {
                auto host=std::make_unique<Arena>(*z);
                auto h=a;
                Test test;
                if (name=="short") test=latest;
                else if (name=="mild") test=intact;
                else {
                    test.replace=name=="older" ? 3 : 2;
                    test.from=test.replace-1;
                }
                for (int i=1;i<=4;++i) measure(*host,h,name,i,test);
            }
        }
        for (int i=1;i<=4;++i)
            measure(*z,a,"hard",i,arm=="recent" ? latest : intact);
    }
    return std::cout.flush() ? 0 : 1;
}
