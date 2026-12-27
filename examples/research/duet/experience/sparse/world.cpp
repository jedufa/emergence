// Untargeted random action schedules at founding. See PLAN.md.
#include "clock.hpp"
using namespace sparse;
using std::string;

int main() {
    unsigned seed;
    string arm;
    int solo; // 0 all, 1 direct, 2 gradual only
    if (!(std::cin>>seed>>arm>>solo) || (solo<0 || solo>2 || (solo==2 && arm!="near")) ||
        (arm!="near" && arm!="far" && arm!="recent")) return 2;
    auto z=create(seed,bare,true,false);
    const auto f=scramble(*z,seed,2,0,arm=="far",8);
    Ancestry a;
    const Habitat env(seed,energy,1,1023,60);
    Test intact;
    intact.inspect=true;
    Test recent;
    recent.keep=1;
    recent.pad=true;
    auto measure=[&](Arena& w,Ancestry& hist,string phase,int part,Test test) {
        const bool step=phase=="flat" || phase=="rise";
        const bool late=phase=="peak" || phase=="blind" || phase=="later";
        const int offset=phase=="source" ? 0 : (late ? 72000 : 57600);
        const int length=(step || phase=="source") ? 2400 : 3600;
        const int risk=phase=="rise" ? 144+32*part : (step || phase=="source" ? 144 : 384);
        const auto start=w.w.header()[kNextAbsoluteTick];
        auto o=play(w,env,length,risk,true,test,hist);
        const auto end=w.w.header()[kNextAbsoluteTick];
        assert(start+o.ticks==end && hist.born==long(w.w.header()[kBirthCount]));
        assert(!w.live() || end==unsigned(offset+length*part));
        std::cout << seed << ',' << arm << ',' << phase << ',' << part
                  << ',' << f.rest_first << ',' << f.food_first << ',' << f.adjacent
                  << ',' << hist.first_tick << ',' << hist.first_parent_birth
                  << ',' << hist.first_grow << ',' << hist.first_memory << ',' << hist.longest
                  << ',' << start << ',' << risk;
        o.emit();
    };
    for (int i=1;i<=24;++i)
        measure(*z,a,"source",i,arm=="recent" ? recent : intact);
    if (!solo && arm=="near") {
        auto other=std::make_unique<Arena>(*z);
        auto h=a;
        for (int i=1;i<=4;++i) measure(*other,h,"short",i,recent);
        auto delayed=std::make_unique<Arena>(*z);
        auto d=a;
        for (int i=1;i<=6;++i) measure(*delayed,d,"flat",i,intact);
        for (int i=1;i<=4;++i) measure(*delayed,d,"later",i,intact);
    }
    auto gradual=[&](Arena& w,Ancestry& hist) {
        for (int i=1;i<=6;++i) measure(w,hist,"rise",i,intact);
        if (!solo) {
            auto other=std::make_unique<Arena>(w);
            auto h=hist;
            for (int i=1;i<=4;++i) measure(*other,h,"blind",i,recent);
        }
        for (int i=1;i<=4;++i) measure(w,hist,"peak",i,intact);
    };
    if (!solo && arm=="near") {
        auto rise=std::make_unique<Arena>(*z);
        auto r=a;
        gradual(*rise,r);
    }
    if (solo==2) gradual(*z,a);
    else for (int i=1;i<=4;++i) measure(*z,a,"hard",i,arm=="recent" ? recent : intact);
    return std::cout.flush() ? 0 : 1;
}
