// Empty added genotype and live state at founding. Only a birth can change width.
#include "../launch/start.hpp"
using namespace launch;
using std::string;

namespace {
struct TraceBirth : Ancestry {
    long first_unit{},first_path{},first_needed{},empty_births{};
    int need;
    explicit TraceBirth(int k) : need(k) {}
    void birth(Arena& w,int j,const LifecycleEventRow& e,uint2 key) {
        Ancestry::birth(w,j,e,key);
        const auto tick=w.w.header()[kNextAbsoluteTick];
        const auto& g=w.genes[j];
        const auto& net=w.net[j];
        if (!g.size()) {
            ++empty_births;
            assert(net.h.empty() && g.copy[0].bases.empty() && g.copy[1].bases.empty());
        } else if (!first_unit) {
            first_unit=tick;
            assert(g.size()==1);
            for (const auto& strand:g.copy)
                for (auto v:strand.bases) assert(!v);
        }
        if (!first_needed && g.size()) {
            const int d=net.depth();
            if (!first_path && d) first_path=tick;
            if (d>=need) first_needed=tick;
        }
    }
};
}

int main() {
    unsigned seed;
    string task;
    int solo;
    if (!(std::cin>>seed>>task>>solo) || (solo!=0 && solo!=1) ||
        (task!="blocks" && task!="alternating" && task!="unforced")) return 2;
    const bool random=task=="unforced", odd=task=="alternating";
    const Rule rule{0,6,24,24,8,false,false,0};
    auto z=create(seed,random ? random_weights : forager,!random,!random,rule);
    const Habitat env(seed,odd ? interleaved : energy,odd ? 2 : 1,1023,60);
    TraceBirth trace(odd ? 3 : 2);
    for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
        const auto& g=z->genes[j];
        assert(!g.size() && !z->net[j].size() && z->net[j].h.empty());
        for (const auto& strand:g.copy) assert(strand.bases.empty());
        for (const auto& sizes:g.silent) assert(!sizes[0] && !sizes[1]);
    }
    auto measure=[&](Arena& w,TraceBirth& a,const string& name,int part) {
        const bool source=name=="source";
        Test test;
        if (name=="short") {
            test.keep=a.need-1;
            test.pad=true;
        } else test.inspect=true;
        const auto start=w.w.header()[kNextAbsoluteTick];
        const auto o=play(w,env,source ? 2400 : 3600,source ? 144 : 384,true,test,a);
        assert(start+o.ticks==w.w.header()[kNextAbsoluteTick]);
        assert(!o.active || start+o.ticks==unsigned(source ? 2400*part : 57600+3600*part));
        assert(a.born==long(w.w.header()[kBirthCount]));
        long empty=0,loci_now=0;
        for (int j=0;j<kCapacity;++j) if (w.w.alive(j)) {
            const auto& g=w.genes[j];
            empty+=g.size()==0;
            for (const auto& strand:g.copy) loci_now+=strand.bases.size();
        }
        std::cout << seed << ',' << task << ',' << name << ',' << part << ',' << start
                  << ',' << a.first_unit << ',' << a.first_path << ',' << a.first_needed
                  << ',' << a.born << ',' << a.empty_births << ',' << empty << ',' << loci_now;
        o.emit();
    };
    for (int i=1;i<=24;++i) measure(*z,trace,"source",i);
    if (!solo) {
        auto other=std::make_unique<Arena>(*z);
        auto h=trace;
        for (int i=1;i<=4;++i) measure(*other,h,"short",i);
    }
    for (int i=1;i<=4;++i) measure(*z,trace,"hard",i);
    return std::cout.flush() ? 0 : 1;
}
