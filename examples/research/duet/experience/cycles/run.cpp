// One founder draw. Re-key only the exogenous hazard stream at boundaries.
#include "../aperiodic/garden.hpp"
#include "../aperiodic/matched.hpp"

namespace {
struct Local : Habitat {
    mutable Site sites[kSites]{};
    Timing timing;
    unsigned phase;
    Local(unsigned s,char mode,unsigned period)
        : Habitat(s,energy,2,1023,60),timing(mode=='1' ? Timing::one : Timing::two),phase(period) {}
    bool spoiled(int site,std::uint64_t t,int risk) const {
        assert(t>=57600u*phase && t<57600u*(phase+1));
        return sites[site].threshold(seed,site,t-57600u*phase,timing,0x71d2e8u+phase)<unsigned(risk);
    }
};
}

int main() {
    unsigned seed;
    string route;
    if (!(std::cin>>seed>>route) || (route!="121" && route!="212")) return 2;
    Birth trace(false);
    auto z=founders(seed,trace);
    Test test;
    test.inspect=true;
    for (unsigned phase=0;phase<3;++phase) {
        Local env(seed,route[phase],phase);
        for (int part=1;part<=24;++part) {
            const auto start=z->w.header()[kNextAbsoluteTick];
            const auto r=play(*z,env,2400,144,true,test,trace);
            assert(start+r.ticks==z->w.header()[kNextAbsoluteTick]);
            assert(!r.active || start+r.ticks==phase*57600u+part*2400u);
            assert(trace.born==long(z->w.header()[kBirthCount]));
            trace.audit(*z);
            std::cout<<seed<<','<<route<<','<<(phase+1)<<','<<part<<','<<start;
            matched(*z,true,part);
            r.emit();
        }
        garden(*z,seed,route+"_"+std::to_string(phase+1),std::cerr);
    }
    return std::cout.flush() && std::cerr.flush() ? 0 : 1;
}
