// An unbroken second ecology from each living native-row source.
// Every factual path starts at the native initializer, including solo.
#include "../empty/trace.hpp"
using namespace launch;
using std::string;

int main() {
    unsigned seed;
    int constant,solo;
    if (!(std::cin>>seed>>constant>>solo) || (constant!=0 && constant!=1) ||
        (solo!=0 && solo!=1)) return 2;
    auto z=create(seed,bare,false,false,Rule{0,6,24,24,8,false,false,0});
    const Habitat block(seed,energy,1,1023,60), parity(seed,interleaved,2,1023,60);
    TraceBirth trace(2);
    auto play_phase=[&](Arena& w,TraceBirth& a,const string& name,const Habitat& field,bool high) {
        Test t;
        t.constant=constant;
        if (name=="short") { t.keep=2; t.pad=true; }
        else if (name=="target") { t.replace=3; t.from=2; }
        else t.inspect=true;
        for (int i=1;i<=(high ? 4 : 24);++i) {
            const auto start=w.w.header()[kNextAbsoluteTick];
            auto q=play(w,field,high ? 3600 : 2400,high ? 384 : 144,true,t,a);
            assert(start+q.ticks==w.w.header()[kNextAbsoluteTick]);
            assert(a.born==long(w.w.header()[kBirthCount]));
            std::cout << seed << ',' << constant << ',' << name << ',' << i << ',' << start
                      << ',' << a.born << ',' << a.longest;
            q.emit();
        }
    };
    play_phase(*z,trace,"source",block,false);
    if (!solo) {
        auto old=std::make_unique<Arena>(*z);
        auto h=trace;
        play_phase(*old,h,"same",block,false);
        auto keep=std::make_unique<Arena>(*old);
        auto h2=h;
        play_phase(*keep,h2,"same_block",block,true);
        play_phase(*old,h,"same_parity",parity,true);
    }
    play_phase(*z,trace,"switch",parity,false);
    if (!solo) for (string name:{"short","target","switch_block"}) {
        auto alt=std::make_unique<Arena>(*z);
        auto h=trace;
        play_phase(*alt,h,name,name=="switch_block" ? block : parity,true);
    }
    play_phase(*z,trace,"switch_parity",parity,true);
    return std::cout.flush() ? 0 : 1;
}
