#include "../upkeep/episode.hpp"
using namespace upkeep;
using std::string;

int main() {
    unsigned seed;
    string name;
    if (!(std::cin>>seed>>name) || (name!="free" && name!="own128" && name!="pool128")) return 2;
    const bool own=name=="own128";
    Bill bill{name=="free" ? 0 : 128,name=="pool128"};
    auto z=create(seed,forager,true,true,Rule{0,6,24,24,8,false,false,0});
    const Habitat env(seed,interleaved,2,limit,60);
    for (int i=1;i<=24;++i) record_window(seed,name,*z,bill,env,"source",i);
    // Short always restricts the switched future. At 72,000 the owner
    // arm keeps paying for a further 43,200 ticks even if it dies early.
    for (string phase:{"short","switch","hard"}) {
        auto w=std::make_unique<Arena>(*z);
        auto b=bill;
        if (phase!="hard") {
            b.denom=128;
            b.pool=own;
        }
        const int stop=b.pool || !b.denom || phase=="short" ? 4 : 16;
        for (int i=1;i<=stop;++i) record_window(seed,name,*w,b,env,phase,i);
    }
    return std::cout.flush() ? 0 : 1;
}
