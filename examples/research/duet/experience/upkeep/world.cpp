// Empty chromosomes. The primary panel charges for all expressed units.
#include "episode.hpp"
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
        record_window(seed,name,w,b,env,phase,part);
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
