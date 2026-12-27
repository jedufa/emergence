#include "../upkeep/episode.hpp"
using namespace upkeep;
using std::string;

int main() {
    unsigned seed;
    string name;
    if (!(std::cin>>seed>>name) || (name!="own128" && name!="pool128")) return 2;
    Bill bill{128,name=="pool128"};
    auto z=create(seed,forager,true,true,Rule{0,6,24,24,8,false,false,0});
    const Habitat env(seed,interleaved,2,limit,60);
    for (int i=1;i<=24;++i) record_window(seed,name,*z,bill,env,"source",i);
    bill.pool=false;
    for (string phase:{"short","third"}) {
        auto w=std::make_unique<Arena>(*z);
        auto b=bill;
        for (int i=1;i<=4;++i) record_window(seed,name,*w,b,env,phase,i);
    }
    for (int i=1;i<=16;++i) record_window(seed,name,*z,bill,env,"hard",i);
    return std::cout.flush() ? 0 : 1;
}
