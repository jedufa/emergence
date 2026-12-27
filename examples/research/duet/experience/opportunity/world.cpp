#include "../dormant/graph.hpp"
#include "../random_pair/setup.hpp"
using namespace draw;
using std::string;

namespace {
struct Cost : dormant::Connected {
    bool by_path;
    explicit Cost(bool partial):Connected(partial ? 128 : 0),by_path(partial) {}
    void birth(Arena& w,int j,const LifecycleEventRow& e,uint2 key) {
        Connected::birth(w,j,e,key);
        mask_time(w,j);
    }
    void charge(Arena& w,uint2 key,int* scores) {
        if (by_path) Connected::charge(w,key,scores);
        else Bill::charge(w,key,scores);
    }
};
}

int main() {
    unsigned seed;
    string name;
    if (!(std::cin>>seed>>name) || (name!="free" && name!="connected")) return 2;
    auto z=create(seed,bare,true,false,Rule{0,6,24,24,8,false,false,0});
    seed_policy(*z,seed,Model::all,false,1);
    const Habitat env(seed,interleaved,2,limit,60);
    Cost price(name=="connected");
    for (int i=1;i<=24;++i) record_window(seed,name,*z,price,env,"source",i);
    for (string arm:{name,string("delayed")}) {
        if (arm=="delayed" && name!="free") continue;
        for (string phase:{"short","hard"}) {
            auto w=std::make_unique<Arena>(*z);
            auto b=price;
            if (arm=="delayed") b.denom=128;
            for (int i=1;i<=4;++i) record_window(seed,arm,*w,b,env,phase,i);
        }
    }
    return std::cout.flush() ? 0 : 1;
}
