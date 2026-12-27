#include "graph.hpp"
using namespace dormant;

int main() {
    unsigned seed;
    int price;
    if (!(std::cin>>seed>>price) || (price!=128 && price!=32)) return 2;
    const auto name="connected"+std::to_string(price);
    auto z=create(seed,forager,true,true,Rule{0,6,24,24,8,false,false,0});
    const Habitat env(seed,interleaved,2,limit,60);
    Connected account(price);
    auto step=[&](Arena& w,Connected& b,const std::string& phase,int part) {
        record_window(seed,name,w,b,env,phase,part);
        b.report(w);
    };
    for (int i=1;i<=24;++i) step(*z,account,"source",i);
    for (auto phase:{"short","zero","third"}) {
        auto w=std::make_unique<Arena>(*z);
        auto b=account;
        for (int i=1;i<=4;++i) step(*w,b,phase,i);
    }
    for (int i=1;i<=4;++i) step(*z,account,"hard",i);
    return std::cerr.flush() && std::cout.flush() ? 0 : 1;
}
