#include "../upkeep/episode.hpp"
using namespace upkeep;

// Eligibility changes before the shock. Both parents still contribute 15.
int main() {
    unsigned seed;
    int threshold;
    if (!(std::cin>>seed>>threshold) || (threshold!=40 && threshold!=60 && threshold!=90)) return 2;
    const auto arm=std::to_string(threshold);
    const Rule rule{0,6,24,24,8,false,false,0};
    auto z=create(seed,forager,true,true,rule);
    Bill bill{0,false};
    const Habitat mild(seed,interleaved,2,limit,threshold);
    const Habitat hard(seed,interleaved,2,limit,60);
    for (int i=1;i<=24;++i) record_window(seed,arm,*z,bill,mild,"source",i);
    auto w=std::make_unique<Arena>(*z);
    auto b=bill;
    for (int i=1;i<=4;++i) record_window(seed,arm,*w,b,hard,"short",i);
    for (int i=1;i<=4;++i) record_window(seed,arm,*z,bill,hard,"hard",i);
    return std::cout.flush() ? 0 : 1;
}
