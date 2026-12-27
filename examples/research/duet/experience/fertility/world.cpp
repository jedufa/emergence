#include "../upkeep/episode.hpp"
using namespace upkeep;

// Eligibility changes before the shock. Both parents still contribute 15.
int main() {
    unsigned seed;
    int threshold;
    if (!(std::cin>>seed>>threshold) || (threshold!=40 && threshold!=60 && threshold!=65 && threshold!=66 && threshold!=90)) return 2;
    const auto arm=std::to_string(threshold);
    const Rule rule{0,6,24,24,8,false,false,0};
    auto z=create(seed,forager,true,true,rule);
    // Check on a copy before opening any opportunity to mutate.
    static_assert((memory::mask & kRandomTies)==0);
    alignas(64) std::uint8_t row[kStateBytes];
    std::memcpy(row,z->w.row,kStateBytes);
    auto key=rng_tick_key(z->w.header(),0);
    for (int j=0;j<kInitialPopulation;++j) {
        assert(!z->net[j].size());
        assert(field<std::int16_t>(row,kExpressedTraitOffset)[expressed_trait_index(2,j)]==0);
        const auto* policy=field<std::int32_t>(row,kExpressedPolicyOffset);
        for (int action=0;action<kActions;++action) {
            for (int f=0;f<16;++f) {
                unsigned v=policy[expressed_policy_index(action,f/4,j)];
                int expected=action==5 ? (f==0 ? -8 : f==1 ? -32 : 0) : (action && !f ? -32 : 0);
                assert(std::int8_t(v>>(8*(f%4)))==expected);
            }
        }
        for (int e=1;e<=90;++e) {
            field<std::int16_t>(row,kEnergyOffset)[j]=e;
            assert(controller_action(row,j,memory::mask,key,0,nullptr)==(e<64 ? 5 : 0));
        }
    }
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
