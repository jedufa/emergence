// Selected by the first successful single-child replay, increasing origin order.
#include "../empty/trace.hpp"
using namespace launch;

namespace {
constexpr unsigned selected=3301343652u;
constexpr std::uint64_t focus=257;

struct Witness : TraceBirth {
    Arena& z;
    int j=-1,site{},energy{},action{},unchanged{};
    std::uint64_t newborn{};
    explicit Witness(Arena& z): TraceBirth(2),z(z) {}

    int constant(int slot) {
        auto& w=z.w;
        if (w.ids()[slot]!=focus) return 32;
        // Transport has already taken place. Rebuild the remaining site update.
        j=slot;
        const auto tick=w.header()[kNextAbsoluteTick];
        const auto key=rng_tick_key(w.header(),tick);
        alignas(64) std::uint8_t row[kStateBytes];
        std::memcpy(row,w.row,kStateBytes);
        for (int i=0;i<kSites;++i) (void)update_site(row,i,tick,key,memory::mask,nullptr,false);
        assert(!z.net[j].size());
        int adjust[kActions]{};
        adjust_constant(row,j,1,adjust);
        action=controller_action(row,j,memory::mask,key,0,adjust);
        unchanged=controller_action(row,j,memory::mask,key);
        energy=field<std::int16_t>(row,kEnergyOffset)[j];
        site=w.positions()[j];
        return 1;
    }
    void birth(Arena& w,int slot,const LifecycleEventRow& e,uint2 key) {
        TraceBirth::birth(w,slot,e,key);
        if (e.agent_id==focus) {
            assert(e.parent_a_id==3 && e.parent_b_id==4);
            const auto* genes=field<std::int8_t>(w.w.row,kPolicyAllelesOffset);
            for (int a:{0,1}) assert(genes[policy_allele_index(a,0,slot)]==100);
        }
        if (e.parent_a_id==focus || e.parent_b_id==focus) {
            assert(!newborn && action==0 && energy>=60);
            newborn=e.agent_id;
        }
    }
    void after(Arena&,std::uint64_t tick) {
        if (j<0) return;
        auto& w=z.w;
        if (w.alive(j) && w.ids()[j]==focus) {
            const auto& h=z.record[j];
            const int amount=h.amounts[(h.age-1)%2];
            const int ending=h.back(1);
            if (amount) assert(action==5 && ending==energy+amount-1);
            if (action==0) assert(ending==energy-(newborn ? 15 : 0));
            std::cout << tick+1 << ',' << site << ',' << energy << ',' << action << ','
                      << unchanged << ',' << amount << ',' << ending << ',' << newborn << '\n';
        }
        j=-1;
        newborn=0;
    }
};
}

int main() {
    auto z=create(selected,bare,false,false,Rule{0,6,24,24,8,false,false,0});
    Witness check(*z);
    std::cout << "step,site,before,action,at_32,intake,after,child\n";
    const auto c=play(*z,Habitat(selected,energy,1,1023,60),2400,144,true,Test{},check);
    assert(c.births==8 && c.breeders==1 && !c.active && c.ticks==508);
    assert(check.first_parent_birth==73 && check.longest==2);
    return std::cout.flush() ? 0 : 1;
}
