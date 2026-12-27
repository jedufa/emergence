// Development inputs only. Test the native policy map without evolving a world.
#include "clock.hpp"
using namespace sparse;

int main() {
    for (int i=0;i<4;++i) {
        const int seed=1050000013+2111*i;
        auto near=create(seed,bare,true,false);
        auto far=create(seed,bare,true,false);
        auto n=scramble(*near,seed,2,0,false,8);
        auto f=scramble(*far,seed,2,0,true,8);
        assert(n.rest_first==f.rest_first && n.food_first==f.food_first);
        if (!i) assert(n.adjacent==5 && f.adjacent==0 && n.rest_first==8 && n.food_first==2);
        auto& a=near->w;
        auto& b=far->w;
        auto* p=field<std::int8_t>(a.row,kPolicyAllelesOffset);
        auto* q=field<std::int8_t>(b.row,kPolicyAllelesOffset);
        for (int j=0;j<kInitialPopulation;++j) {
            assert(a.positions()[j]==b.positions()[j] && a.ids()[j]==b.ids()[j]);
            const int paired=(j&1) ? (j^128) : j;
            for (int copy:{0,1}) {
                for (int l=0;l<kPolicyLoci;++l) {
                    const auto value=p[policy_allele_index(0,l,j)];
                    assert(value==p[policy_allele_index(copy,l,j^1)]);
                    assert(value==q[policy_allele_index(copy,l,paired)]);
                    if (value) assert((l<7 || l/7==14) && abs(value)==8);
                }
                for (int l=0;l<kTraitLoci;++l) {
                    int k=trait_allele_index(copy,l,j);
                    assert(field<std::int16_t>(a.row,kTraitAllelesOffset)[k]==
                           field<std::int16_t>(b.row,kTraitAllelesOffset)[k]);
                }
                for (auto* z:{near.get(),far.get()}) {
                    assert(field<std::int16_t>(z->w.row,kEnergyOffset)[j]==30);
                    assert(z->genes[j].copy[copy].bases==std::vector<Allele>(10,0));
                    assert(z->net[j].depth()==0 && z->record[j].age==0);
                }
            }
        }
        // Verify both orders at a balance well above the minimum, using
        // parity 2/3 to ensure the schedule is independent of the balance.
        auto* e=field<std::int16_t>(a.row,kEnergyOffset);
        for (int t:{0,1}) {
            a.header()[kNextAbsoluteTick]=t+2;
            auto key=rng_tick_key(a.header(),t+2);
            for (int j=0;j<kInitialPopulation;++j) {
                const int before=controller_action(a.row,j,memory::mask,key);
                e[j]=900;
                assert(before==controller_action(a.row,j,memory::mask,key));
                e[j]=30;
            }
        }
    }
}
