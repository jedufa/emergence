#include "episode.hpp"
#include <sstream>
using namespace upkeep;

int main() {
    const unsigned seed=1050000013;
    auto z=create(seed,forager,true,true,Rule{0,6,24,24,8,false,false,0});
    auto* row=z->w.row;
    auto* e=field<std::int16_t>(row,kEnergyOffset);
    std::mt19937 rng(7312);
    auto* policy=field<std::int32_t>(row,kExpressedPolicyOffset);
    const uint2 key{35,91};
    for (int i=0;i<10000;++i) {
        for (int k=0;k<kActions;++k) for (int g=0;g<4;++g)
            policy[expressed_policy_index(k,g,0)]=std::int32_t(rng());
        int scores[kActions];
        for (int& v:scores) v=int(rng()%801)-400;
        const int start=i<2000 ? i+1 : 1+int(rng()%32767);
        e[0]=start;
        int choice=controller_action(row,0,memory::mask,key,0,scores);
        debit(row,0,scores);
        assert(e[0]==start-1 && choice==controller_action(row,0,memory::mask,key,0,scores));
    }
    z=create(seed,forager,true,true,Rule{0,6,24,24,8,false,false,0});
    for (int j=0;j<kInitialPopulation;++j) {
        z->genes[j].reset(j%7);
        z->net[j].express(z->genes[j],false);
    }
    auto y=std::make_unique<Arena>(*z);
    Bill own{32,false},pool{32,true};
    int a[kCapacity*kActions]{},b[kCapacity*kActions]{};
    for (unsigned i=1;i<=2000;++i) {
        int count=0;
        for (int j=0;j<kInitialPopulation;++j) {
            field<std::int16_t>(z->w.row,kEnergyOffset)[j]=40;
            field<std::int16_t>(y->w.row,kEnergyOffset)[j]=40;
        }
        const uint2 k{i,12345};
        own.charge(*z,k,a);
        pool.charge(*y,k,b);
        for (int j=0;j<kInitialPopulation;++j) {
            assert(!own.fee[j] || j%7!=0);
            count+=int(own.fee[j])-int(pool.fee[j]);
            assert(field<std::int16_t>(z->w.row,kEnergyOffset)[j]==40-own.fee[j]);
            assert(field<std::int16_t>(y->w.row,kEnergyOffset)[j]==40-pool.fee[j]);
        }
        assert(!count);
    }
    assert(own.q.paid==pool.q.paid && own.q.paid>0 && !own.q.empty_payers && pool.q.empty_payers>0);
    // Compare the old no-fee implementation on a development history.
    z=create(seed,forager,true,true,Rule{0,6,24,24,8,false,false,0});
    y=std::make_unique<Arena>(*z);
    const Habitat env(seed,interleaved,2,limit,60);
    Test test;
    test.inspect=true;
    Bill free{0,false};
    std::ostringstream s1,s2;
    auto* orig=std::cout.rdbuf(s1.rdbuf());
    play(*z,env,2400,144,true,test,free).emit();
    std::cout.rdbuf(s2.rdbuf());
    run(*y,env,2400,144,true,test).emit();
    std::cout.rdbuf(orig);
    assert(s1.str()==s2.str() && !std::memcmp(z->w.row,y->w.row,kStateBytes));
}
