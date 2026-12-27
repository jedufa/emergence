// Mechanical checks on one development source. No prospective keys here.
#define FOUNDING_TEST
#include "founding.cpp"
namespace {
constexpr unsigned seed=1050000013;
constexpr auto mask=laws | std::uint64_t(kSymmetricJungle);
static_assert(!(mask & kRandomTies));

void initial_policy() {
    auto z=std::make_unique<State>(seed,Env{1,1,1,96});
    auto initial=std::make_unique<State>(*z);
    configure(*z,Setting{31,32,false,false,32,{}});
    assert(std::memcmp(initial->w.row,z->w.row,kStateBytes)==0);
    for (int cutoff : {32,56,64,72}) {
        *z=*initial;
        configure(*z,Setting{60,cutoff,true,false,32,{}});
        auto& w=z->w;
        auto* e=field<std::int16_t>(w.row,kEnergyOffset);
        const auto key=rng_tick_key(w.header(),0);
        for (int j=0;j<kInitialPopulation;++j) {
            assert(e[j]==30);
            for (int k=0;k<loci;++k) assert(z->agents[j].g.get(k)==0);
            for (int balance : {1,30,31,32,34,56,59,60,63,64,72,160,300}) {
                e[j]=std::int16_t(balance);
                assert(controller_action(w.row,j,mask,key)==(balance<cutoff ? 5 : 0));
            }
        }
        // Check a conservative upper bound with arbitrary signed uptake,
        // including empty gathers, under the unmutated four-unit harvester.
        for (int balance=1;balance<=cutoff+2;++balance) {
            e[0]=balance;
            const int action=controller_action(w.row,0,mask,key);
            assert(balance+(action==5 ? 3 : 0)<=cutoff+2);
        }
    }
}

void payments_and_reset(bool low) {
    auto z=std::make_unique<State>(seed,Env{1,1,1,96});
    configure(*z,Setting{60,32,low,true,32,{}});
    Rig r{};
    for (int step=0;step<2;++step) {
        payments.begin(*z,60);
        r.play(*z,WorldRisk(seed,8),2400,224,0,own,true,0,false,4,60,
               Economy{30,true,15},centered_pair);
        assert(!z->live() && z->m.breeders==0 && !payments.f1reached);
        if (!low && step==0) {
            assert(payments.f1>0 && payments.f1max==34 && payments.f0first>0);
            assert(z->m.births==payments.f1);
        } else {
            assert(payments.f0first==0 && z->m.births==0);
        }
    }
}
}
int main() {
    initial_policy();
    payments_and_reset(false);
    payments_and_reset(true);
}
