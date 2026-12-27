// Independent audit on development data only. Change one action in a
// complete one-tick W32 replay, without using the observed intake to predict it.
#include "experiment.hpp"
int main() {
    using namespace internal;
    constexpr unsigned seed=1050000013u;
    auto z=std::make_unique<State>(seed,Env{1,1,1,96});
    WorldRisk env(seed,8);
    Experiment r{{8,32},true};
    int checked=0;
    for (int stage=0;stage<4;++stage) {
        r.run(*z,env,600,224,31,8,intact,false);
        for (int j=0;j<kCapacity;++j) if (z->w.alive(j)) {
            auto w=std::make_unique<World>(z->w);
            const auto tick=w->header()[kNextAbsoluteTick];
            const auto key=rng_tick_key(w->header(),tick);
            int score[kCapacity*kActions]{},intake[kCapacity],actions[kCapacity];
            std::uint8_t spoiled[kSites]{};
            for (int i=0;i<kCapacity;++i) if (w->alive(i)) {
                const auto& a=z->agents[i];
                a.g.scores(a.h,96,score+i*kActions);
                spoiled[w->positions()[i]]=env.bad(w->positions()[i],tick,224);
            }
            ecology::diffuse(field<std::uint16_t>(w->row,kWasteOffset),4);
            score[j*kActions+5]+=1000000;  // Force just this individual to gather.
            const auto mask=laws | kSymmetricJungle;
            alignas(64) std::uint8_t shadow[kStateBytes];
            std::memcpy(shadow,w->row,kStateBytes);
            const int site=w->positions()[j];
            (void)update_site(shadow,site,tick,key,mask,nullptr,false);
            const int expected=offer(shadow,j,spoiled[site]);
            advance_reference_kernel(w->row,kStateBytes,w->scratch,sizeof(w->scratch),
                w->events,kEventRowsPerTick,&w->count,1,mask,31,nullptr,spoiled,actions,score,intake);
            assert(!w->header()[kStatus] && w->header()[kNextAbsoluteTick]==tick+1);
            assert(actions[j]==5 && intake[j]==expected);
            ++checked;
        }
    }
    assert(checked==1558);
    std::cout << checked << '\n';
}
