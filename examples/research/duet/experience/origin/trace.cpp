#include "ancestry.hpp"
namespace {
using namespace ancestry;

void emit(unsigned seed,unsigned host,const std::string& stage,State& z,const Totals& q) {
    long connected=0,carry=0,opposing=0,motor=0;
    for (int j=0;j<kCapacity;++j) if (z.w.alive(j)) {
        const Features f(z.agents[j].g);
        connected+=f.connected;
        carry+=f.carry;
        opposing+=f.has(0);
        motor+=f.has(1);
    }
    std::cout << "check," << seed << ',' << host << ",2," << stage
              << ',' << connected << ',' << carry << ',' << opposing << ',' << motor;
    q.emit(z,true);
}

// Run::play resets reporting flags each call, leaving working state and
// world dynamics intact. Rebuild the original birth cohorts by identity.
Totals window(State& z,Origin& family,Run& r,const WorldRisk& env,int steps,bool transfer) {
    Totals q{};
    Counts counts{};
    bool born[kCapacity]{},paid[kCapacity]{},gain[kCapacity]{};
    auto* energy=field<std::int16_t>(z.w.row,kEnergyOffset);
    for (int k=0;k<steps && z.live();++k) {
        const auto tick=z.w.header()[kNextAbsoluteTick];
        const auto key=rng_tick_key(z.w.header(),tick);
        std::int16_t old[kCapacity];
        std::memcpy(old,energy,sizeof(old));
        r.play(z,env,1,transfer ? 384 : 224,transfer ? 0 : 8,31,normal,transfer);
        assert(!z.m.breeders && !r.q.first);
        for (auto v:{&Totals::ticks,&Totals::decisions,&Totals::risk,&Totals::gathers,
                    &Totals::risky,&Totals::good,&Totals::bad,&Totals::earned,&Totals::lost,
                    &Totals::checked,&Totals::pairs,&Totals::visible,&Totals::up,&Totals::down,
                    &Totals::both,&Totals::neither,&Totals::steady,&Totals::changed,&Totals::altered,
                    &Totals::matched,&Totals::prefer,&Totals::avoid,&Totals::stable,&Totals::absent,
                    &Totals::coded,&Totals::inexact}) q.*v+=r.q.*v;
        int births=0,mutations=0;
        for (int j=0;j<kCapacity;++j) {
            const auto& e=z.w.events[kCapacity+j];
            if (e.event_kind==2) {
                for (auto uid:{e.parent_a_id,e.parent_b_id}) {
                    const int p=z.by_id.at(uid);
                    if (born[p] && !paid[p]) {
                        assert(gain[p] && energy[p]+15>=31);
                        ++q.first;
                        paid[p]=true;
                    }
                }
                ++births;
                mutations+=family.observe(z,j,e,key,int(tick)+1+(transfer ? donor_ticks : 0));
                born[j]=true;
                gain[j]=paid[j]=false;
            } else if (z.w.alive(j) && energy[j]>old[j]) {
                // In this budget only food can produce a net increase.
                gain[j]=true;
            }
        }
        assert(births==z.m.births && mutations==z.m.mutations && (!transfer || !mutations));
        counts.births+=births;
        counts.mutations+=mutations;
    }
    counts.breeders=q.first;
    z.m=counts;
    return q;
}
}

int main() {
    unsigned seed,host;
    if (!(std::cin>>seed>>host) || seed==host) return 2;
    auto src=std::make_unique<State>(seed,Env{1,1,1,96});
    Run donor(cfg);
    Origin family;
    const WorldRisk landscape(seed,8);
    emit(seed,host,"initial",*src,{});
    for (int i=1;i<=6;++i) {
        auto q=window(*src,family,donor,landscape,2400,false);
        emit(seed,host,std::to_string(i),*src,q);
    }
    write(seed,host,"donor",family,*src);
    auto garden=transplant(*src,host,entire);
    auto& z=src->live() ? *garden : *src;
    if (src->live()) family.transfer(*src,*garden);
    write(seed,host,"founders",family,z);
    Run recipient(cfg);
    const WorldRisk challenge(host,8);
    for (int steps:{1800,5400}) {
        auto q=window(z,family,recipient,challenge,steps,true);
        emit(seed,host,steps==1800 ? "own_start" : "own",z,q);
    }
    write(seed,host,"host",family,z);
    return std::cout.flush() ? 0 : 1;
}
