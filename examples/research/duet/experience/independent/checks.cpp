#define TEST_INDEPENDENT
#include "independent.cpp"

void sign_controls(const Config& net) {
    // At scoring, pure delays or same-sign sums of positive readings
    // have invariant sign. Include both directions and clipping boundaries.
    constexpr int levels[]{1,30,31,59,60,1023,1024,32767};
    for (int i:{0,1}) for (int x:{-1,0,1}) for (int y:{-1,0,1})
    for (int link:{-1,0,1}) for (int before:levels) for (int after:levels) {
        Agent a{};
        auto& copy=a.g.copy[0];
        copy[0]=x;
        copy[1]=y;
        copy[n+i]=1;
        copy[rec+i*n+1-i]=link;
        History h{};
        h.save(a.h,before,0);
        a.h=net.next(a.g,a.h,before);
        h.save(a.h,after,0);
        a.h=net.next(a.g,a.h,after);
        auto same=h.replay(net,a.g,after,duplicate);
        auto keep=flatten(net,a,h,preserve_delta);
        auto drop=flatten(net,a,h,disable_delta);
        auto motor=[](int value) {return clamp_int(value,-1,1);};
        for (int j:{0,1}) {
            assert(motor(keep[j])==motor(a.h[j]));
            assert(motor(drop[j])==motor(same[j]));
        }
    }
}

int main() {
    const auto net=config(0);
    sign_controls(net);
    assert(net.input(30)==30 && net.input(160)==160);
    auto src=std::make_unique<State>(1050000013,Env{1,1,1,96});
    start_at_thirty(*src,true);
    auto* a=field<std::int8_t>(src->w.row,kPolicyAllelesOffset);
    for (int j=0;j<kCapacity;++j) if (src->w.alive(j)) {
        auto& g=src->agents[j].g;
        assert(field<std::int16_t>(src->w.row,kEnergyOffset)[j]==30);
        assert(g.copy[0]==Copy{} && g.copy[1]==Copy{} && src->agents[j].h==Hidden{});
        assert(net.next(g,Hidden{},30)==Hidden{});
        for (int h:{0,1}) {
            assert(a[policy_allele_index(h,5,j)]==-8);
            a[policy_allele_index(h,5,j)]=-6;
        }
        // A manufactured comparison for the unit test only.
        g.copy[0][0]=g.copy[0][1]=g.copy[0][n+1]=1;
        g.copy[0][rec+n]=-1;
        src->agents[j].h={17,-3};
    }
    auto host=transplant(*src,1060000019,entire);
    start_at_thirty(*host,false);
    for (int j=0;j<kCapacity;++j) if (host->w.alive(j)) {
        auto& z=host->agents[j];
        assert(field<std::int16_t>(host->w.row,kEnergyOffset)[j]==30);
        assert(z.h==Hidden{});
        for (int h:{0,1}) {
            auto* p=field<std::int8_t>(host->w.row,kPolicyAllelesOffset);
            assert(p[policy_allele_index(h,5,j)]==-6);
        }
        auto ch=differences(net,z.g);
        assert(!ch[0] && ch[1]);
        History h{};
        h.save(z.h,30,0);
        z.h=net.next(z.g,z.h,30);
        h.save(z.h,35,6);
        z.h=net.next(z.g,z.h,35);
        assert((z.h==Hidden{35,5}));
        assert((flatten(net,z,h,disable_delta)==Hidden{35,0}));
        assert(flatten(net,z,h,preserve_delta)==z.h);
        assert((h.replay(net,z.g,h.to,duplicate)==Hidden{35,0}));
        assert((h.replay(net,z.g,h.from,disconnect)==Hidden{35,35}));
    }
    // Extinction on the final source tick must never leak earlier events
    // into the unfilled recipient runs, even if the last window had births.
    auto& w=src->w;
    std::fill_n(field<std::uint32_t>(w.row,kAliveWordsOffset),kCapacity/32,0);
    w.header()[kActiveCount]=0;
    w.header()[kNextAbsoluteTick]=57600;
    src->m.births=17;
    src->m.breeders=3;
    src->m.mutations=8;
    Experiment trial{1050000013,1060000019,0,144,24};
    trial.test(*src,24);
}
