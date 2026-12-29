#include "../experience/cuda/protocol.hpp"
#define EIEL_W32_DUET
#include "serial_host_v1.hpp"

using duet::Overlay;
static_assert(row_bytes==kStateBytes);

// Founding policy is exactly the legacy Duet initializer. Extra alleles
// have independent counter addresses. No probe controller enters a world.
extern "C" void founders(std::uint8_t* row,Overlay* s) {
    const auto& c=s->config;
    make_row(Case{c.origin},row);
    for (unsigned j=0;j<kInitialPopulation;++j) {
        for (unsigned k=0;k<96;++k) {
            unsigned range=k<72 ? c.states : kActions;
            unsigned draw=counter_rng32({c.origin,1u},0xd2000001u,j+1,k,0);
            s->genome[j].table[k]=(std::uint64_t(draw)*range)>>32;
        }
    }
}

extern "C" int serial(std::uint8_t* row,Overlay* s,int steps) {
    constexpr auto mask=kFullCapabilityMask|kBalancedTransfer|kSymmetricJungle;
    alignas(64) std::uint8_t scratch[kReferenceScratchBytes]{};
    LifecycleEventRow events[kEventRowsPerTick]{};
    std::int32_t count=0;
    auto* h=field<std::uint64_t>(row,kHeaderOffset);
    auto* waste=field<std::uint16_t>(row,kWasteOffset);
    for (int t=0;t<steps && h[kActiveCount];++t) {
        std::uint16_t diffused[kSites];
        for (int i=0;i<kSites;++i) diffused[i]=duet::transport(waste,i);
        std::copy_n(diffused,kSites,waste);
        advance_reference_kernel(row,row_bytes,scratch,sizeof(scratch),events,
            kEventRowsPerTick,&count,1,mask,60,nullptr,s->spoiled,nullptr,nullptr,nullptr,s);
        if (h[kStatus]) return int(h[kStatus]);
    }
    return 0;
}
