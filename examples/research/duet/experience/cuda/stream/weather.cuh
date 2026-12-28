#pragma once

// Duet's two phases have identical native environment rules. Consume the
// 12 relevant bits of a site's Philox draw after simultaneous waste diffusion.
// All environmental state remains private to this world.
namespace {
__device__ __forceinline__ std::uint64_t weather_site(
    std::uint8_t* row, int site, std::uint64_t tick, unsigned bits
) {
    auto& resource = field<std::uint16_t>(row,kResourceOffset)[site];
    auto& scent = field<std::uint16_t>(row,kScentOffset)[site];
    auto& waste = field<std::uint16_t>(row,kWasteOffset)[site];
    auto& impact = field<std::uint16_t>(row,kEedImpactOffset)[site];
    auto& pending = field<std::uint16_t>(row,kEedPendingOffset)[site];
    auto& due = field<std::uint64_t>(row,kWdlDueOffset)[site];
    auto& active = field<std::uint8_t>(row,kWdlActiveOffset)[site];
    const int terrain = field<std::uint8_t>(row,kTerrainOffset)[site];
    auto& jungle = field<std::uint8_t>(row,kJungleOffset)[site];

    unsigned deltas = 0;
    int before = resource;
    int damage = impact;
    if (pending) {
        damage = min(4095,damage+int(pending));
        pending = 0;
        deltas |= 1u << kEedDeltaShift;
    }
    if (damage) {
        before = max(0,before-max(1,damage>>5));
        impact = damage-1;
    }
    if (scent) --scent;
    const int remaining = max(0,int(waste)-1);
    waste = remaining;

    // Fixed Q16 multiplier is one. The patch counter compares the result
    // with the resource after EED loss, before growth and carrying limits.
    const int carrying = max(0,96+int(bits&63u)-8*terrain);
    const int growth = 1+int((bits>>6)&3u)+(terrain==0);
    const int after = min(carrying,before+max(0,growth-(remaining>>5)));
    resource = after;
    deltas |= unsigned(after!=before) << kPatchDeltaShift;

    if (active) --active;
    if (due && due<=tick) {
        due = 0;
        active = 4;
        deltas |= 1u << kWdlDeltaShift;
    } else if (!due && !active && (bits&256u)) {
        constexpr std::uint64_t last = std::numeric_limits<std::int64_t>::max();
        due = tick<=last-2 ? tick+2 : last;
        deltas |= 1u << kWdlDeltaShift;
    }

    const int old = jungle;
    const unsigned draw = (bits>>9)&7u;
    const int next = draw==0 ? min(63,old+1) : draw==1 ? max(0,old-1) : old;
    jungle = next;
    deltas |= unsigned(next!=old) << kJungleDeltaShift;
    return deltas;
}
} // namespace

// The native site RNG depends on (seed, uid=1, absolute tick, site).
// Only these bits of its four words feed the Duet update. Preserve the
// native counter call, including its domain and zero operation/draw.
namespace {
struct WeatherIndex {
    unsigned group; // indexed by live lane
    unsigned seed;  // indexed by group
};
static_assert(sizeof(WeatherIndex)==8 && kSites==1024 && kThreads==256);

__device__ __forceinline__ void site_draws(
    std::uint16_t* out, unsigned seed, unsigned tick
) {
    const auto key=rng_tick_key_values(seed,1u,tick);
    #pragma unroll
    for (int site=threadIdx.x;site<kSites;site+=kThreads) {
        const auto d=counter_rng4x32(key,kDomainSiteEnvironment,site,0u,0u);
        out[site]=(d.x&63u) | ((d.y&3u)<<6) |
            (unsigned((d.z&63u)==0)<<8) | ((d.w&7u)<<9);
    }
}

// One independent block per distinct seed and step. The next launch
// consumes the packet. Field-dependent spoilage always stays local.
__global__ void forecast(std::uint16_t* out,const WeatherIndex* mapping,
                         unsigned first,unsigned steps) {
    const unsigned i=blockIdx.x;
    const unsigned group=i/steps;
    site_draws(out+i*kSites,mapping[group].seed,first+i-group*steps);
}
} // namespace
