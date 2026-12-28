// Linux development replay only. The existing cooperative adapter compares
// against the serial oracle at each K boundary. No timing here estimates GPU speed.
#include "../protocol.hpp"
#define EIEL_W32_DUET
#include "../../../../w32_host_lanes.hpp"
#undef EIEL_W32_DUET
#include <cstddef>

namespace {
int atomicAdd(int* p,int n) { int old=*p; *p+=n; return old; }
void atomicMin(unsigned* p,unsigned v) { *p=min(*p,v); }
unsigned __funnelshift_r(unsigned lo,unsigned hi,int bits) {
    return unsigned(((std::uint64_t(hi)<<32)|lo)>>(bits&31));
}
int __ffs(unsigned bits) { return bits ? 1+std::countr_zero(bits) : 0; }
}
#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)
#define __syncthreads() suspend(Wait::block)
#define __syncwarp(mask) (require_full_warp(mask), suspend(Wait::warp))
#define __shfl_sync shuffle
#define __shfl_down_sync shuffle_down
#define __ballot_sync ballot
#define __popc std::popcount
#define __umulhi high_product
#define __dp4a signed_dot
#include "advance.cuh"

// Keep all fixtures, scheduling, checks and output from the original driver.
#ifdef STREAM_ALLELES
#define RETILE(forward) allele_layout<forward>(states)
#else
#define RETILE(forward) ((void)0)
#endif
#ifdef STREAM_WEATHER
namespace {
WeatherIndex table[9]{};
Workspace workspace[9]{};
std::uint16_t packets[64*kSites];
}
#define PREPARE_WEATHER() \
    const auto* header=field<std::uint64_t>(states+blockIdx.x*row_bytes,kHeaderOffset); \
    const auto first=unsigned(header[kNextAbsoluteTick]); \
    const auto seed=unsigned(header[kRngKey]); \
    if (!threadIdx.x) table[0].seed=seed; \
    for (int j=0;j<steps;++j) site_draws(packets+j*kSites,seed,first+j); \
    __syncthreads()
#define WEATHER_ARGS ,packets,table,first,workspace
#else
#define PREPARE_WEATHER() ((void)0)
#define WEATHER_ARGS
#endif
#define advance_optimized_kernel(...) do { \
    PREPARE_WEATHER(); \
    RETILE(true); \
    if (developing) sprint_advance<true>(states,studies,steps WEATHER_ARGS); \
    else sprint_advance<false>(states,studies,steps WEATHER_ARGS); \
    RETILE(false); \
} while (false)
#include "../host_lanes.cpp"
