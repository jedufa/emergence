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
#define advance_optimized_kernel(...) do { \
    if (developing) sprint_advance<true>(states,studies,steps); \
    else sprint_advance<false>(states,studies,steps); \
} while (false)
#define main sprint_fixture
#include "../host_lanes.cpp"
#undef main

#include <map>
#include <tuple>
#include <sstream>
namespace {
#include "prefix.cuh"
const Copy* jobs;
int root_count;
void clone_entries() {
    expand(states,studies,jobs,root_count);
    fibers[threadIdx.x].wait=Wait::done;
}
}
int main(int argc,char** argv) {
    if (argc!=2 || std::string(argv[1])!="--batch") return sprint_fixture(argc,argv);
    auto cases=read_cases();
    if (cases.size()>width) throw std::invalid_argument("replay supports 1..9 cases");
    const auto schedule=Schedule(cases);
    const int n=cases.size();
    root_count=n-schedule.copies.size();
    jobs=schedule.copies.data();
    std::mt19937 rng(456);
    std::vector<std::string> results(n);
    for (int i=0;i<root_count;++i) {
        auto c=cases[schedule.order[i]];
        make_row(c,states+i*row_bytes);
        studies[i].item=c;
        blockIdx.x=i;
        developing=true;
        for(int j=0;j<c.prefix;j+=steps) {
            steps=std::min(int(c.prefix)-j,32);
            execute(launch,&rng);
        }
    }
    for(int i=0;i<n-root_count;++i) {
        blockIdx.x=i;
        execute(clone_entries,&rng);
    }
    for(int i=0;i<n;++i) {
        blockIdx.x=i;
        const auto c=cases[schedule.order[i]];
        execute(branch,&rng);
        developing=false;
        for(int j=0;j<c.ticks;j+=steps) {
            steps=std::min(int(c.ticks)-j,32);
            execute(launch,&rng);
        }
        results[schedule.order[i]]=checked_row(c,states+i*row_bytes,studies[i]);
    }
    for(auto line:results) std::cout<<line;
}
