// Rank lookup for both packed and sparse worlds, including words with zero candidates.
#include "../protocol.hpp"
#define EIEL_W32_DUET
#include "../../../../w32_host_lanes.hpp"
#undef EIEL_W32_DUET
#define FINAL_RANK
#define __device__
#define __forceinline__ inline
#define __shfl_sync shuffle
#define __popc std::popcount
namespace {
int __ffs(unsigned bits) { return bits ? 1+std::countr_zero(bits) : 0; }
}
#include "ranks.cuh"

namespace {
SlotIndex indexer;
unsigned alive_mask[16];
bool vacant;
void build_index() {
    if (vacant) indexer.build<true>(alive_mask,threadIdx.x);
    else indexer.build<false>(alive_mask,threadIdx.x);
    fibers[threadIdx.x].wait=Wait::done;
}
}
int main() {
    std::mt19937 rng(34987);
    int checked=0;
    for (int rep=0;rep<512;++rep) {
        for (auto& mask:alive_mask) {
            const unsigned v=rng();
            mask=rep==0 ? 0u : rep==1 ? ~0u : rep<32 ? 1u<<rep :
                 rep<64 ? ~(1u<<(rep-32)) : v;
        }
        for (bool free_slot:{false,true}) {
            vacant=free_slot;
            execute(build_index,&rng);
            int rank=0;
            for (int j=0;j<kCapacity;++j) {
                if (is_alive(alive_mask,j)==free_slot) continue;
                const int got=free_slot ? indexer.at<true>(rank,alive_mask) : indexer.at<false>(rank);
                if (got!=j) throw std::runtime_error("rank order mismatch");
                ++rank;
                ++checked;
            }
        }
    }
    std::cout<<checked<<" live and vacant rank lookups matched.\n";
}
