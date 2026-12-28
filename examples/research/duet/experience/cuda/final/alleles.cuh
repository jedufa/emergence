// Fixed W32 Duet. Allele and optional four-word policy tiles are
// private to a phase. Restore both before any canonical observer.
#pragma once

namespace {
namespace allele_tiles {
static_assert(kCapacity == 512 && kPolicyLoci == 112 && kTraitLoci == 16);
static_assert(kActions == 7 && kRecombinationBlocks == 16 && kWarpSize == 32);
static_assert(kPolicyAllelesOffset + 2*kPolicyLoci*kCapacity == kTraitAllelesOffset);
static_assert(kTraitAllelesOffset + 4*kTraitLoci*kCapacity == kExpressedPolicyOffset);

// Change [locus within tile][slot] to [slot][locus within tile] in place.
// Each block stages one tile in shared memory. The XOR makes column reads
// spread across banks, and the second barrier protects reuse of the tile.
template<bool Forward, int Width, class T>
__device__ __forceinline__ void transpose(T* plane,T* scratch) {
    constexpr int stride = 4/sizeof(T);
    #pragma unroll 1
    for (int i=threadIdx.x;i<Width*kCapacity;i+=kThreads) {
        const int locus = Forward ? i/kCapacity : i%Width;
        const int slot = Forward ? i%kCapacity : i/Width;
        scratch[locus*kCapacity + (slot ^ (locus*stride))] = plane[i];
    }
    __syncthreads();
    #pragma unroll 1
    for (int i=threadIdx.x;i<Width*kCapacity;i+=kThreads) {
        const int locus = Forward ? i%Width : i/kCapacity;
        const int slot = Forward ? i/Width : i%kCapacity;
        plane[i] = scratch[locus*kCapacity + (slot ^ (locus*stride))];
    }
    __syncthreads();
}

// Three 32-locus policy tiles, then one 16-locus policy tile and
// one 16-locus trait tile. Each tile covers every slot, even stale ones.
__device__ __forceinline__ int policy_index(int hap,int locus,int slot) {
    const int base = locus & ~31;
    const int width = base == 96 ? 16 : 32;
    return (hap*kPolicyLoci+base)*kCapacity + slot*width + (locus & 31);
}
__device__ __forceinline__ int trait_index(int hap,int locus,int slot) {
    return (hap*kCapacity+slot)*kTraitLoci+locus;
}

template<bool Developing, class T>
__device__ __forceinline__ T mutate(T value,unsigned draw,unsigned& count) {
    if constexpr (Developing) {
        if ((draw & 0xffffu) < kMutationThresholdV2) {
            ++count; // The native counter includes saturated draws.
            const int v = int(value) + ((draw & 0x10000u) ? 1 : -1);
            if constexpr (sizeof(T) == 1) return clamp_i8(v);
            else return clamp_i16(v);
        }
    }
    return value;
}
} // namespace allele_tiles

// Enqueue once per phase in each direction. Every observer (including
// fork_worlds and the terminal reporter) must see the original layout.
template<bool Forward>
__global__ void allele_layout(std::uint8_t* rows) {
    using namespace allele_tiles;
#ifdef FINAL_VECTOR
    __shared__ std::int32_t vectors[8*kCapacity];
    auto* scratch=reinterpret_cast<std::int16_t*>(vectors);
#else
    __shared__ std::int16_t scratch[16*kCapacity];
#endif
    auto* bytes = reinterpret_cast<std::uint8_t*>(scratch);
    auto* row = rows + std::size_t(blockIdx.x)*row_bytes;
    auto* policy = field<std::uint8_t>(row,kPolicyAllelesOffset);
    auto* traits = field<std::int16_t>(row,kTraitAllelesOffset);
    for (int a=0;a<2;++a) {
        auto* p = policy+a*kPolicyLoci*kCapacity;
        for (int tile=0;tile<3;++tile)
            transpose<Forward,32>(p+tile*32*kCapacity,bytes);
        transpose<Forward,16>(p+96*kCapacity,bytes);
        transpose<Forward,16>(traits+a*kTraitLoci*kCapacity,scratch);
    }
#ifdef FINAL_VECTOR
    auto* w=field<std::int32_t>(row,kExpressedPolicyOffset);
    for (int a=0;a<kActions;++a)
        transpose<Forward,4>(w+a*4*kCapacity,vectors);
#endif
}

// One warp owns the child. Keep the two alleles and their midpoint in
// registers, write the raw allele pair once, then shuffle midpoints into
// the four-byte weight groups. No reread of the child's raw genome.
template<bool Developing>
__device__ __forceinline__ void allele_child(
    std::uint8_t* row,int pa,int pb,int child,std::uint16_t site,int rank,
    std::uint64_t uid,std::uint64_t tick,uint2 key,std::uint8_t* actions,
    std::uint16_t* mutation_counts
) {
    using namespace allele_tiles;
    constexpr unsigned full_mask = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    auto* ids = field<std::uint64_t>(row,kAgentIdOffset);
    const auto a_id = ids[pa], b_id = ids[pb];
    auto* policy = field<std::int8_t>(row,kPolicyAllelesOffset);
    auto* traits = field<std::int16_t>(row,kTraitAllelesOffset);
    auto* weights = field<std::int32_t>(row,kExpressedPolicyOffset);
    auto* expressed = field<std::int16_t>(row,kExpressedTraitOffset);
    if (!lane) {
        field<std::uint16_t>(row,kPositionOffset)[child] = site;
        field<std::int16_t>(row,kEnergyOffset)[child] = 30;
        field<std::int16_t>(row,kHealthOffset)[child] = 100;
        field<std::uint16_t>(row,kAgeOffset)[child] = 0;
        field<std::uint64_t>(row,kAbsoluteBirthTickOffset)[child] = tick;
        ids[child] = uid;
        field<std::uint64_t>(row,kParentAIdOffset)[child] = a_id;
        field<std::uint64_t>(row,kParentBIdOffset)[child] = b_id;
    }
    const unsigned bits = lane < kRecombinationBlocks
        ? child_recombination_bits(key,uid,a_id,b_id,lane) : 0u;
    unsigned count = 0, midpoints = 0;
    #pragma unroll
    for (int tile=0;tile<4;++tile) {
        const int locus = tile*32 + lane;
        const unsigned block = __shfl_sync(full_mask,bits,locus>>3);
        const int a = block & 1, b = (block>>1) & 1;
        uint2 draws{};
        if constexpr (Developing) draws = child_mutation_draws(key,uid,locus);
        if (locus<kPolicyLoci) {
            const auto x = mutate<Developing>(policy[policy_index(a,locus,pa)],draws.x,count);
            const auto y = mutate<Developing>(policy[policy_index(b,locus,pb)],draws.y,count);
            policy[policy_index(0,locus,child)] = x;
            policy[policy_index(1,locus,child)] = y;
            midpoints |= (unsigned(midpoint_i8(x,y)) & 255u) << (tile*8);
        } else {
            const int j = locus-kPolicyLoci;
            const auto x = mutate<Developing>(traits[trait_index(a,j,pa)],draws.x,count);
            const auto y = mutate<Developing>(traits[trait_index(b,j,pb)],draws.y,count);
            traits[trait_index(0,j,child)] = x;
            traits[trait_index(1,j,child)] = y;
            expressed[expressed_trait_index(j,child)] = midpoint_i16(x,y);
        }
    }
    // All lanes participate. Lanes 28..31 provide source midpoints too.
    const int action = lane>>2, group = lane&3;
    unsigned packed = 0;
    #pragma unroll
    for (int component=0;component<4;++component) {
        const int locus = (group*4+component)*kActions+action;
        const unsigned word = __shfl_sync(full_mask,midpoints,locus&31);
        packed |= ((word >> (8*(locus>>5))) & 255u) << (8*component);
    }
    // Mask feature 14 before the sole store, eliminating the newborn readback.
    if (group==3) packed &= 0xff00ffffu;
    if (lane<kActions*4) {
#ifdef FINAL_VECTOR
        weights[(action*kCapacity+child)*4+group]=static_cast<std::int32_t>(packed);
#else
        weights[expressed_policy_index(action,group,child)]=static_cast<std::int32_t>(packed);
#endif
    }
    if constexpr (Developing)
        for (int d=16;d;d>>=1) count += __shfl_down_sync(full_mask,count,d);
    if (!lane) {
        mutation_counts[rank] = count;
        field<std::uint16_t>(row,kOccupancyOffset)[site] = child;
        set_alive(field<std::uint32_t>(row,kAliveWordsOffset),child);
        actions[child] = 0;
    }
    // The full block synchronizes before any other warp observes a newborn.
}
} // namespace
