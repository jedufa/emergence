#pragma once
#include "cache.cuh"
namespace {
// Private cache for 28 words per policy. Exact wide fallback handles any
// post-mutation coefficient outside [-8,7]. No authoritative data changes.
#if defined(FINAL_VECTOR) && (defined(FINAL_PIN) || !defined(FINAL_BIRTH))
#error Vectorized policy requires tiled births and uses wide weights
#endif
struct Policy {
#ifdef FINAL_PIN
    unsigned packed[2][14];
    bool exact[2];
    __device__ __forceinline__ static unsigned expand(unsigned x) {
        const unsigned n=x&0x0f0f0f0fu;
        return n|((n&0x08080808u)*30u);
    }
#endif
    __device__ __forceinline__ void load(const std::uint8_t* row,int j,int r) {
#ifdef FINAL_PIN
        const auto* w=field<std::int32_t>(row,kExpressedPolicyOffset);
        unsigned high=0;
        #pragma unroll
        for (int i=0;i<14;++i) {
            unsigned a=w[expressed_policy_index(i/2,2*(i%2),j)];
            unsigned b=w[expressed_policy_index(i/2,2*(i%2)+1,j)];
            high|=(expand(a)^a)|(expand(b)^b);
            packed[r][i]=(a&0x0f0f0f0fu)|((b&0x0f0f0f0fu)<<4);
        }
        exact[r]=!high;
#endif
    }
    template<bool Narrow>
    __device__ __forceinline__ int weight(const std::uint8_t* row,int j,int a,int group,int r) const {
#ifdef FINAL_PIN
        if constexpr (Narrow) return int(expand(packed[r][2*a+group/2]>>(4*(group&1))));
#endif
        return field<std::int32_t>(row,kExpressedPolicyOffset)[expressed_policy_index(a,group,j)];
    }
};

__device__ __forceinline__ int sprint_pack(int a, int b, int c, int d) {
    return static_cast<int>((unsigned(a) & 255u) | ((unsigned(b) & 255u) << 8) |
                            ((unsigned(c) & 255u) << 16) | (unsigned(d) << 24));
}

template<bool Narrow>
__device__ __forceinline__ int select_action(const Policy& weights, const std::uint8_t* row,
        int slot,int r,int f0,int f1,int f2,int f3,uint2 motors) {
    int best = std::numeric_limits<int>::min(), selected = 0;
    #pragma unroll
    for (int action = 0; action < kActions; ++action) {
        const unsigned packed = action < 4 ? motors.x : motors.y;
        const int delta = int((packed >> ((action & 3) * 8)) & 255u) - 64;
#ifdef FINAL_VECTOR
        // Four consecutive packed groups, 16 bytes per action and slot.
        // Leave signed DP4A accumulation and first-action tie breaking intact.
        static_assert(kExpressedPolicyOffset%16==0 && row_bytes%16==0 && sizeof(uint4)==16);
        const auto w=field<uint4>(row,kExpressedPolicyOffset)[action*kCapacity+slot];
        int score = __dp4a(int(w.x), f0, delta * 96);
        score = __dp4a(int(w.y), f1, score);
        score = __dp4a(int(w.z), f2, score);
        score = __dp4a(int(w.w), f3, score);
#else
        int score = __dp4a(weights.weight<Narrow>(row,slot,action,0,r), f0, delta * 96);
        score = __dp4a(weights.weight<Narrow>(row,slot,action,1,r), f1, score);
        score = __dp4a(weights.weight<Narrow>(row,slot,action,2,r), f2, score);
        score = __dp4a(weights.weight<Narrow>(row,slot,action,3,r), f3, score);
#endif
        if (score > best) selected = action;
        best = max(best, score);
    }
    return selected;
}

template<bool Developing>
__device__ __forceinline__ int decide(
    const duet::Overlay& s, const std::uint8_t* row, int slot,
    const Frame& frame,Working& cache, const sprint_hot::State& state,const duet_hot::Scratch& hot,
    unsigned tick,const Policy& weights,Cell cell,const std::uint16_t* occupancy,int r
) {
    unsigned delta_count = 1u << 15;
    const int age = frame.age(slot);
    uint2 motors = hot.motors(slot,state,state.width());
    if (!Developing && s.item.intervention==4 && state.width()>=3 && age>=3) {
        const auto replay=hot.replay(s.agent[slot],slot,age,tick,state);
        const uint2 alternate=hot.motors(slot,replay,state.width());
        if (alternate.x!=motors.x || alternate.y!=motors.y) delta_count|=1u<<23;
        motors=alternate;
    }

    cache.control.put(slot,state.c+delta_count);
    const int site = frame.pos[slot];
    const int energy = frame.energy[slot];
    const int health = frame.health(slot);
    const int wdl=cell.active(),jungle=cell.jungle(),resource=cell.resource();
    const int impact=cell.damage(),scent=cell.scent(),waste=cell.waste(),terrain=cell.terrain();
    const bool odd = frame.uid(slot) & 1u;
    const int f0 = sprint_pack(32, clamp_i8(energy / 8 - 16), clamp_i8(health / 4 - 16),
                               clamp_i8(resource / 4 - 16));
    // update_site consumed all pending debits before scoring.
    const int f1 = sprint_pack(clamp_i8(wdl * 8 - 16), clamp_i8(jungle - 16),
                               clamp_i8(impact / 4 - 16), -16);
    const int f2 = sprint_pack(clamp_i8(scent / 4 - 16), clamp_i8(waste / 4 - 16),
                               clamp_i8(age / 8 - 16),
                               occupancy[movement_target(site, 1)] == kEmpty ? 16 : -16);
    // make_row zeros feature 14 and duet::born masks it after mutation.
    const int f3 = sprint_pack(occupancy[movement_target(site, 2)] == kEmpty ? 16 : -16,
                               odd ? 16 : -16, 0, clamp_i8(resource - impact - terrain * 8));

#ifdef FINAL_PIN
    if (weights.exact[r])
        return select_action<true>(weights,row,slot,r,f0,f1,f2,f3,motors);
#endif
    return select_action<false>(weights,row,slot,r,f0,f1,f2,f3,motors);
}
} // namespace
