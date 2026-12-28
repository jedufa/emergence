#pragma once
namespace {
// A warp computes the prefix sums for 16 consecutive 32-slot words.
// The unused half still participates in every shuffle. Called at uniform
// points, before barriers already needed for diffusion and mate selection.
struct SlotIndex {
    unsigned bits[16];
#ifdef FINAL_RANK
    unsigned end[16],after[16];
#endif
    template<bool Free>
    __device__ __forceinline__ void build(const unsigned* alive,int t) {
#ifdef FINAL_RANK
        if (t>=32) return;
        const unsigned mask=t<16 ? alive[t] : 0u;
        int n=__popc(Free ? ~mask : mask);
        #pragma unroll
        for (int d=1;d<16;d*=2) {
            const int v=__shfl_sync(0xffffffffu,n,(t-d)&31);
            if (t>=d) n+=v;
        }
        if (t<16) {
            (Free ? after : bits)[t]=mask;
            end[t]=n;
        }
#else
        if (!Free && t<16) bits[t]=alive[t];
#endif
    }

    template<bool Free>
    __device__ __forceinline__ int at(int rank,const unsigned* current=nullptr) const {
#ifdef FINAL_RANK
        if (!Free && end[15]==kCapacity) return rank;
        int w=0;
        #pragma unroll
        for (int d=8;d;d>>=1)
            if (unsigned(rank)>=end[w+d-1]) w+=d;
        if (w) rank-=end[w-1];
        unsigned v=Free ? ~after[w] : bits[w];
        if (!rank) return 32*w+__ffs(v)-1;
        if (v==0xffffffffu) return 32*w+rank;
        int base=32*w;
        #pragma unroll
        for (int d=16;d;d>>=1) {
            const int n=__popc(v&((1u<<d)-1));
            if (rank>=n) { base+=d; v>>=d; rank-=n; }
        }
        return base;
#else
        #pragma unroll 1
        for (int w=0;w<16;++w) {
            auto v=Free ? ~current[w] : bits[w];
            const int count=__popc(v);
            if (rank<count) {
                while (rank--) v&=v-1;
                return 32*w+__ffs(v)-1;
            }
            rank-=count;
        }
        return kCapacity;
#endif
    }
};
}
