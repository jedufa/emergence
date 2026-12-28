// Per-CTA working copy for the six-row Duet controller. No extra VRAM.
// Include after the W32 and Duet definitions. One thread owns a slot for
// all K steps. No other thread ever reads or writes its cached words.
#pragma once
namespace {
namespace sprint_hot {
static_assert(mem::capacity==6 && mem::limit==1023 && kCapacity==512);

struct State {
    // Each of x,y,z stores two signed 11-bit hidden values and five
    // signed 2-bit weights. c stores six more weights, a 3-bit width,
    // a decision delta and an altered delta (8 bits each, K <= 64).
    // Weights are in triangular row order, sense first, then links.
    unsigned x,y,z,c;
    __device__ __forceinline__ int width() const { return (c>>12)&7u; }
    __device__ __forceinline__ int operator[](int i) const {
        const unsigned p=i<2 ? x : i<4 ? y : z;
        return int(p<<(21-11*(i&1)))>>21;
    }
    __device__ __forceinline__ int weight(int i) const {
        const unsigned p=i<5 ? x : i<10 ? y : i<15 ? z : c;
        const int offset=i<15 ? 22+2*(i%5) : 2*(i-15);
        return int(p<<(30-offset))>>30;
    }

    // The strictly lower triangle reads only values from the original
    // state, so even the deepest row sees the unmodified previous tick.
    __device__ __forceinline__ int next(int row,int energy) const {
        const int base=row*(row+1)/2;
        int v=weight(base)*energy;
        #pragma unroll
        for (int j=0;j<row;++j) v+=(*this)[j]*weight(base+1+j);
        return clamp_int(v,-mem::limit,mem::limit);
    }
};

__device__ __forceinline__ unsigned pair(int a,int b) {
    return (unsigned(a)&0x7ffu) | ((unsigned(b)&0x7ffu)<<11);
}
__device__ __forceinline__ unsigned trit(int v,int i) {
    return (unsigned(v)&3u)<<(2*i);
}

struct Cache {
    unsigned x[kCapacity],y[kCapacity],z[kCapacity],control[kCapacity];

    __device__ __forceinline__ State get(int j) const {
        return {x[j],y[j],z[j],control[j]};
    }

    __device__ __forceinline__ void load(const mem::Net& n,int j,unsigned counts=0) {
        const auto* s=n.sense;
        const auto* e=n.edges;
        x[j]=pair(n.h[0],n.h[1]) |
            ((trit(s[0],0)|trit(s[1],1)|trit(e[0],2)|trit(s[2],3)|trit(e[1],4))<<22);
        y[j]=pair(n.h[2],n.h[3]) |
            ((trit(e[2],0)|trit(s[3],1)|trit(e[3],2)|trit(e[4],3)|trit(e[5],4))<<22);
        z[j]=pair(n.h[4],n.h[5]) |
            ((trit(s[4],0)|trit(e[6],1)|trit(e[7],2)|trit(e[8],3)|trit(e[9],4))<<22);
        control[j]=trit(s[5],0)|trit(e[10],1)|trit(e[11],2)|trit(e[12],3)|
                   trit(e[13],4)|trit(e[14],5)|(unsigned(n.size())<<12)|counts;
    }

    __device__ __forceinline__ void remember(duet::Overlay& study,const std::uint8_t* row,int j) {
        if (!is_alive(field<std::uint32_t>(row,kAliveWordsOffset),j)) return;
        auto& a=study.agent[j];
        if (!field<std::uint16_t>(row,kAgeOffset)[j]) {
            // Newborns have zero history and a freshly expressed net. The
            // previous occupant's tally belongs to the slot, not the agent.
            load(a.net,j,control[j]&0xffff8000u);
            return;
        }
        const int energy=field<std::int16_t>(row,kEnergyOffset)[j];
        const auto old=get(j);
        constexpr unsigned keep=0xffc00000u;
        // Express initializes every hidden row to zero. Sizes change only
        // at a birth or the fork, so inactive rows stay zero throughout.
        if (old.width()>0)
            x[j]=(old.x&keep)|pair(old.next(0,energy),old.width()>1 ? old.next(1,energy) : 0);
        if (old.width()>2)
            y[j]=(old.y&keep)|pair(old.next(2,energy),old.width()>3 ? old.next(3,energy) : 0);
        if (old.width()>4)
            z[j]=(old.z&keep)|pair(old.next(4,energy),old.width()>5 ? old.next(5,energy) : 0);
        a.values[a.age++%6]=energy;
    }

    template<bool Developing>
    __device__ __forceinline__ void flush(duet::Overlay& study,int j) const {
        const auto state=get(j);
        const unsigned decisions=(state.c>>15)&255u;
        if (!decisions) return;
        // Death freezes the last hidden state. Include such slots because
        // the archive digest covers inactive agents too. A same-tick birth
        // already replaced the old state above and retains its zeroes.
        auto& net=study.agent[j].net;
        #pragma unroll
        for (int i=0;i<6;++i) net.h[i]=state[i];
        auto& t=study.tally[j];
        (Developing ? t.dev_decisions : t.decisions)+=decisions;
        if (!Developing) t.altered+=(state.c>>23)&255u;
    }
};
static_assert(sizeof(Cache)==8192);
} // namespace sprint_hot
} // namespace
