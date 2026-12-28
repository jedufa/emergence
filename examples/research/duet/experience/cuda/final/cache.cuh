// One thread owns the same two controller slots across K steps. Reuse
// the proven bit encodings from Stream. Each plane can be CTA-shared or
// private. Explicit scalar pairs permit a rolled loop without local arrays.
#pragma once
#include "../stream/cache.cuh"
namespace {
struct Working {
    static constexpr int count=kCapacity;
    struct Pair {
        unsigned lo,hi;
        __device__ __forceinline__ unsigned operator[](int j) const {
            return j<kThreads ? lo : hi;
        }
        __device__ __forceinline__ void put(int j,unsigned v) {
            if (j<kThreads) lo=v;
            else hi=v;
        }
    };
    struct Plane {
        unsigned v[count];
        __device__ __forceinline__ unsigned operator[](int j) const { return v[j]; }
        __device__ __forceinline__ void put(int j,unsigned p) { v[j]=p; }
    };
    struct Common { Plane x,y; };
#ifdef FINAL_MIX
    Plane& x;
    Plane& y;
    Pair z,control;
#elif defined(FINAL_PRIVATE)
    Pair x,y,z,control;
#else
    Plane x,y,z,control;
#endif
    __device__ __forceinline__ sprint_hot::State get(int j) const {
        return {x[j],y[j],z[j],control[j]};
    }

    __device__ __forceinline__ void load(const mem::Net& n,int slot,unsigned counts=0) {
        using sprint_hot::pair;
        using sprint_hot::trit;
        const int j=slot;
        const auto* s=n.sense;
        const auto* e=n.edges;
        x.put(j,pair(n.h[0],n.h[1]) |
            ((trit(s[0],0)|trit(s[1],1)|trit(e[0],2)|trit(s[2],3)|trit(e[1],4))<<22));
        y.put(j,pair(n.h[2],n.h[3]) |
            ((trit(e[2],0)|trit(s[3],1)|trit(e[3],2)|trit(e[4],3)|trit(e[5],4))<<22));
        z.put(j,pair(n.h[4],n.h[5]) |
            ((trit(s[4],0)|trit(e[6],1)|trit(e[7],2)|trit(e[8],3)|trit(e[9],4))<<22));
        control.put(j,trit(s[5],0)|trit(e[10],1)|trit(e[11],2)|trit(e[12],3)|
                   trit(e[13],4)|trit(e[14],5)|(unsigned(n.size())<<12)|counts);
    }

    __device__ __forceinline__ void remember(duet::Overlay& study,std::uint8_t* row,
            Frame& frame,int j,bool was_live,unsigned tick,duet_hot::Scratch& hot) {
        const unsigned age=frame.age(j);
        auto& a=study.agent[j];
        if (!is_alive(field<std::uint32_t>(row,kAliveWordsOffset),j)) {
            if (was_live) hot.died(j,tick);
            return;
        }
        if (!age) {
            frame.load(row,j);
            hot.born(a.net,j);
            load(a.net,j,control[j]&0xffff8000u);
            return;
        }
        const int energy=frame.energy[j];
        const auto old=get(j);
        constexpr unsigned keep=0xffc00000u;
        using sprint_hot::pair;
        if (old.width()>0)
            x.put(j,(old.x&keep)|pair(old.next(0,energy),old.width()>1 ? old.next(1,energy) : 0));
        if (old.width()>2)
            y.put(j,(old.y&keep)|pair(old.next(2,energy),old.width()>3 ? old.next(3,energy) : 0));
        if (old.width()>4)
            z.put(j,(old.z&keep)|pair(old.next(4,energy),old.width()>5 ? old.next(5,energy) : 0));
        hot.record(j,tick,energy);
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
} // namespace
