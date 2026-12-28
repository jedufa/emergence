// Specialized W32 kernel for the Duet runner. Each block owns a world.
// All durable state lives in the same row and Overlay as the launch build.
#pragma once
#ifdef STREAM_WEATHER
#include "weather.cuh"
#endif
#ifdef STREAM_CACHE
#include "policy.cuh"
#else
#include "../sprint/policy.cuh"
#endif
#include "../sprint/births.cuh"
#ifdef STREAM_ALLELES
#include "alleles.cuh"
#endif

namespace {
constexpr unsigned warp_all=0xffffffffu;
constexpr int words=kCapacity/kWarpSize;
static_assert(kCapacity==2*kThreads && words==16);
static_assert(kInitialPopulation+1ull+72000ull*(kCapacity/2)<0xffffffffull);

// Return the slot with the given zero-based rank among live (or free)
// slots. Use exactly the ascending order of the reference slot scan.
template<bool Free>
__device__ __forceinline__ int slot_at(const unsigned* alive,int rank) {
    #pragma unroll 1
    for (int w=0;w<words;++w) {
        auto bits=Free ? ~alive[w] : alive[w];
        const int count=__popc(bits);
        if (rank<count) {
            while (rank--) bits&=bits-1;
            return 32*w+__ffs(bits)-1;
        }
        rank-=count;
    }
    return kCapacity; // unreachable for a valid rank
}

// Draw a uniform ordered sample of living agents without replacement.
// In the original forward shuffle, draw j moves element j into pick[j].
// Walk earlier moves backwards to identify which initial rank i bills.
// Draw addresses depend on i and count, never on a preceding draw.
// Use the original linear shuffle for unusually large payments.
__device__ inline void pay(duet::Overlay& s,std::uint8_t* row,uint2 key,
                           const unsigned* alive,int bill,int count,
                           std::uint16_t* slots) {
    const int lane=int(threadIdx.x);
    if (bill<=32) {
        int rank=lane<bill ? lane+duet::pick(key,lane,count-lane) : 0;
        const int draw=rank;
        for (int j=bill-2;j>=0;--j) {
            const int pos=__shfl_sync(warp_all,draw,j);
            if (j<lane && rank==pos) rank=j;
        }
        if (lane<bill) {
            const int slot=slot_at<false>(alive,rank);
            --field<std::int16_t>(row,kEnergyOffset)[slot];
            ++s.tally[slot].dev_paid;
        }
    } else {
        int n=0;
        for (int w=0;w<words;++w) {
            const unsigned v=alive[w];
            if (v&(1u<<lane)) slots[n+__popc(v&((1u<<lane)-1))]=32*w+lane;
            n+=__popc(v);
        }
        __syncwarp(warp_all);
        if (!lane) duet::pool(s,row,key,bill,slots,count);
    }
}

#ifndef STREAM_CACHE
// Descending, fixed offsets expose the triangular recurrence to the compiler.
// A row reads only lower hidden values, all still from the previous tick.
__device__ __forceinline__ void remember_balance(duet::Overlay& s,const std::uint8_t* row,int j) {
    if (!is_alive(field<std::uint32_t>(row,kAliveWordsOffset),j) ||
        !field<std::uint16_t>(row,kAgeOffset)[j]) return;
    auto& a=s.agent[j];
    auto& net=a.net;
    const int x=field<std::int16_t>(row,kEnergyOffset)[j];
    #pragma unroll
    for (int i=mem::capacity-1;i>=0;--i) {
        if (net.size()>i) {
            int v=net.sense[i]*x;
            #pragma unroll
            for (int p=0;p<i;++p) v+=net.h[p]*net.edges[mem::Net::index(i,p)];
            net.h[i]=clamp_int(v,-mem::limit,mem::limit);
        }
    }
    a.values[a.age++%6]=x;
}

#endif

#ifndef SPRINT_MIN_BLOCKS
#define SPRINT_MIN_BLOCKS 3
#endif

template<bool Developing>
__global__ __launch_bounds__(kThreads,SPRINT_MIN_BLOCKS) void sprint_advance(
    std::uint8_t* rows,duet::Overlay* studies,int steps
#ifdef STREAM_WEATHER
    ,const std::uint16_t* __restrict__ weather,const WeatherIndex* mapping,unsigned first
#endif
) {
    constexpr auto mask=(kFullCapabilityMask|kBalancedTransfer|kSymmetricJungle)
                        & (Developing ? ~0ull : ~std::uint64_t(kMutation));
    auto& study=studies[blockIdx.x];
    auto* row=rows+std::size_t(blockIdx.x)*row_bytes;
    auto* h=field<std::uint64_t>(row,kHeaderOffset);
    auto* occ=field<std::uint16_t>(row,kOccupancyOffset);
    auto* pos=field<std::uint16_t>(row,kPositionOffset);
    auto* energy=field<std::int16_t>(row,kEnergyOffset);
    auto* waste=field<std::uint16_t>(row,kWasteOffset);
    auto* alive=field<std::uint32_t>(row,kAliveWordsOffset);
    const auto* ids=field<std::uint64_t>(row,kAgentIdOffset);
    const int t=threadIdx.x, lane=t&31, warp=t>>5;
    // read_cases caps the entire life at 72000 ticks. Each UID is at
    // most 257 + 256*72000, so the shared arbitration key fits in 32 bits.
    if (h[kStatus] || !h[kActiveCount]) return;
#ifdef STREAM_WEATHER
    const auto group=mapping[blockIdx.x].group;
    if (h[kWorldUid]!=1 || h[kRngKey]!=mapping[group].seed || h[kNextAbsoluteTick]!=first) {
        if (!t) h[kStatus]=2;
        return;
    }
#endif
    if (steps<1 || steps>64 || h[kNextAbsoluteTick]+steps>72000 || !h[kNextAgentId] ||
        h[kNextAgentId]+std::uint64_t(steps)*kThreads>=0xffffffffull) {
        if (!t) h[kStatus]=2;
        return;
    }
    __shared__ unsigned winner[kSites], summaries[4*kWarpsPerBlock];
    __shared__ std::uint16_t diffused[kSites], mates[kCapacity];
    __shared__ std::uint8_t action[kCapacity];
    __shared__ int bills[kWarpsPerBlock], hits, vacancies;
    __shared__ std::uint64_t counters[kWarpsPerBlock];
    __shared__ std::uint16_t sites[kCapacity], leaders[kThreads], mutations[kThreads];
    __shared__ unsigned contender[kThreads];
    __shared__ std::uint16_t children[kThreads], parents[kThreads];

#ifdef STREAM_CACHE
    __shared__ sprint_hot::Cache cache;
    for (int j=t;j<kCapacity;j+=kThreads) cache.load(study.agent[j].net,j);
#endif
    for (int step=0;step<steps;++step) {
        const auto tick=h[kNextAbsoluteTick];
        const auto key=rng_tick_key(h,tick);
        for (int i=t;i<kSites;i+=kThreads) {
            diffused[i]=duet::transport(waste,i);
            winner[i]=0xffffffffu;
        }
        __syncthreads();
        std::uint64_t deltas=0;
        #pragma unroll 1
        for (int i=t;i<kSites;i+=kThreads) {
            waste[i]=diffused[i];
#ifdef STREAM_WEATHER
            deltas+=weather_site(row,i,tick,weather[(group*steps+step)*kSites+i]);
#else
            deltas+=update_site(row,i,tick,key,mask,nullptr,true);
#endif
        }
        __syncthreads();

        unsigned live=0;
        int owed=0;
        unsigned targets=0;
        #pragma unroll 1
        for (int r=0;r<2;++r) {
            const int j=t+r*kThreads;
            int a=0;
            unsigned target=kEmpty;
            if (is_alive(alive,j)) {
                live|=1u<<r;
#ifdef STREAM_CACHE
                const auto state=cache.get(j);
                a=sprint_action(study,row,j,Developing,cache,state);
                duet::observe(study,row,j,a,tick,Developing);
                const unsigned width=state.width();
                if (width && (counter_rng32(key,0x71d2c0u,ids[j],0,0)&127u)<width) {
#else
                a=sprint_action(study,row,j,Developing);
                duet::observe(study,row,j,a,tick,Developing);
                if (duet::owes(study,row,j,key)) {
#endif
                    if (Developing) ++owed;
                    else {
                        --energy[j];
                        ++study.tally[j].paid;
                    }
                }
                if (a>=1 && a<=4) {
                    const auto dst=movement_target(pos[j],a);
                    if (occ[dst]==kEmpty) {
                        target=dst;
                        atomicMin(winner+dst,unsigned(ids[j]));
                    }
                }
            }
            action[j]=a;
            targets|=target<<(16*r);
        }
        if (Developing) {
            for (int d=16;d;d>>=1) owed+=__shfl_down_sync(warp_all,owed,d);
            if (!lane) bills[warp]=owed;
        }
        __syncthreads();
        if (Developing && !warp) {
            int bill=0;
            for (int w=0;w<kWarpsPerBlock;++w) bill+=bills[w];
            if (bill) pay(study,row,key,alive,bill,int(h[kActiveCount]),mates);
        }
        // Destinations were empty when all actions were scored. No winning
        // destination can be a source and each destination has one winner.
        #pragma unroll
        for (int r=0;r<2;++r) {
            const int j=t+r*kThreads;
            const auto dst=(targets>>(16*r))&65535u;
            if (dst!=kEmpty && winner[dst]==unsigned(ids[j])) {
                occ[pos[j]]=kEmpty;
                occ[dst]=j;
                pos[j]=dst;
            }
        }
        __syncthreads();
        for (int j=t;j<kCapacity;j+=kThreads)
            commit_attack_for_slot(row,j,action[j]);
        for (int i=t;i<kSites;i+=kThreads) winner[i]=0xffffffffu;
        if (!t) hits=0;
        __syncthreads();

        // Liveness was snapshotted while deciding. Never read a packed
        // word while a neighboring thread can clear a bit in that word.
        for (int j=t;j<kCapacity;j+=kThreads)
            if ((live>>(j/kThreads))&1u)
                deltas+=apply_agent_effects(row,j,action[j],mask,nullptr,true,
                    nullptr,nullptr,blockIdx.x,j,tick,study.spoiled);
        for (int d=16;d;d>>=1) deltas+=__shfl_down_sync(warp_all,deltas,d);
        if (!lane) counters[warp]=deltas;
        __syncthreads();
        if (t<5) {
            unsigned total=0;
            for (int w=0;w<kWarpsPerBlock;++w) total+=(counters[w]>>(8*t))&255u;
            if (t==4) {
                h[kDeathCount]+=total;
                vacancies=kCapacity-int(h[kActiveCount])+int(total);
            } else h[kPatchCounter+t]+=total;
        }
        const auto get=[=] __device__ (int j) { return int(action[j]); };
        for (int j=t;j<kCapacity;j+=kThreads)
            mates[j]=choose_min_uid_mate(row,j,get,60);
        __syncthreads();
        for (int j=t;j<kCapacity;j+=kThreads) {
            const auto m=mates[j];
            auto site=kEmpty;
            if (m!=kEmpty && mates[m]==j && ids[j]<ids[m]) {
                site=minimum_empty_birth_site(row,j,m);
                if (site!=kEmpty) atomicMin(winner+site,unsigned(ids[j]));
            }
            sites[j]=site;
        }
        __syncthreads();
        // Atomic append order is arbitrary. Only the subsequent strict UID
        // rank determines admissions, child slots, and random addresses.
        for (int j=t;j<kCapacity;j+=kThreads) {
            const auto site=sites[j];
            if (site!=kEmpty && winner[site]==unsigned(ids[j])) {
                const int idx=atomicAdd(&hits,1);
                leaders[idx]=j;
                contender[idx]=unsigned(ids[j]);
            }
        }
        __syncthreads();
        const int n=min(hits,vacancies);
        if (n) {
            if (t<hits) {
                const auto uid=contender[t];
                int rank=0;
                for (int i=0;i<hits;++i) rank+=contender[i]<uid;
                if (rank<n) {
                    const auto j=leaders[t];
                    parents[rank]=j;
                    children[rank]=slot_at<true>(alive,rank);
                    energy[j]-=30;
                    energy[mates[j]]-=30;
                }
            }
            __syncthreads();
            for (int base=0;base<n;base+=kWarpsPerBlock) {
                const int rank=base+warp;
                if (rank<n) {
                    const int j=parents[rank],m=mates[j],child=children[rank];
#ifdef STREAM_ALLELES
                    allele_child<Developing>(row,j,m,child,sites[j],rank,
                        h[kNextAgentId]+rank,tick,key,action,mutations);
#else
                    commit_child_warp(row,j,m,child,sites[j],rank,h[kNextAgentId]+rank,
                        tick,key,key,mask,kMutationThresholdV2,1,60,nullptr,nullptr,
                        action,mutations,nullptr,0,nullptr,nullptr,nullptr,nullptr,
                        nullptr,nullptr,0);
#endif
                    __syncwarp(warp_all);
                    sprint_born(study,row,j,m,child,key,Developing);
                }
                __syncthreads();
            }
            if (!t) {
                unsigned edits=0;
                for (int i=0;i<n;++i) edits+=mutations[i];
                h[kMutationCount]+=edits;
                h[kMutationCapabilityCounter]+=edits;
                h[kBirthCount]+=n;
                h[kBirthCapabilityCounter]+=n;
                h[kNextAgentId]+=n;
                h[kRecombinationCount]+=n*kRecombinationBlocks;
                h[kRecombinationCapabilityCounter]+=n*kRecombinationBlocks;
            }
        }
#ifdef STREAM_CACHE
        for (int j=t;j<kCapacity;j+=kThreads) cache.remember(study,row,j);
#else
        for (int j=t;j<kCapacity;j+=kThreads) remember_balance(study,row,j);
#endif
        const int active=kCapacity-vacancies+n;
        // The three environmental census fields are never read inside a
        // transition. Recount only at a visible boundary or extinction.
        if (step+1==steps || !active) {
#ifdef STREAM_CACHE
            for (int j=t;j<kCapacity;j+=kThreads) cache.flush<Developing>(study,j);
#endif
            finalize_tick_parallel(row,summaries);
            return;
        }
        if (!t) {
            h[kActiveCount]=active;
            ++h[kTicksCompleted];
            h[kNextAbsoluteTick]=tick+1;
        }
        __syncthreads();
    }
}
} // namespace
