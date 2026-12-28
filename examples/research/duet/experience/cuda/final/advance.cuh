// Fixed 32x32 Duet protocol. Every launch restores all observable bytes.
// Each CTA owns one world. No interaction between blocks.
#pragma once
#include "../stream/weather.cuh"
#include "board.cuh"
#include "hot.cuh"
#include "frame.cuh"
#include "policy.cuh"
#include "effects.cuh"
#include "ranks.cuh"
#include "totals.cuh"
#ifdef FINAL_BIRTH
#include "births.cuh"
#include "alleles.cuh"
#else
#include "../sprint/births.cuh"
#include "../stream/alleles.cuh"
#endif

namespace {
#if defined(FINAL_FRAME) && !defined(FINAL_BIRTH)
#error The shared agent frame requires direct parent debits
#endif
struct Workspace {
    duet_hot::Scratch hot;
#ifdef FINAL_DEVICE_BOARD
    Board board;
#endif
};
constexpr unsigned warp_all=0xffffffffu;
constexpr int words=kCapacity/kWarpSize;
static_assert(kCapacity==2*kThreads && words==16);
static_assert(kInitialPopulation+1ull+72000ull*(kCapacity/2)<0xffffffffull);

// Draw a uniform ordered sample of living agents without replacement.
// In the original forward shuffle, draw j moves element j into pick[j].
// Walk earlier moves backwards to identify which initial rank i bills.
// Draw addresses depend on i and count, never on a preceding draw.
// Use the original linear shuffle for unusually large payments.
__device__ inline void pay(duet::Overlay& s,std::int16_t* energy,uint2 key,
                           const SlotIndex& index,int bill,int count,
                           std::uint16_t* slots
#ifdef FINAL_TOTALS
                           ,Totals& totals
#endif
) {
    const int lane=int(threadIdx.x);
    if (bill<=32) {
        int rank=lane<bill ? lane+duet::pick(key,lane,count-lane) : 0;
        const int draw=rank;
        for (int j=bill-2;j>=0;--j) {
            const int pos=__shfl_sync(warp_all,draw,j);
            if (j<lane && rank==pos) rank=j;
        }
        if (lane<bill) {
            const int slot=index.at<false>(rank);
            --energy[slot];
#ifdef FINAL_TOTALS
            ++totals.paid[slot];
#else
            ++s.tally[slot].dev_paid;
#endif
        }
    } else {
        int n=0;
        for (int w=0;w<words;++w) {
            const unsigned v=index.bits[w];
            if (v&(1u<<lane)) slots[n+__popc(v&((1u<<lane)-1))]=32*w+lane;
            n+=__popc(v);
        }
        __syncwarp(warp_all);
        if (!lane) for (int i=0;i<bill;++i) {
            const int k=i+duet::pick(key,i,count-i);
            const int slot=slots[k];
            slots[k]=slots[i];
            --energy[slot];
#ifdef FINAL_TOTALS
            ++totals.paid[slot];
#else
            ++s.tally[slot].dev_paid;
#endif
        }
    }
}

#ifndef SPRINT_MIN_BLOCKS
#define SPRINT_MIN_BLOCKS 3
#endif
static_assert(kInitialPopulation+1ull+72000ull*kThreads<(1ull<<25));
static_assert(kCapacity==512 && kSites==1024 && kEmpty==65535);

template<bool Developing>
__global__ __launch_bounds__(kThreads,SPRINT_MIN_BLOCKS) void sprint_advance(
    std::uint8_t* rows,duet::Overlay* studies,int steps,
    const std::uint16_t* __restrict__ weather,const WeatherIndex* mapping,unsigned first,
    Workspace* work
) {
    auto& study=studies[blockIdx.x];
    auto& hot=work[blockIdx.x].hot;
    auto* row=rows+std::size_t(blockIdx.x)*row_bytes;
    auto* h=field<std::uint64_t>(row,kHeaderOffset);
#ifdef FINAL_FRAME
    __shared__ Frame frame;
#else
    Frame frame(row);
#endif
    auto* pos=frame.pos;
    auto* energy=frame.energy;
    auto* alive=field<std::uint32_t>(row,kAliveWordsOffset);
    const int t=threadIdx.x, lane=t&31, warp=t>>5;
    if (h[kStatus] || !h[kActiveCount]) return;
    const auto group=mapping[blockIdx.x].group;
    if (h[kWorldUid]!=1 || h[kRngKey]!=mapping[group].seed || h[kNextAbsoluteTick]!=first ||
        steps<1 || steps>64 || h[kNextAbsoluteTick]+steps>72000 || !h[kNextAgentId] ||
        h[kNextAgentId]+std::uint64_t(steps)*kThreads>=(1u<<25)) {
        // Uniform failure branch. Finish the status reads in all warps.
        __syncthreads();
        if (!t) h[kStatus]=2;
        return;
    }
    // Shared lifetimes overlap only across block barriers. winner also
    // stores ordered births and the final reduction. Tickets later hold
    // unsorted leader-site pairs and their UIDs (at most 256 of each).
    __shared__ unsigned winner[kSites],attacks[kSites/32];
#ifdef FINAL_REUSE
    auto* tickets=winner;
#else
    __shared__ unsigned tickets[kCapacity];
#endif
    __shared__ std::uint16_t mates[kCapacity],mutations[kThreads];
    __shared__ int bills[kWarpsPerBlock],hits,vacancies;
    __shared__ std::uint64_t counters[kWarpsPerBlock];
    __shared__ SlotIndex index;
#ifdef FINAL_TOTALS
    __shared__ Totals totals;
    totals.begin(h,t);
#endif
#ifdef FINAL_LOCAL_OCC
    __shared__ std::uint16_t occ[kSites];
#else
    auto* occ=field<std::uint16_t>(row,kOccupancyOffset);
#endif
#ifdef FINAL_DEVICE_BOARD
    auto& board=work[blockIdx.x].board;
#else
    __shared__ Board board;
#endif
#ifdef FINAL_MIX
    __shared__ Working::Common common;
    Working cache{common.x,common.y};
#elif defined(FINAL_PRIVATE)
    Working cache;
#else
    __shared__ Working cache;
#endif
    Policy weights;
#if defined(FINAL_ROLL) && SPRINT_MIN_BLOCKS == 4
    #pragma unroll 1
#else
    #pragma unroll
#endif
    for (int r=0;r<2;++r) {
        const int j=t+r*kThreads;
        frame.load(row,j);
        cache.load(study.agent[j].net,j);
        weights.load(row,j,r);
        if (is_alive(alive,j)) hot.load(study,j,first);
    }
#ifdef FINAL_SPOIL
    __shared__ std::uint16_t risk[kSites];
#endif
    #pragma unroll 1
    for (int i=t;i<kSites;i+=kThreads) {
#ifdef FINAL_SPOIL
        risk[i]=Spoilage::prepare(Developing ? study.item.seed : study.item.field,
                                   i,first,Developing ? 144 : 384);
#endif
        board.put(i,Cell::read(row,i,first));
#ifdef FINAL_LOCAL_OCC
        occ[i]=field<std::uint16_t>(row,kOccupancyOffset)[i];
#endif
    }
    __syncthreads();
    for (int step=0;step<steps;++step) {
        const unsigned tick=first+step;
        const auto key=rng_tick_key_values(study.item.seed,1u,tick);
        index.build<false>(alive,t);
        if (t<kSites/32) attacks[t]=0;
        unsigned trash0=0,trash1=0;
        #pragma unroll
        for (int r=0;r<4;++r) {
            const int i=t+r*kThreads;
            (r<2 ? trash0 : trash1)|=unsigned(board.diffuse(i))<<(16*(r&1));
            winner[i]=0xffffffffu;
        }
        // Every old waste value has been consumed before its writer runs.
        __syncthreads();
        std::uint64_t deltas=0;
        #pragma unroll 1
        for (int r=0;r<4;++r) {
            const int i=t+r*kThreads;
            Cell cell=board.get(i);
            deltas+=cell.step(((r<2 ? trash0 : trash1)>>(16*(r&1)))&65535u,weather[(group*steps+step)*kSites+i]);
            board.put(i,cell);
        }
        __syncthreads();
        unsigned targets=0,decisions=0;
        int owed=0;
#ifdef FINAL_PIN
        #pragma unroll
#else
        #pragma unroll 1
#endif
        for (int r=0;r<2;++r) {
            const int j=t+r*kThreads;
            unsigned target=kEmpty;
            if (is_alive(index.bits,j)) {
                const auto state=cache.get(j);
                const auto cell=board.get(pos[j]);
                const int a=decide<Developing>(study,row,j,frame,cache,state,hot,tick,weights,cell,occ,r);
                const int intake=hot.observe(study,j,a,tick,Developing,cell.resource(),pos[j],frame.gain(j)
#ifdef FINAL_SPOIL
                    ,risk,first
#endif
                );
                decisions|=unsigned(a|((intake+7)<<3))<<(8*r);
                const unsigned width=state.width();
                if (width && (counter_rng32(key,0x71d2c0u,frame.uid(j),0,0)&127u)<width) {
                    if (Developing) ++owed;
                    else {
                        --energy[j];
#ifdef FINAL_TOTALS
                        ++totals.paid[j];
#else
                        ++study.tally[j].paid;
#endif
                    }
                }
                if (a>=1 && a<=4) {
                    const auto dst=movement_target(pos[j],a);
                    if (occ[dst]==kEmpty) {
                        target=dst;
                        atomicMin(winner+dst,frame.uid(j));
                    }
                } else if (a==6) {
                    const unsigned dst=movement_target(pos[j],2);
                    atomicOr(attacks+(dst>>5),1u<<(dst&31));
                }
            }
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
#ifdef FINAL_TOTALS
            if (bill) pay(study,energy,key,index,bill,int(totals.population),mates,totals);
#else
            if (bill) pay(study,energy,key,index,bill,int(h[kActiveCount]),mates);
#endif
        }
        #pragma unroll 1
        for (int r=0;r<2;++r) {
            const int j=t+r*kThreads;
            const auto dst=(targets>>(16*r))&65535u;
            if (dst!=kEmpty && winner[dst]==frame.uid(j)) {
                occ[pos[j]]=kEmpty;
                occ[dst]=j;
                pos[j]=dst;
            }
        }
        __syncthreads();
#ifdef FINAL_REUSE
        // Every live UID uses <=25 bits. Mark the first half during effects
        // and initialize the upper half to losers. After the mate barrier
        // any nursery bid wins over either value. No ticket reads remain.
        for (int i=t+kCapacity;i<kSites;i+=kThreads) winner[i]=0xffffffffu;
#else
        for (int i=t;i<kSites;i+=kThreads) winner[i]=0xffffffffu;
#endif
        if (!t) hits=0;
        #pragma unroll 1
        for (int r=0;r<2;++r) {
            const int j=t+r*kThreads;
            const unsigned v=(decisions>>(8*r))&255u;
            unsigned ticket=0;
            if (is_alive(index.bits,j))
                deltas+=effects(row,frame,board,occ,attacks,ticket,j,v&7,int(v>>3)-7,tick);
#ifdef FINAL_REUSE
            tickets[j]=ticket|(1u<<30);
#else
            tickets[j]=ticket;
#endif
        }
        for (int d=16;d;d>>=1) deltas+=__shfl_down_sync(warp_all,deltas,d);
        if (!lane) counters[warp]=deltas;
        __syncthreads();
        // Reuse only the prefix sums for free ranks. The original
        // live mask remains intact through final slot bookkeeping.
        index.build<true>(alive,t);
        if (t<5) {
            unsigned total=0;
            for (int w=0;w<kWarpsPerBlock;++w) total+=(counters[w]>>(8*t))&255u;
            if (t==4) {
#ifdef FINAL_TOTALS
                totals.deaths+=total;
                vacancies=kCapacity-int(totals.population)+int(total);
            } else totals.environment[t]+=total;
#else
                h[kDeathCount]+=total;
                vacancies=kCapacity-int(h[kActiveCount])+int(total);
            } else h[kPatchCounter+t]+=total;
#endif
        }
        for (int j=t;j<kCapacity;j+=kThreads) mates[j]=mate(j,pos,occ,tickets);
        __syncthreads();
        unsigned sites=0;
        #pragma unroll 1
        for (int r=0;r<2;++r) {
            const int j=t+r*kThreads;
            const auto m=mates[j];
            unsigned site=kEmpty;
#ifdef FINAL_REUSE
            if (vacancies && m!=kEmpty && mates[m]==j && frame.uid(j)<frame.uid(m)) {
                site=nursery(j,m,pos,occ);
                if (site!=kEmpty) atomicMin(winner+site,frame.uid(j));
#else
            if (vacancies && m!=kEmpty && mates[m]==j &&
                (tickets[j]&0x7fffffffu)<(tickets[m]&0x7fffffffu)) {
                site=nursery(j,m,pos,occ);
                if (site!=kEmpty) atomicMin(winner+site,tickets[j]&0x7fffffffu);
#endif
            }
            sites|=site<<(16*r);
        }
        __syncthreads();
#ifdef FINAL_REUSE
        unsigned destinations=0;
#endif
        // Each mutually chosen pair has
        // exactly one leader. The append order never determines a birth.
        #pragma unroll 1
        for (int r=0;r<2;++r) {
            const int j=t+r*kThreads;
            const unsigned site=(sites>>(16*r))&65535u;
            if (site!=kEmpty && winner[site]==frame.uid(j)) {
                const int idx=atomicAdd(&hits,1);
#ifdef FINAL_REUSE
                destinations|=unsigned(idx+1)<<(16*r);
#else
                tickets[idx]=(site<<9)|j;
                tickets[idx+kThreads]=frame.uid(j);
#endif
            }
        }
        __syncthreads();
        const int n=min(hits,vacancies);
        if (n) {
#ifdef FINAL_REUSE
            // All bids have been read. Divide winner into disjoint regions
            // for sorted jobs, the action reset, and two unsorted arrays.
            // Only a tick with births pays for this extra block barrier.
            auto* queue=winner+2*kThreads;
            #pragma unroll 1
            for (int r=0;r<2;++r) {
                const int idx=int((destinations>>(16*r))&65535u)-1;
                if (idx>=0) {
                    const int j=t+r*kThreads;
                    queue[idx]=(((sites>>(16*r))&65535u)<<9)|j;
                    queue[idx+kThreads]=frame.uid(j);
                }
            }
            __syncthreads();
#else
            auto* queue=tickets;
#endif
            if (t<hits) {
                const auto uid=queue[t+kThreads];
                int rank=0;
                for (int i=0;i<hits;++i) rank+=queue[i+kThreads]<uid;
                if (rank<n) {
                    const int j=queue[t]&511u;
                    winner[rank]=queue[t]|(unsigned(index.at<true>(rank,alive))<<19);
#ifdef FINAL_BIRTH
                    constexpr int debit=15;
#else
                    constexpr int debit=30;
#endif
                    energy[j]-=debit;
                    energy[mates[j]]-=debit;
                }
            }
            __syncthreads();
            // The first 256 words now hold packed parent/site/child.
            // Reuse a disjoint region for the native action reset.
            auto* action=reinterpret_cast<std::uint8_t*>(winner+kThreads);
            for (int rank=warp;rank<n;rank+=kWarpsPerBlock) {
                const auto job=winner[rank];
                const int j=job&511u,m=mates[j],child=job>>19,site=(job>>9)&1023u;
#ifdef FINAL_TOTALS
                const auto uid=std::uint64_t(totals.next)+rank;
#else
                const auto uid=h[kNextAgentId]+rank;
#endif
#ifdef FINAL_FRAME
                if (!lane) frame.life[child]=0; // slot owner reloads the newborn after barrier
#endif
                allele_child<Developing>(row,j,m,child,site,rank,uid,tick,key,action,mutations);
#ifndef FINAL_BIRTH
                __syncwarp(warp_all);
#endif
#ifdef FINAL_LOCAL_OCC
                if (!lane) occ[site]=child;
#endif
#ifdef FINAL_BIRTH
                sprint_born(study,row,j,m,child,key,Developing,uid);
#else
                sprint_born(study,row,j,m,child,key,Developing);
#endif
            }
            // All parents, child slots and sites are disjoint. Only the
            // atomic alive bits may share words, even between warp rounds.
            __syncthreads();
            if (!t) {
                unsigned edits=0;
                for (int i=0;i<n;++i) edits+=mutations[i];
#ifdef FINAL_TOTALS
                totals.edits+=edits;
                totals.next+=n;
#else
                h[kMutationCount]+=edits;
                h[kMutationCapabilityCounter]+=edits;
                h[kBirthCount]+=n;
                h[kBirthCapabilityCounter]+=n;
                h[kNextAgentId]+=n;
                h[kRecombinationCount]+=n*kRecombinationBlocks;
                h[kRecombinationCapabilityCounter]+=n*kRecombinationBlocks;
#endif
            }
        }
#ifdef FINAL_PIN
        #pragma unroll
#else
        #pragma unroll 1
#endif
        for (int r=0;r<2;++r) {
            const int j=t+r*kThreads;
            cache.remember(study,row,frame,j,is_alive(index.bits,j),tick,hot);
#ifdef FINAL_PIN
            if (is_alive(alive,j) && !frame.age(j))
                weights.load(row,j,r);
#endif
        }
        const int active=kCapacity-vacancies+n;
        if (step+1==steps || !active) {
            #pragma unroll
            for (int j=t;j<kCapacity;j+=kThreads) {
#ifdef FINAL_TOTALS
                if (totals.paid[j]) {
                    auto& tally=study.tally[j];
                    (Developing ? tally.dev_paid : tally.paid)+=totals.paid[j];
                }
#endif
                cache.flush<Developing>(study,j);
                frame.flush(row,j);
                // Only touched slots have staged history or a death clock.
                if ((cache.get(j).c>>15)&255u) hot.flush(study,row,j,tick);
            }
            #pragma unroll 1
            for (int i=t;i<kSites;i+=kThreads) {
                board.get(i).write(row,i,tick+1);
#ifdef FINAL_LOCAL_OCC
                field<std::uint16_t>(row,kOccupancyOffset)[i]=occ[i];
#endif
            }
            // The finalizer reduces the same striped sites and then
            // synchronizes the block before publishing the clock.
#ifdef FINAL_TOTALS
            if (!t) totals.publish(h,step,tick);
#endif
            finalize_tick_parallel(row,winner);
            return;
        }
        if (!t) {
#ifdef FINAL_TOTALS
            totals.population=active;
#else
            h[kActiveCount]=active;
            ++h[kTicksCompleted];
            h[kNextAbsoluteTick]=tick+1;
#endif
        }
        __syncthreads();
    }
}
} // namespace
