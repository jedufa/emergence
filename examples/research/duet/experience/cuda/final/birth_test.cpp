// Standalone differential test for warp inheritance. No world transitions.
// c++ -std=c++20 -O2 birth_test.cpp -o /tmp/birth-test && /tmp/birth-test
#include "../protocol.hpp"
#define EIEL_W32_DUET
#include "../../../../w32_host_lanes.hpp"
#undef EIEL_W32_DUET
#include <cstddef>
#define __host__
#define __device__
#define __forceinline__ inline
#define __syncwarp(mask) (require_full_warp(mask), suspend(Wait::warp))
#define __shfl_sync shuffle
#define __shfl_down_sync shuffle_down
#define __ballot_sync ballot
#define __popc std::popcount
#define __umulhi high_product
#define __global__
#define __shared__ static
#define __syncthreads() suspend(Wait::block)
#include "births.cuh"
#include "alleles.cuh"

namespace {
duet::Overlay after{};
alignas(64) std::uint8_t row[row_bytes]{};
uint2 key;
bool dev;
std::uint64_t child_ids[8];
std::uint16_t mutations[8];
std::uint8_t actions[kCapacity];

void birth() {
    const int w=threadIdx.x/32;
    const auto uid=child_ids[w];
    allele_layout<true>(row);
    if (dev) allele_child<true>(row,w,8+w,16+w,100+w,w,uid,142,key,actions,mutations);
    else allele_child<false>(row,w,8+w,16+w,100+w,w,uid,142,key,actions,mutations);
    sprint_born(after,row,w,8+w,16+w,key,dev,uid);
    __syncthreads();
    allele_layout<false>(row);
    fibers[threadIdx.x].wait=Wait::done;
}
}

int main() {
    std::mt19937 rng(3729641),order(17027);
    static duet::Overlay oracle{};
    alignas(64) static std::uint8_t expected[row_bytes];
    std::mt19937 alleles(827834);
    unsigned edits=0;
    unsigned adds=0,placed=0,mosaics=0,changes=0;
    for (unsigned batch=0;batch<512;++batch) {
        key={unsigned(rng()),unsigned(rng())};
        dev=batch%2;
        after.item.mode=(batch/2)%3;
        after.item.law=(batch/2)%5;
        for (int j=0;j<16;++j) {
            auto& g=after.agent[j].genes;
            g.reset();
            for (auto& pair:g.silent) for (auto& n:pair) n=rng()%7;
            for (auto& s:g.copy) {
                s.size=rng()%7;
                s.reserved=rng()%256;
                for (int i=0;i<mem::length(s.size);++i) {
                    s.bases[i]=int(rng()%7)-3;
                    s.mark(i,(rng()&7u)==0);
                }
            }
        }
        // Exercise both arbitrary births and deliberately selected growth
        // draws. Reuse slots so genetic counts accumulate between batches.
        for (int j=16;j<24;++j) {
            auto& a=after.agent[j];
            std::memset(&a,0x55,sizeof(a));
            auto& uid=child_ids[j-16];
            uid=1000000+batch*8+j;
            if (dev && (batch&2))
                while ((counter_rng4x32(key,0x71d101u,uid,j&1,0).x&1023u)>=24) ++uid;
        }
        // Fill canonical parent planes across their full signed ranges,
        // including saturation cases and nonzero feature 14. Both the
        // edited alleles and the masked expressed weights must match.
        std::memset(row,0,sizeof(row));
        std::memset(actions,0xff,sizeof(actions));
        std::memset(mutations,0xff,sizeof(mutations));
        for (int j=0;j<16;++j) {
            field<std::uint64_t>(row,kAgentIdOffset)[j]=1000+j;
            field<std::int16_t>(row,kEnergyOffset)[j]=100;
            for (int a=0;a<2;++a) {
                for (int l=0;l<kPolicyLoci;++l)
                    field<std::int8_t>(row,kPolicyAllelesOffset)[policy_allele_index(a,l,j)]
                        =int(alleles()%255)-127;
                for (int l=0;l<kTraitLoci;++l)
                    field<std::int16_t>(row,kTraitAllelesOffset)[trait_allele_index(a,l,j)]
                        =int(alleles()%65535)-32767;
            }
        }
        oracle=after;
        std::memcpy(expected,row,sizeof(row));
        const auto mask=(kFullCapabilityMask|kBalancedTransfer|kSymmetricJungle)
            & (dev ? ~0ull : ~std::uint64_t(kMutation));
        auto* h=field<std::uint64_t>(expected,kHeaderOffset);
        unsigned delta[8];
        for (int w=0;w<8;++w) {
            const int j=w+16;
            field<std::int16_t>(row,kEnergyOffset)[w]-=15;
            field<std::int16_t>(row,kEnergyOffset)[w+8]-=15;
            field<std::int16_t>(expected,kEnergyOffset)[w]-=30;
            field<std::int16_t>(expected,kEnergyOffset)[w+8]-=30;
            field<std::uint64_t>(expected,kAgentIdOffset)[j]=child_ids[w];
            field<std::uint64_t>(expected,kParentAIdOffset)[j]=1000+w;
            field<std::uint64_t>(expected,kParentBIdOffset)[j]=1008+w;
            field<std::uint16_t>(expected,kPositionOffset)[j]=100+w;
            field<std::uint16_t>(expected,kOccupancyOffset)[100+w]=j;
            field<std::int16_t>(expected,kHealthOffset)[j]=100;
            field<std::uint64_t>(expected,kAbsoluteBirthTickOffset)[j]=142;
            set_alive(field<std::uint32_t>(expected,kAliveWordsOffset),j);
            const auto before=h[kMutationCount];
            inherit_child_genome_reference(expected,w,w+8,j,key,mask,child_ids[w]);
            delta[w]=h[kMutationCount]-before;
            edits+=delta[w];
            duet::born(oracle,expected,w,w+8,j,key,dev);
        }
        // The enclosing kernel publishes counters after all births finish.
        h[kMutationCount]=h[kMutationCapabilityCounter]=0;
        h[kRecombinationCount]=h[kRecombinationCapabilityCounter]=0;
        execute(birth,&order);
        for (int i=0;i<8;++i)
            if (mutations[i]!=delta[i] || actions[16+i])
                throw std::runtime_error("native mutation count or action mismatch");
        if (std::memcmp(row,expected,sizeof(row)))
            throw std::runtime_error("native row mismatch at batch "+std::to_string(batch));
        if (std::memcmp(&after,&oracle,sizeof(oracle)))
            throw std::runtime_error("inheritance mismatch at batch "+std::to_string(batch));
    }
    for (const auto& t:after.tally) {
        adds+=t.genetics.additions;
        placed+=t.genetics.placed;
        mosaics+=t.genetics.mosaics;
        changes+=t.genetics.point_changes;
    }
    if (!edits || !adds || !placed || !mosaics || !changes) throw std::runtime_error("insufficient coverage");
    std::cout<<"4096 inherited pairs, "<<adds<<" additions, "<<placed<<" placements, "
             <<mosaics<<" mosaics, "<<changes<<" point changes, "<<edits<<" native edits\n";
}
