#pragma once
namespace {
// Keep the block's running totals on chip. They are observed externally only
// at launch boundaries. For K <= 64 the busiest slot pays at most 64 times,
// including past occupants. Even 64 * 256 births fit in an unsigned int.
struct Totals {
    unsigned population,next,edits,deaths,environment[4];
    std::uint8_t paid[kCapacity];

    __device__ void begin(const std::uint64_t* h,int t) {
        if (!t) {
            population=h[kActiveCount];
            next=h[kNextAgentId];
            edits=deaths=0;
            for (int i=0;i<4;++i) environment[i]=0;
        }
        for (int j=t;j<kCapacity;j+=kThreads) paid[j]=0;
    }
    __device__ void publish(std::uint64_t* h,unsigned step,unsigned tick) const {
        const auto born=next-h[kNextAgentId];
        h[kNextAgentId]=next;
        h[kDeathCount]+=deaths;
        h[kBirthCount]+=born;
        h[kBirthCapabilityCounter]+=born;
        h[kMutationCount]+=edits;
        h[kMutationCapabilityCounter]+=edits;
        h[kRecombinationCount]+=born*kRecombinationBlocks;
        h[kRecombinationCapabilityCounter]+=born*kRecombinationBlocks;
        for (int i=0;i<4;++i) h[kPatchCounter+i]+=environment[i];
        // finalize_tick_parallel publishes active count and the last tick.
        h[kTicksCompleted]+=step;
        h[kNextAbsoluteTick]=tick;
    }
};
static_assert(sizeof(Totals)==544);
}
