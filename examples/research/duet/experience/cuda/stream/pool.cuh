// Pool kernels share the original native row, overlay and output format.
// The layout is canonical except between the optional two allele transforms.
#pragma once
namespace {
struct Summary {
    unsigned tick, active, status;
};
struct Exchange { unsigned low, high; };
constexpr std::size_t per_lane = row_bytes + sizeof(duet::Overlay) +
    sizeof(Copy) + sizeof(Summary) + sizeof(Exchange) +
    sizeof(std::int64_t)*(1+kScienceWorldControlWidthV1);
static_assert(sizeof(duet::Overlay)==236592 && per_lane==502300);

// initialize_kernel accepts a different seed per world via science controls.
// Match make_row's scalar seed, common world UID and zero initial tick.
__global__ void prepare_keys(const Copy* plan, std::int64_t* uid, std::int64_t* controls) {
    const unsigned i=blockIdx.x;
    const unsigned field=threadIdx.x;
    if (!field) uid[i]=1;
    if (field<kScienceWorldControlWidthV1) {
        const auto seed=plan[i].item.seed;
        const bool seeded=field==kScienceSeedInitialization || field==kScienceSeedEcology ||
                          field==kScienceSeedPolicy;
        controls[i*kScienceWorldControlWidthV1+field]=seeded ? seed :
                                                      (field==kScienceSeedTaskEnvironment);
    }
}

__global__ void finish_founders(std::uint8_t* rows,duet::Overlay* studies,const Copy* plan) {
    const unsigned i=blockIdx.x;
    const auto item=plan[i].item;
    if (!threadIdx.x) studies[i].item=item;
    auto* row=rows+std::size_t(i)*row_bytes;
    auto* genes=field<std::int8_t>(row,kPolicyAllelesOffset);
    const int j=threadIdx.x;
    static_assert(kInitialPopulation==kThreads);
    field<std::int16_t>(row,kEnergyOffset)[j]=30;
    const int family=j/2+(j%2 ? 128 : 0);
    #pragma unroll 1
    for (int l=0;l<kPolicyLoci;++l) {
        const auto v=counter_rng32({item.seed,1u},0x71d2e2u,family,l,0);
        const int allele=l/kActions==14 ? 0 : int(v%5)-2;
        for (int a=0;a<2;++a) genes[policy_allele_index(a,l,j)]=allele;
    }
    express_genome(row,j);
}

__global__ void summarize(const std::uint8_t* rows, Summary* summary,int n) {
    const int j=blockIdx.x*kThreads+threadIdx.x;
    if (j>=n) return;
    const auto* h=field<std::uint64_t>(rows+std::size_t(j)*row_bytes,kHeaderOffset);
    summary[j]={unsigned(h[kNextAbsoluteTick]),unsigned(h[kActiveCount]),
                unsigned(h[kStatus]!=0 || h[kNextAbsoluteTick]!=h[kTicksCompleted] ||
                         h[kNextAbsoluteTick]>72000 || h[kActiveCount]>kCapacity)};
}

__device__ inline void exchange_words(std::uint8_t* a,std::uint8_t* b,unsigned bytes) {
    for (unsigned j=8*threadIdx.x;j<bytes;j+=8*kThreads) {
        std::uint64_t x,y;
        memcpy(&x,a+j,8);
        memcpy(&y,b+j,8);
        memcpy(b+j,&x,8);
        memcpy(a+j,&y,8);
    }
}

// Only exchange a dead lane below the cut with a live lane above it. Each
// location belongs to at most one pair. This needs no second copy of the pool.
__global__ void compact(std::uint8_t* rows,duet::Overlay* studies,const Exchange* swaps) {
    const auto pair=swaps[blockIdx.x];
    exchange_words(rows+std::size_t(pair.low)*row_bytes,
                   rows+std::size_t(pair.high)*row_bytes,row_bytes);
    exchange_words(reinterpret_cast<std::uint8_t*>(studies+pair.low),
                   reinterpret_cast<std::uint8_t*>(studies+pair.high),sizeof(duet::Overlay));
}
} // namespace
