#include <cuda_runtime.h>
#include <limits>
#include "../experience/cuda/protocol.hpp"
#define EIEL_W32_DUET
#include "full_evolution_v2.cu"

namespace {
using duet::Overlay;
struct Batch {
    std::uint8_t* rows{};
    Overlay* overlays{};
    std::int32_t* counts{};
    cudaEvent_t begin{}, end{};
    ~Batch() {
        if (rows) cudaFree(rows);
        if (overlays) cudaFree(overlays);
        if (counts) cudaFree(counts);
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
    }
};
}
#define CHECK(expr) do { cudaError_t e=(expr); if (e!=cudaSuccess) return cudaGetErrorString(e); } while (0)

extern "C" const char* allocate(Batch** out,int n) {
    Batch* b=new Batch;
    *out=b;
    CHECK(cudaMalloc(&b->rows,n*row_bytes));
    CHECK(cudaMalloc(&b->overlays,n*sizeof(Overlay)));
    CHECK(cudaMalloc(&b->counts,n*sizeof(int)));
    CHECK(cudaEventCreate(&b->begin));
    CHECK(cudaEventCreate(&b->end));
    return nullptr;
}

extern "C" const char* advance(Batch* b,int n,std::uint8_t* rows,Overlay* overlays,
                               int steps,int dispatch,bool upload,float* times) {
    constexpr auto mask=kFullCapabilityMask|kBalancedTransfer|kSymmetricJungle;
    CHECK(cudaEventRecord(b->begin));
    if (upload) {
        CHECK(cudaMemcpy(b->rows,rows,n*row_bytes,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(b->overlays,overlays,n*sizeof(Overlay),cudaMemcpyHostToDevice));
    }
    CHECK(cudaEventRecord(b->end));
    CHECK(cudaEventSynchronize(b->end));
    CHECK(cudaEventElapsedTime(times,b->begin,b->end));
    CHECK(cudaEventRecord(b->begin));
    while (steps>0) {
        const int k=steps<dispatch ? steps : dispatch;
        advance_optimized_kernel<<<n,kThreads>>>(
            b->rows,row_bytes,nullptr,0,b->counts,
            nullptr,0,0,nullptr,nullptr,nullptr,
            nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
            nullptr,0,nullptr,0,nullptr,0,nullptr,0,nullptr,0,k,mask,b->overlays);
        CHECK(cudaGetLastError());
        steps-=k;
    }
    CHECK(cudaEventRecord(b->end));
    CHECK(cudaEventSynchronize(b->end));
    CHECK(cudaEventElapsedTime(times+1,b->begin,b->end));
    CHECK(cudaEventRecord(b->begin));
    CHECK(cudaMemcpy(rows,b->rows,n*row_bytes,cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(overlays,b->overlays,n*sizeof(Overlay),cudaMemcpyDeviceToHost));
    CHECK(cudaEventRecord(b->end));
    CHECK(cudaEventSynchronize(b->end));
    CHECK(cudaEventElapsedTime(times+2,b->begin,b->end));
    return nullptr;
}
extern "C" void release(Batch* b) { delete b; }
