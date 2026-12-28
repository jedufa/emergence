// Development-only stand-ins for host scheduling tests. Execute CTA fibers
// in a deterministic shuffled order. No CUDA runtime, time or occupancy data.
#pragma once
#include <functional>
using cudaError_t=int;
constexpr int cudaSuccess=0,cudaErrorMemoryAllocation=75;
constexpr int cudaMemcpyDeviceToHost=0,cudaMemcpyHostToDevice=1;
int cudaMalloc(auto** p,size_t bytes) {
    *p=static_cast<std::remove_reference_t<decltype(*p)>>(std::malloc(bytes));
    return *p ? 0 : cudaErrorMemoryAllocation;
}
void cudaFree(auto* p) { std::free(p); }
const char* cudaGetErrorString(int) { return "host adapter"; }
int cudaMemcpy(void* p,const void* from,size_t bytes,int) { memcpy(p,from,bytes); return 0; }
int cudaMemset(void* p,int w,size_t bytes) { memset(p,w,bytes); return 0; }
int cudaGetLastError() { return 0; }
int cudaDeviceSynchronize() { return 0; }
int cudaMemGetInfo(size_t* available,size_t* total) { *available=*total=6ull<<30; return 0; }
std::function<void()> launch_op;
void do_block() {
    launch_op();
    fibers[threadIdx.x].wait=Wait::done;
}
void emulate(int width,auto op) {
    static std::mt19937 rng(56);
    launch_op=op;
    for (int i=0;i<width;++i) {
        blockIdx.x=i;
        execute(do_block,&rng);
    }
}
using cudaEvent_t=int;
int cudaEventCreate(int*) { return 0; }
int cudaEventDestroy(int) { return 0; }
int cudaEventRecord(int) { return 0; }
int cudaEventElapsedTime(float* t,int,int) { *t=0; return 0; }
