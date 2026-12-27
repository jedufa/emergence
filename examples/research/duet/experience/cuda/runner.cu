// Standalone W32 batch. One CUDA block advances a whole world. Device
// allocations survive all K-tick dispatches in the batch, including the tail.
// The CPU initializer and reporter are linked from reference.cpp.
#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "protocol.hpp"
#define EIEL_W32_DUET
#include "../../../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu"
#undef EIEL_W32_DUET
#include "dispatch.hpp"
using duet::Overlay;

namespace {
static_assert(row_bytes == kStateBytes);
static_assert(std::is_trivially_copyable_v<Overlay>);
static_assert(row_bytes + sizeof(Overlay) + sizeof(std::int32_t) <= 512 * 1024,
              "device state exceeds the campaign memory budget per lane");

struct DeviceError : std::runtime_error {
    cudaError_t code;
    DeviceError(cudaError_t result, const char* operation)
        : std::runtime_error(std::string(operation) + " failed: " +
                             cudaGetErrorString(result)), code(result) {}
};

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) throw DeviceError(result, operation);
}

template<class T>
struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(std::size_t count) {
        check(cudaMalloc(&data, count * sizeof(T)), "allocate device buffer");
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(data); }

    void upload(std::size_t offset, const T* source, std::size_t count) {
        check(cudaMemcpy(data + offset, source, count * sizeof(T), cudaMemcpyHostToDevice),
              "upload initial state");
    }
    void download(std::size_t offset, T* dest, std::size_t count) const {
        check(cudaMemcpy(dest, data + offset, count * sizeof(T), cudaMemcpyDeviceToHost),
              "read final state");
    }
};

int parse_k(int argc, char** argv) {
    if (argc == 1) return 8;
    if (argc != 3 || std::string_view(argv[1]) != "--k")
        throw std::invalid_argument("usage: runner [--k 1..64] < plan.txt");
    int k = 0;
    const std::string_view text(argv[2]);
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), k);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        k < 1 || k > 64)
        throw std::invalid_argument("expected an integer K in [1,64]");
    return k;
}


void batch(const std::vector<Case>& cases,int k) {
    const std::size_t n=cases.size();
    DeviceBuffer<std::uint8_t> states(n*row_bytes);
    DeviceBuffer<Overlay> studies(n);
    DeviceBuffer<std::int32_t> event_counts(n);
    const std::size_t slab=std::min<std::size_t>(64,n);
    std::vector<std::uint8_t> rows(slab*row_bytes);
    std::vector<Overlay> overlays(slab);
    for (std::size_t base=0;base<n;base+=slab) {
        const auto count=std::min(n-base,slab);
        std::memset(overlays.data(),0,sizeof(Overlay)*count);
        for (std::size_t i=0;i<count;++i) {
            overlays[i].item=cases[base+i];
            make_row(cases[base+i],rows.data()+i*row_bytes);
        }
        states.upload(base*row_bytes,rows.data(),count*row_bytes);
        studies.upload(base,overlays.data(),count);
    }
    // No K-sized event sink. The per-world counters and marks live on device
    // through all launches. Each phase has a separate (possibly short) tail.
    constexpr auto mask=kFullCapabilityMask|kBalancedTransfer|kSymmetricJungle;
    for (int phase=0;phase<2;++phase) {
        if (phase) {
            fork_worlds<<<static_cast<unsigned>(n),kThreads>>>(states.data,studies.data);
            check(cudaGetLastError(),"launch memory intervention");
        }
        int remaining=phase ? cases[0].ticks : cases[0].prefix;
        while (remaining>0) {
            const int steps=std::min(remaining,k);
            advance_optimized_kernel<<<static_cast<unsigned>(n), kThreads>>>(
                states.data, row_bytes, nullptr, 0, event_counts.data,
                nullptr, 0, 0, nullptr,                    // direct sparse events
                nullptr, nullptr,                           // action trace
                nullptr, nullptr, nullptr, nullptr,          // child, parents, mutations
                nullptr, nullptr, nullptr,                  // child slot, site, count
                nullptr, 0,                                 // use W32 defaults
                nullptr, 0, nullptr, 0,                      // agent and event metrics
                nullptr, 0, nullptr, 0,                      // birth provenance
                steps, phase ? mask & ~kMutation : mask, studies.data);
            check(cudaGetLastError(), "launch W32 kernels");
            remaining -= steps;
        }

    }
    check(cudaDeviceSynchronize(),"execute W32 kernels");
    for (std::size_t base=0;base<n;base+=slab) {
        const auto count=std::min(n-base,slab);
        states.download(base*row_bytes,rows.data(),count*row_bytes);
        studies.download(base,overlays.data(),count);
        for (std::size_t i=0;i<count;++i)
            report(cases[base+i],rows.data()+i*row_bytes,&overlays[i],sizeof(Overlay));
    }
    if (!std::cout.flush()) throw std::runtime_error("cannot write terminal rows");
}
}
int main(int argc,char** argv) {
    try {
        const int k=parse_k(argc,argv);
        batch(read_cases(),k);
        return 0;
    } catch (const DeviceError& e) {
        std::cerr << "CUDA: " << e.what() << '\n';
        // Allocation failures are retryable at smaller widths. Any other
        // failure invalidates the batch and must be investigated.
        return e.code == cudaErrorMemoryAllocation ? 75 : 1;
    } catch (const std::exception& e) {
        std::cerr << "runner: " << e.what() << '\n';
        return 1;
    }
}
