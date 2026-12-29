#include <cuda_runtime.h>
#include <cstdint>
#include <limits>
#include <vector>
#include "../experience/cuda/protocol.hpp"
#define EIEL_W32_DUET
#include "full_evolution_v2.cu"

namespace {
using duet::Overlay;
struct Batch {
    int capacity{};
    std::uint8_t* rows{};
    Overlay* overlays{};
    std::int64_t* controls{};
    std::int32_t* counts{};
    int last_frozen{-1};
    cudaEvent_t begin{}, end{};
    ~Batch() {
        if (rows) cudaFree(rows);
        if (overlays) cudaFree(overlays);
        if (controls) cudaFree(controls);
        if (counts) cudaFree(counts);
        if (begin) cudaEventDestroy(begin);
        if (end) cudaEventDestroy(end);
    }
};
}  // namespace

#define CHECK(expr) do { \
    cudaError_t e = (expr); \
    if (e != cudaSuccess) return cudaGetErrorString(e); \
} while (0)

extern "C" const char* allocate(Batch** out, int n) {
    Batch* b = new Batch;
    b->capacity = n;
    *out = b;
    CHECK(cudaMalloc(&b->rows, static_cast<std::size_t>(n) * row_bytes));
    CHECK(cudaMalloc(&b->overlays, static_cast<std::size_t>(n) * sizeof(Overlay)));
    CHECK(cudaMalloc(&b->controls, static_cast<std::size_t>(n) * 22 * sizeof(std::int64_t)));
    CHECK(cudaMalloc(&b->counts, static_cast<std::size_t>(n) * sizeof(std::int32_t)));
    CHECK(cudaEventCreate(&b->begin));
    CHECK(cudaEventCreate(&b->end));
    return nullptr;
}

extern "C" const char* advance_ex(
    Batch* b, int n, std::uint8_t* rows, Overlay* overlays,
    int steps, int dispatch, bool upload, bool freeze_mutations, float* times
) {
    if (!b || n < 1 || n > b->capacity || steps < 0 || dispatch < 1) {
        return "invalid CUDA batch arguments";
    }
    constexpr auto base_mask = kFullCapabilityMask | kBalancedTransfer | kSymmetricJungle;
    const auto mask = freeze_mutations ? (base_mask & ~kMutation) : base_mask;
    CHECK(cudaEventRecord(b->begin));
    const int frozen_flag = freeze_mutations ? 1 : 0;
    if (upload || b->last_frozen != frozen_flag) {
        std::vector<std::int64_t> ctrls(static_cast<std::size_t>(n) * 22);
        for (int i = 0; i < n; ++i) {
            if (!duet::validate_config(overlays[i].config)) {
                return "invalid sixrow config on CUDA upload";
            }
            if (overlays[i].config.self_connections > 1u ||
                overlays[i].config.input_mode > duet::input_external_signed_evidence ||
                overlays[i].config.growth_mode > duet::growth_silent_copy) {
                return "invalid sixrow topology/input/growth config on CUDA upload";
            }
            const auto* h = reinterpret_cast<const std::uint64_t*>(
                rows + static_cast<std::size_t>(i) * row_bytes + kHeaderOffset
            );
            auto* dst = ctrls.data() + static_cast<std::size_t>(i) * 22;
            duet::build_science_controls(overlays[i].config, h, dst);
            if (freeze_mutations) {
                dst[kScienceCapabilityMask] &= ~static_cast<std::int64_t>(kMutation);
            }
        }
        if (upload) {
            CHECK(cudaMemcpy(b->rows, rows, static_cast<std::size_t>(n) * row_bytes, cudaMemcpyHostToDevice));
            CHECK(cudaMemcpy(b->overlays, overlays, static_cast<std::size_t>(n) * sizeof(Overlay), cudaMemcpyHostToDevice));
        }
        CHECK(cudaMemcpy(b->controls, ctrls.data(), ctrls.size() * sizeof(std::int64_t), cudaMemcpyHostToDevice));
        b->last_frozen = frozen_flag;
    }
    CHECK(cudaEventRecord(b->end));
    CHECK(cudaEventSynchronize(b->end));
    CHECK(cudaEventElapsedTime(times, b->begin, b->end));
    CHECK(cudaEventRecord(b->begin));
    while (steps > 0) {
        const int k = steps < dispatch ? steps : dispatch;
        advance_optimized_kernel<<<n, kThreads>>>(
            b->rows, row_bytes, nullptr, 0, b->counts,
            nullptr, 0, 0, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            b->controls, 22, nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0,
            k, mask, b->overlays
        );
        CHECK(cudaGetLastError());
        steps -= k;
    }
    CHECK(cudaEventRecord(b->end));
    CHECK(cudaEventSynchronize(b->end));
    CHECK(cudaEventElapsedTime(times + 1, b->begin, b->end));
    CHECK(cudaEventRecord(b->begin));
    CHECK(cudaMemcpy(rows, b->rows, static_cast<std::size_t>(n) * row_bytes, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(overlays, b->overlays, static_cast<std::size_t>(n) * sizeof(Overlay), cudaMemcpyDeviceToHost));
    CHECK(cudaEventRecord(b->end));
    CHECK(cudaEventSynchronize(b->end));
    CHECK(cudaEventElapsedTime(times + 2, b->begin, b->end));
    return nullptr;
}

extern "C" const char* advance(
    Batch* b, int n, std::uint8_t* rows, Overlay* overlays,
    int steps, int dispatch, bool upload, float* times
) {
    return advance_ex(b, n, rows, overlays, steps, dispatch, upload, false, times);
}

extern "C" void release(Batch* b) { delete b; }
