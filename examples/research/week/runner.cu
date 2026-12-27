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
#define EIEL_W32_WEEK
#include "../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu"
#undef EIEL_W32_WEEK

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
        throw std::invalid_argument("usage: runner [--k 1..64 [--follow]] < cases.csv");
    int k = 0;
    const std::string_view text(argv[2]);
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), k);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() ||
        k < 1 || k > 64)
        throw std::invalid_argument("expected an integer K in [1,64]");
    return k;
}

void batch(const std::vector<Case>& cases, int k, bool follow) {
    if (cases.empty() || cases.size() > 8192)
        throw std::invalid_argument("batch requires 1..8192 worlds");
    const auto horizon = [](const Case& c) { return std::int64_t(c.prefix) + c.ticks; };
    const std::int64_t total = horizon(cases.front());
    for (const auto& c : cases) {
        if (total <= 0 || horizon(c) != total)
            throw std::invalid_argument("worlds must have the same positive total ticks");
        if (follow && c.ticks != cases.front().ticks)
            throw std::invalid_argument("follow requires matching prefixes and ticks");
    }

    // No K-sized event tensor. The optimized transition writes counters
    // and calls week_birth/engine hooks in situ. The dense and sparse event
    // sinks are both null, and zero stride disables clearing the dense array.
    const std::size_t n = cases.size();
    DeviceBuffer<std::uint8_t> states(n * row_bytes);
    DeviceBuffer<Overlay> studies(n);
    DeviceBuffer<std::int32_t> event_counts(n);

    // Stage a bounded slab on the host even at the largest device widths.
    const std::size_t slab = std::min<std::size_t>(64, n);
    std::vector<std::uint8_t> rows(slab * row_bytes);
    std::vector<Overlay> overlays(slab);
    for (std::size_t base = 0; base < n; base += slab) {
        const auto count = std::min(n - base, slab);
        for (std::size_t i = 0; i < count; ++i) {
            overlays[i] = Overlay{};
            make_world(cases[base + i], rows.data() + i * row_bytes, &overlays[i]);
        }
        states.upload(base * row_bytes, rows.data(), count * row_bytes);
        studies.upload(base, overlays.data(), count);
    }

    // A follow-up continues the same GPU allocation. Only the validator's
    // local copy gets a longer horizon so the held-out switch stays fixed.
    const int ticks = cases.front().ticks;
    const int extra = 3 * (ticks - ticks * 3 / 4);
    for (int phase = 0; phase < (follow ? 2 : 1); ++phase) {
        for (auto remaining = phase ? extra : total; remaining > 0;) {
            const int steps = static_cast<int>(std::min<std::int64_t>(remaining, k));
            advance_optimized_kernel<<<static_cast<unsigned>(n), kThreads>>>(
                states.data, row_bytes, nullptr, 0, event_counts.data,
                nullptr, 0, 0, nullptr,                    // direct sparse events
                nullptr, nullptr,                           // action trace
                nullptr, nullptr, nullptr, nullptr,          // child, parents, mutations
                nullptr, nullptr, nullptr,                  // child slot, site, count
                nullptr, 0,                                 // use W32 defaults
                nullptr, 0, nullptr, 0,                      // agent and event metrics
                nullptr, 0, nullptr, 0,                      // birth provenance
                steps, kFullCapabilityMask | kBalancedTransfer, studies.data);
            check(cudaGetLastError(), "launch W32 kernels");
            remaining -= steps;
        }
        check(cudaDeviceSynchronize(), "execute W32 kernels");

        for (std::size_t base = 0; base < n; base += slab) {
            const auto count = std::min(n - base, slab);
            states.download(base * row_bytes, rows.data(), count * row_bytes);
            studies.download(base, overlays.data(), count);
            for (std::size_t i = 0; i < count; ++i) {
                const auto* row = rows.data() + i * row_bytes;
                Overlay check = overlays[i];
                if (phase) check.item.ticks += extra;
                if (std::memcmp(&overlays[i].item, &cases[base + i], sizeof(Case)) != 0 ||
                    !validate_world(row, &check))
                    throw std::runtime_error("invalid terminal world at lane " + std::to_string(base + i));
                print_world(row, &overlays[i]);
            }
        }
    }
    if (!std::cout.flush()) throw std::runtime_error("cannot write terminal rows");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const bool follow = argc == 4 && std::string_view(argv[3]) == "--follow";
        const int k = parse_k(follow ? argc - 1 : argc, argv);
        batch(read_cases(), k, follow);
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
