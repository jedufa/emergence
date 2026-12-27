// Optional Linux/glibc regression test for the W32 study.
// Build from this directory, without CUDA or the regular CPU main:
//   g++ -std=c++20 -O3 -fno-strict-aliasing host_lanes.cpp reference.cpp -o /tmp/w32-lanes
//   /tmp/w32-lanes
//
// Run the actual optimized kernel body with 256 cooperative host contexts.
// Compare every state and overlay byte to the serial kernel at dispatch ends.
// This catches algorithm, indexing and collective-order errors. It cannot
// model device memory ordering, races between barriers, CUDA code generation,
// PCIe transfers, launch configuration limits or GPU performance. The real
// campaign must still pass separate CPU/device comparisons on the target GPU.

#ifndef __linux__
#error This development check requires Linux ucontext support
#endif
#include "protocol.hpp"
#include <ucontext.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>

namespace {
using std::max;
using std::min;
struct uint2 { std::uint32_t x, y; };
struct uint4 { std::uint32_t x, y, z, w; };
struct Coordinate { int x; };
Coordinate blockIdx{}, threadIdx{};
constexpr uint2 make_uint2(std::uint32_t x, std::uint32_t y) { return {x, y}; }
constexpr uint4 make_uint4(std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t w) {
    return {x, y, z, w};
}
constexpr std::uint32_t high_product(std::uint32_t a, std::uint32_t b) {
    return static_cast<std::uint32_t>((std::uint64_t{a} * b) >> 32);
}
constexpr int signed_dot(int a, int b, int c) {
    for (int i = 0; i < 32; i += 8)
        c += int(std::int8_t(std::uint32_t(a) >> i)) * int(std::int8_t(std::uint32_t(b) >> i));
    return c;
}
void atomicOr(std::uint32_t* p, std::uint32_t bits) { *p |= bits; }
void atomicOr(std::int32_t* p, std::uint32_t bits) { *p |= bits; }
void atomicAnd(std::uint32_t* p, std::uint32_t bits) { *p &= bits; }
void atomicMin(unsigned long long* p, unsigned long long value) { *p = min(*p, value); }

constexpr int lanes = 256;
constexpr int warp_size = 32;
enum class Wait { ready, block, shuffle, ballot, warp, done };
struct Lane {
    ucontext_t context;
    alignas(16) unsigned char stack[65536];
    Wait wait;
    std::uint64_t value, result;
    int source;
};
ucontext_t scheduler;
Lane fibers[lanes];

void suspend(Wait wait) {
    Lane& lane = fibers[threadIdx.x];
    lane.wait = wait;
    if (swapcontext(&lane.context, &scheduler)) std::abort();
}
void require_full_warp(unsigned mask) {
    if (mask != 0xffffffffu) std::abort();
}
template<typename T>
T shuffle(unsigned mask, T x, int src) {
    require_full_warp(mask);
    if (src < 0 || src >= warp_size) std::abort();
    Lane& lane = fibers[threadIdx.x];
    lane.value = x;
    lane.source = src;
    suspend(Wait::shuffle);
    return static_cast<T>(lane.result);
}
template<typename T>
T shuffle_down(unsigned mask, T x, int delta) {
    const int lane = threadIdx.x % warp_size;
    return shuffle(mask, x, lane + delta < warp_size ? lane + delta : lane);
}
unsigned ballot(unsigned mask, int pred) {
    require_full_warp(mask);
    Lane& lane = fibers[threadIdx.x];
    lane.value = pred != 0;
    suspend(Wait::ballot);
    return static_cast<unsigned>(lane.result);
}

bool waiting(int start, int count, Wait wait) {
    return std::all_of(fibers + start, fibers + start + count,
                       [wait](const Lane& lane) { return lane.wait == wait; });
}

// Gather all operands before releasing any participant. A warp with no
// assigned child may reach the next block barrier before its neighbors.
bool release_warp(int base) {
    const auto wait = fibers[base].wait;
    if (wait != Wait::warp && wait != Wait::shuffle && wait != Wait::ballot) return false;
    if (!waiting(base, warp_size, wait)) return false;
    unsigned votes = 0;
    if (wait == Wait::ballot)
        for (int lane = 0; lane < warp_size; ++lane)
            if (fibers[base + lane].value) votes |= 1u << lane;
    for (int i = base; i < base + warp_size; ++i) {
        auto& lane = fibers[i];
        if (wait == Wait::shuffle) lane.result = fibers[base + lane.source].value;
        if (wait == Wait::ballot) lane.result = votes;
        lane.wait = Wait::ready;
    }
    return true;
}

void execute(void (*entry)(), std::mt19937* rng) {
    std::array<int, lanes> order{};
    std::iota(order.begin(), order.end(), 0);
    for (auto& lane : fibers) {
        if (getcontext(&lane.context)) throw std::runtime_error("getcontext failed");
        lane.context.uc_stack.ss_sp = lane.stack;
        lane.context.uc_stack.ss_size = sizeof(lane.stack);
        lane.context.uc_stack.ss_flags = 0;
        lane.context.uc_link = &scheduler;
        lane.wait = Wait::ready;
        makecontext(&lane.context, entry, 0);
    }
    for (;;) {
        if (rng) std::shuffle(order.begin(), order.end(), *rng);
        for (int i : order) if (fibers[i].wait == Wait::ready) {
            threadIdx.x = i;
            if (swapcontext(&scheduler, &fibers[i].context))
                throw std::runtime_error("swapcontext failed");
        }
        if (waiting(0, lanes, Wait::done)) return;
        if (waiting(0, lanes, Wait::block)) {
            for (auto& lane : fibers) lane.wait = Wait::ready;
        } else {
            bool progress = false;
            for (int base = 0; base < lanes; base += warp_size)
                progress |= release_warp(base);
            if (!progress) throw std::runtime_error("unmatched collective");
        }
    }
}
}  // namespace

#define EIEL_W32_WEEK
#define __device__
#define __global__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)
#define __threadfence() ((void)0)
#define __threadfence_block() ((void)0)
#define __syncthreads() suspend(Wait::block)
#define __syncwarp(mask) (require_full_warp(mask), suspend(Wait::warp))
#define __shfl_sync shuffle
#define __shfl_down_sync shuffle_down
#define __ballot_sync ballot
#define __popc std::popcount
#define __umulhi high_product
#define __dp4a signed_dot
#include "../../../engine/perf/cuda_full_evolution_v2/native/full_evolution_v2.cu"
#undef EIEL_W32_WEEK
#undef __device__
#undef __global__
#undef __forceinline__
#undef __shared__
#undef __launch_bounds__
#undef __threadfence
#undef __threadfence_block
#undef __syncthreads
#undef __syncwarp
#undef __shfl_sync
#undef __shfl_down_sync
#undef __ballot_sync
#undef __popc
#undef __umulhi
#undef __dp4a

namespace {
static_assert(kThreads == lanes && kWarpSize == warp_size);
constexpr auto mask = kFullCapabilityMask | kBalancedTransfer;
constexpr int width = 16;
alignas(64) std::uint8_t states[width * row_bytes];
Overlay studies[width];
std::int32_t counts[width];
int steps;

void launch() {
    advance_optimized_kernel(
        states, row_bytes, nullptr, 0, counts, nullptr, 0, 0, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0, nullptr, 0, steps, mask, studies);
    fibers[threadIdx.x].wait = Wait::done;
}

void compare(const Case& item, int lane, int k, unsigned order_seed) {
    std::mt19937 rng(order_seed);
    alignas(64) std::uint8_t expected[row_bytes];
    alignas(64) std::uint8_t scratch[kReferenceScratchBytes]{};
    LifecycleEventRow events[kEventRowsPerTick]{};
    std::int32_t count{};
    Overlay reference{};
    make_world(item, expected, &reference);
    auto* row = states + lane * row_bytes;
    std::memcpy(row, expected, row_bytes);
    studies[lane] = reference;
    const int total = item.prefix + item.ticks;
    for (int t = 0; t < total; t += steps) {
        steps = min(total - t, k);
        blockIdx.x = lane;
        execute(launch, order_seed ? &rng : nullptr);
        blockIdx.x = threadIdx.x = 0;
        for (int i = 0; i < steps; ++i)
            advance_reference_kernel(expected, row_bytes, scratch, sizeof(scratch), events,
                                     kEventRowsPerTick, &count, 1, mask, &reference);
        if (std::memcmp(expected, row, row_bytes) ||
            std::memcmp(&reference, &studies[lane], sizeof(reference)))
            throw std::runtime_error("mismatch at tick " + std::to_string(t + steps) +
                                     ", arm " + std::to_string(item.arm) +
                                     ", K " + std::to_string(k));
    }
    if (!validate_world(row, &studies[lane])) throw std::runtime_error("invalid terminal state");
}
}  // namespace

int main() try {
    for (int arm = 0; arm < width; ++arm) {
        const Case c{120000001, arm, 2, 100, 0, 23, 33};
        compare(c, arm, 1, 0);
        compare(c, width - 1 - arm, 8, 123);
        compare({120000002, arm, 4, 1430, 10, 0, 129}, arm, 64, 411);
    }
    compare({120000003, 8, 4, 270, 0, 401, 626}, 1, 32, 111);
    compare({120000004, 6, 8, 190, 20, 401, 626}, 5, 32, 111);
    std::cout << "50 host comparisons passed. CUDA device verification remains separate.\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
