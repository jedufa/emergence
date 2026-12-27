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

#include "protocol.hpp"
#define EIEL_W32_WEEK
#include "../w32_host_lanes.hpp"
#undef EIEL_W32_WEEK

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
