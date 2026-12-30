// Single-world, little-endian host adapter for the revision 2 W32 serial kernel.
// Run every virtual lane of one initialization stage before the next stage.
#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace {
static_assert(std::endian::native == std::endian::little);
using std::max;
using std::min;
struct uint2 { std::uint32_t x, y; };
struct uint4 { std::uint32_t x, y, z, w; };
struct Index { int x; };
constexpr Index blockIdx{0}, threadIdx{0};
constexpr uint2 make_uint2(std::uint32_t x, std::uint32_t y) { return {x, y}; }
constexpr uint4 make_uint4(std::uint32_t x, std::uint32_t y, std::uint32_t z, std::uint32_t w) {
    return {x, y, z, w};
}
constexpr std::uint32_t high_product(std::uint32_t a, std::uint32_t b) {
    return static_cast<std::uint32_t>((std::uint64_t{a} * b) >> 32);
}
constexpr int signed_dot(int a, int b, int c) {
    for (int i = 0; i < 32; i += 8) {
        c += int(std::int8_t(std::uint32_t(a) >> i)) * int(std::int8_t(std::uint32_t(b) >> i));
    }
    return c;
}
void atomicOr(std::uint32_t* p, std::uint32_t bits) { *p |= bits; }
void atomicAnd(std::uint32_t* p, std::uint32_t bits) { *p &= bits; }
}  // namespace

#define EIEL_W32_SERIAL_HOST
#define __device__
#define __global__
#define __forceinline__ inline
#define __syncthreads() ((void)0)
#define __threadfence() ((void)0)
#define __threadfence_block() ((void)0)
#define __umulhi high_product
#define __dp4a signed_dot
#include "full_evolution_v2_rev2.cu"
#undef __dp4a
#undef __umulhi
#undef __threadfence_block
#undef __threadfence
#undef __syncthreads
#undef __forceinline__
#undef __global__
#undef __device__
#undef EIEL_W32_SERIAL_HOST
