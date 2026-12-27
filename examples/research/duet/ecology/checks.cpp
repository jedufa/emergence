// Deliberately small, deterministic tests. No donor replay or additional panel.
#include "ecology.hpp"

namespace {
using namespace ecology;
using Field = std::array<std::uint16_t, kSites>;

void test_conservation() {
    Field w{};
    assert(diffuse(w.data(), 4) == 0);
    w[0] = 8;
    assert(diffuse(w.data(), 4) == 8);
    for (int i = 0; i < kSites; ++i) {
        const bool adjacent = (i == 31 || i == 1 || i == 32 || i == 992);
        assert(w[i] == 2 * int(adjacent));
    }
    // A sub-threshold gradient stands still.
    const auto left = w;
    assert(diffuse(w.data(), 4) == 0 && w == left);
    w.fill(4095);
    assert(diffuse(w.data(), 4) == 0);
    for (int i = 0; i < kSites; ++i) w[i] = ((i / 32 + i % 32) & 1) * 4092;
    const auto alternating = w;
    // At divisor four, simultaneous exchange can swap the checkerboard.
    assert(diffuse(w.data(), 4) == 512 * 4092);
    for (int i = 0; i < kSites; ++i) assert(w[i] == 4092 - alternating[i]);
    diffuse(w.data(), 4);
    assert(w == alternating);
    for (int d : {4, 8, 16, 32, 64}) {
        for (int i = 0; i < kSites; ++i) w[i] = (87*i + 271*i*i) % 4096;
        const int mass = std::accumulate(w.begin(), w.end(), 0);
        for (int n = 0; n < 20; ++n) {
            diffuse(w.data(), d);
            assert(std::accumulate(w.begin(), w.end(), 0) == mass);
            assert(*std::max_element(w.begin(), w.end()) <= 4095);
        }
    }
}

void test_layouts() {
    constexpr unsigned host = 850000067;
    auto initial = std::make_unique<State>(host, Env{1,1,1,96});
    for (auto shape : {scattered, compact, pairs, squares, lines, grid, shuffled}) {
        auto z = std::make_unique<State>(*initial);
        arrange(*z, shape, host + 808001u);
        auto* occ = field<std::uint16_t>(z->w.row, kOccupancyOffset);
        auto* pos = z->w.positions();
        int edges = 0, count = 0;
        for (int i = 0; i < kSites; ++i) if (occ[i] != kEmpty) {
            assert(occ[i] < kInitialPopulation && pos[occ[i]] == i);
            ++count;
            for (int j : {2,3}) edges += occ[movement_target(i, j)] != kEmpty;
        }
        assert(count == kInitialPopulation);
        if (shape != scattered && shape != shuffled) {
            const int expected[] = {-1,480,128,256,256,0};
            assert(edges == expected[shape]);
            std::copy_n(initial->w.positions(), kInitialPopulation, pos);
            std::copy_n(field<std::uint16_t>(initial->w.row, kOccupancyOffset), kSites, occ);
        }
        assert(std::memcmp(initial->w.row, z->w.row, kStateBytes) == 0);
    }
}
}  // namespace

int main() {
    test_conservation();
    test_layouts();
}
