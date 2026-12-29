#pragma once

#include <array>
#include <cassert>
#include <cstdint>
#include <random>

// Match the bounded source distribution without relying on a standard-library
// implementation of uniform_int_distribution.
using Genome = std::uint64_t;
struct Stream {
    std::mt19937_64 gen;
    explicit Stream(Genome seed) : gen(seed) {}
    int next(int n) {
        const Genome low = ((UINT64_MAX % n) + 1) % n;
        for (;;) {
            Genome draw = gen();
            if (draw >= low) return static_cast<int>(draw % n);
        }
    }
    int sign() { return next(2) ? 1 : -1; }
};

inline bool allowed(Genome g) {
    for (int i = 0; i != 4; ++i) {
        int row = (g >> (3*i)) & 7;
        if (row == 2 || row == 5) return false;
    }
    return true;
}

struct Step {
    bool take;
    int gain;
    int next;
};
inline Step choose(Genome g, int state, int cue, int paying) {
    int column = cue+1;
    bool take = (g >> (3*state + column)) & 1;
    int gain = !take ? -1 : (cue == paying ? 6 : -10);
    int offset = 12 + 12*state + 4*column + (gain > 0 ? 2 : 0);
    return {take, gain, int((g >> offset) & 3)};
}
