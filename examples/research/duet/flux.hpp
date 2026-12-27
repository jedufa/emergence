#pragma once
#include "model.hpp"

namespace {
namespace ecology {
// One exchange per undirected edge, computed from the same pre-step field.
// C++ division truncates toward zero, so a transfer cannot reverse sign.
inline long diffuse(std::uint16_t* waste, int divisor) {
    assert(divisor >= 4);
    int change[kSites]{};
    long transferred = 0;
    for (int site = 0; site < kSites; ++site) {
        for (int direction : {2, 3}) {
            const int next = movement_target(site, direction);
            const int flux = (int(waste[site]) - int(waste[next])) / divisor;
            change[site] -= flux;
            change[next] += flux;
            transferred += std::abs(flux);
        }
    }
    int balance = 0;
    for (int site = 0; site < kSites; ++site) {
        const int value = waste[site] + change[site];
        assert(0 <= value && value <= 4095);
        waste[site] = std::uint16_t(value);
        balance += change[site];
    }
    assert(balance == 0);
    return transferred;
}
}  // namespace ecology
}  // namespace
