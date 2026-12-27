// Fixed-width launch protocol. Unsigned 32-bit origin and food keys are independent.
#pragma once
#include <cstdint>
#include <vector>

constexpr int row_bytes=265472;
struct Case {
    std::uint32_t seed,mode,law,intervention,field,prefix,ticks;
};
static_assert(sizeof(Case)==28);
std::vector<Case> read_cases();
void make_row(Case c,std::uint8_t* row);
void report(Case c,const std::uint8_t* row,const void* study,std::size_t bytes);
