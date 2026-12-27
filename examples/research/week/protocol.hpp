// ABI shared by the standalone CPU reference and CUDA launch translation units.
#pragma once
#include <cstdint>
#include <vector>

constexpr int row_bytes = 265472;
struct Case {
    int seed, arm, duration, gap, fee, prefix, ticks;
};

struct Cell {
    std::int8_t genes[2][4];  // linked input, retention, readout, bias
    std::int8_t hidden;
    std::uint8_t marker, cohort, reproduced;
    std::uint32_t announcement;  // validation of owner and site, never a learned input
    int site;
};

struct Counters {
    std::uint32_t births, breeders, test_births, test_breeders;
    std::uint32_t decisions, opportunities, attempts, bad, skips, reads, mutations;
};

struct alignas(8) Overlay {
    Case item;
    std::uint32_t start_alive, train_alive, copies0;
    std::uint64_t prefix_hash, fork_hash, baseline_births;
    std::uint32_t onset[1024], due[1024];
    std::uint8_t truth[1024], noise[1024], spoiled[1024];
    Cell agent[512];
    Counters counts[512];   // unique writer per slot within each kernel phase
};

static_assert(sizeof(Case) == 28 && sizeof(Cell) == 20 && sizeof(Counters) == 44);
static_assert(sizeof(Overlay) == 44096);
std::vector<Case> read_cases();
void make_world(Case item, std::uint8_t* row, Overlay* study);
bool validate_world(const std::uint8_t* row, const Overlay* study);
void print_world(const std::uint8_t* row, const Overlay* study);
