// Same initializer, data layout and study hooks for the sequential CPU oracle
// and the CUDA batch driver. No Torch dependency or generated source.
#include "protocol.hpp"
#define EIEL_W32_WEEK
#include "../w32_study.hpp"
#undef EIEL_W32_WEEK
#include <charconv>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

static_assert(kStateBytes == row_bytes && offsetof(Overlay, onset) == 64);

std::vector<Case> read_cases() {
    std::vector<Case> rows;
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.size() > 128 || rows.size() >= 8192) throw std::invalid_argument("batch limit exceeded");
        Case c{};
        const char* p = line.data();
        const char* end = p + line.size();
        for (auto v : {&c.seed, &c.arm, &c.duration, &c.gap, &c.fee, &c.prefix, &c.ticks}) {
            const auto part = std::from_chars(p, end, *v);
            if (part.ec != std::errc{} || *v < 0 ||
                (v != &c.ticks ? (part.ptr == end || *part.ptr != ',') : part.ptr != end))
                throw std::invalid_argument("expected seven nonnegative integers");
            p = part.ptr;
            if (p != end) ++p;
        }
        if (c.arm >= 16 || c.duration < 1 || c.duration > 64 || c.gap > 2000 ||
            c.fee > 10000 || c.prefix > 100000 || c.ticks < 4 || c.ticks > 100000)
            throw std::invalid_argument("invalid experiment parameters");
        rows.push_back(c);
    }
    if (!std::cin.eof() || rows.empty()) throw std::invalid_argument("empty or incomplete request");
    return rows;
}

void make_world(Case item, std::uint8_t* row, Overlay* s) {
    World world(unsigned(item.seed));
    std::memcpy(row, world.row, row_bytes);
    *s = Overlay{};
    s->item = item;
    for (auto& m : s->agent) m.site = -1;
}

bool validate_world(const std::uint8_t* row, const Overlay* s) {
    auto h = field<std::uint64_t>(row, kHeaderOffset);
    auto positions = field<std::uint16_t>(row, kPositionOffset);
    auto occupancy = field<std::uint16_t>(row, kOccupancyOffset);
    auto flags = field<std::uint32_t>(row, kAliveWordsOffset);
    unsigned alive = 0, sites = 0;
    std::uint64_t births = 0;
    for (int j = 0; j < kCapacity; ++j) {
        births += s->counts[j].births;
        if (is_alive(flags, j)) {
            ++alive;
            if (positions[j] >= kSites || occupancy[positions[j]] != j) return false;
        }
    }
    for (int i = 0; i < kSites; ++i) sites += occupancy[i] != kEmpty;
    return h[kStatus] == 0 && h[kNextAbsoluteTick] == unsigned(s->item.prefix + s->item.ticks)
        && h[kTicksCompleted] == h[kNextAbsoluteTick] && h[kActiveCount] == alive && alive == sites
        && h[kActiveCount] + h[kDeathCount] == kInitialPopulation + h[kBirthCount]
        && h[kNextAgentId] == 1 + kInitialPopulation + h[kBirthCount]
        && births + s->baseline_births == h[kBirthCount];
}

namespace {
// Counterfactual probes use isolated copies. They never affect evolution.
bool solver(const Cell& m, int sign) {
    for (int cue : {-1, 1}) {
        int h = gene(m, 0) * cue;
        for (int lag = 1; lag <= 5; ++lag) {
            h = renew_hidden(h, m);
            if (lag >= 2 && allow_read(m, h) != (cue == sign)) return false;
        }
    }
    return true;
}
}

static void write_world(std::ostream& out, const std::uint8_t* row, const Overlay* s) {
    const auto& c = s->item;
    alignas(64) std::uint8_t probe[row_bytes];
    std::memcpy(probe, row, row_bytes);
    auto h = field<std::uint64_t>(probe, kHeaderOffset);
    auto key = rng_tick_key(h, h[kNextAbsoluteTick]);
    auto food = field<std::uint16_t>(probe, kResourceOffset);
    std::uint64_t births = 0, breeders = 0, test_births = 0, test_breeders = 0;
    std::uint64_t decisions = 0, opportunities = 0, attempts = 0, bad = 0, skips = 0, reads = 0;
    std::uint64_t both = 0, mutations = 0, positive = 0, negative = 0, switches = 0, copies = 0, carriers = 0;
    for (int j = 0; j < kCapacity; ++j) {
        const auto& z = s->counts[j];
        births += z.births;
        breeders += z.breeders;
        test_births += z.test_births;
        test_breeders += z.test_breeders;
        decisions += z.decisions;
        opportunities += z.opportunities;
        attempts += z.attempts;
        bad += z.bad;
        skips += z.skips;
        reads += z.reads;
        mutations += z.mutations;
        if (!is_alive(field<std::uint32_t>(probe, kAliveWordsOffset), j)) continue;
        const auto& m = s->agent[j];
        copies += (m.marker & 1u) + (m.marker >> 1);
        carriers += m.marker != 0;
        const bool solves = c.arm >= 8 && c.arm != 13 && solver(m, 1);
        if (c.arm >= 8 && c.arm != 13) {
            positive += solves;
            negative += solver(m, -1);
        }
        const int site = field<std::uint16_t>(probe, kPositionOffset)[j];
        const auto saved = food[site];
        food[site] = 0;
        const int empty = controller_action(probe, j, kFullCapabilityMask, key);
        food[site] = 64;
        const int full = controller_action(probe, j, kFullCapabilityMask, key);
        food[site] = saved;
        switches += empty == 0 && full == 5;
        both += solves && empty == 0 && full == 5;
    }
    out << c.seed << ',' << c.arm << ',' << c.duration << ',' << c.gap << ',' << c.fee
              << ',' << c.prefix << ',' << c.ticks << ',' << s->start_alive << ',' << s->train_alive
              << ',' << h[kActiveCount] << ',' << births << ',' << breeders << ',' << test_births
              << ',' << test_breeders << ',' << s->copies0 << ',' << copies << ',' << carriers
              << ',' << decisions << ',' << opportunities << ',' << attempts << ',' << bad
              << ',' << skips << ',' << reads << ',' << mutations << ',' << positive << ',' << negative
              << ',' << switches << ',' << both << std::hex << std::setfill('0') << ',' << std::setw(16) << s->prefix_hash
              << ',' << std::setw(16) << s->fork_hash << ',' << std::setw(16)
              << week_digest(s, sizeof(Overlay), week_digest(row, row_bytes)) << std::dec << '\n';
}

void print_world(const std::uint8_t* row, const Overlay* s) {
    write_world(std::cout, row, s);
}

#ifdef WEEK_CPU_MAIN
int main(int argc, char** argv) try {
    const bool follow = argc == 4 && std::string_view(argv[3]) == "--follow";
    if (argc != 1 && ((argc != 3 && !follow) || std::string_view(argv[1]) != "--k"))
        throw std::invalid_argument("usage: reference [--k N [--follow]] < cases.csv");
    const auto cases = read_cases();
    if (follow) {
        for (const auto& c : cases)
            if (c.prefix != cases.front().prefix || c.ticks != cases.front().ticks)
                throw std::invalid_argument("follow requires matching prefixes and ticks");
    }
    // Buffer only the later CSV rows, never the worlds. Both groups retain
    // input order and use the original schedule for all counters and probes.
    std::ostringstream late;
    for (const auto& c : cases) {
        World w(unsigned(c.seed));
        Overlay study{};
        study.item = c;
        for (auto& m : study.agent) m.site = -1;
        const int horizon = c.prefix + c.ticks;
        const int extra = follow ? 3 * (c.ticks - c.ticks * 3 / 4) : 0;
        // Serial oracle always advances by one tick, independent of GPU chunking.
        for (int t = 0; t < horizon + extra; ++t) {
            advance_reference_kernel(w.row, row_bytes, w.scratch, sizeof(w.scratch),
                w.events, kEventRowsPerTick, &w.count, 1, kFullCapabilityMask | kBalancedTransfer,
                30, nullptr, nullptr, nullptr, &study);
            if (w.header()[kStatus] != 0) throw std::runtime_error("CPU dispatch failed");
            if (t + 1 == horizon) {
                if (!validate_world(w.row, &study)) throw std::runtime_error("CPU invariant failed");
                print_world(w.row, &study);
            }
        }
        if (follow) {
            Overlay check = study;
            check.item.ticks += extra;
            if (!validate_world(w.row, &check)) throw std::runtime_error("CPU follow-up invariant failed");
            write_world(late, w.row, &study);
            if (!late) throw std::runtime_error("cannot buffer follow-up rows");
        }
    }
    if (follow) std::cout << late.str();
    return std::cout.flush() ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
#endif
