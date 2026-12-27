// Compare supplied policies on ordinary W32 gather decisions.
// Build with assertions enabled and -fno-strict-aliasing. See README.md.
#include "w32_study.hpp"
#include <iostream>
#include <string>
#include <unordered_set>

#ifdef NDEBUG
#error The study requires invariant checks.
#endif

namespace {
using Uid = std::uint64_t;
constexpr auto laws = kFullCapabilityMask | kBalancedTransfer;
constexpr int prefix = 5000;
constexpr int horizon = 2500;
constexpr int veto = -1000000;  // larger magnitude than any difference of two 16-input scores
enum Arm { ordinary, clock_only, independent, reversed, informed, matched_skip, cautious, cautious_noise };
constexpr const char* labels[] = {"ordinary", "clock", "independent", "reversed", "informed", "skip",
                                  "cautious", "cautious_noise"};

struct Warning {
    Uid observer{};
    bool bad{};
    bool independent_sign{};
};

bool avoid(Arm arm, const Warning& warning, Uid uid) {
    if (arm == clock_only) return true;
    if (warning.observer != uid) return arm == cautious || arm == cautious_noise;
    switch (arm) {
        case ordinary: return false;
        case cautious_noise:
        case independent: return warning.independent_sign;
        case reversed: return !warning.bad;
        case cautious:
        case informed: return warning.bad;
        case matched_skip: return true;
        default: std::abort();
    }
}

struct Weather {
    // All sites have an opportunity on the same variable schedule. No truth
    // enters the controller on the due tick. Memory is one site-bound sign.
    Warning memory[kSites]{};
    std::uint8_t spoiled[kSites]{};
    int due = -1;

    void announce(World& w, int tick) {
        const auto key = rng_tick_key(w.header(), tick);
        due = tick + 2 + int(counter_rng32(key, 0x71cd30u, 0, 0, 0) & 3u);
        for (int site = 0; site < kSites; ++site) {
            spoiled[site] = counter_rng32(key, 0x71cd31u, site, 0, 0) & 1u;
            memory[site] = {};
        }
        for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
            const int site = w.positions()[j];
            memory[site] = {w.ids()[j], bool(spoiled[site]),
                bool(counter_rng32(key, 0x71cd32u, site, 0, 0) & 1u)};
        }
    }
};

struct Totals {
    Uid ticks{}, decisions{}, exposed{}, matched{}, vetoes{}, good_gathers{}, bad_gathers{};
    Uid births{};
    std::unordered_set<Uid> breeding_children;
};

void run(unsigned seed, const World& ancestor, Arm arm, int duration = 1) {
    World w = ancestor;
    const auto first_child = w.header()[kNextAgentId];
    const auto initial_births = w.header()[kBirthCount];
    const auto initial_alive = w.header()[kActiveCount];
    Weather weather;
    Totals out;
    while (w.header()[kActiveCount] && out.ticks < horizon) {
        const int tick = int(w.header()[kNextAbsoluteTick]);
        if (weather.due < 0 || tick >= weather.due + duration) weather.announce(w, tick);
        const bool due = tick >= weather.due;
        int adjustments[kCapacity]{};
        int actions[kCapacity];
        bool harmful[kCapacity]{};
        std::fill_n(actions, kCapacity, -1);
        out.decisions += w.header()[kActiveCount];
        if (due) {
            for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
                const int site = w.positions()[j];
                const auto& cue = weather.memory[site];
                ++out.exposed;
                out.matched += cue.observer == w.ids()[j];
                if (avoid(arm, cue, w.ids()[j])) {
                    adjustments[j] = veto;
                    ++out.vetoes;
                }
                harmful[j] = weather.spoiled[site];
            }
        }
        // Keep ordinary mutation and inheritance active in every arm.
        w.step(laws, 30, due ? adjustments : nullptr, due ? weather.spoiled : nullptr,
               due ? actions : nullptr);
        ++out.ticks;
        for (int j = 0; j < kCapacity; ++j) {
            if (due && actions[j] == 5) {
                assert(!adjustments[j]);
                if (harmful[j]) ++out.bad_gathers;
                else ++out.good_gathers;
            }
            const auto& event = w.events[kCapacity + j];
            if (!event.event_kind) continue;
            assert(event.event_kind == 2 && event.absolute_tick == unsigned(tick));
            assert(w.alive(j) && w.ids()[j] == event.agent_id);
            ++out.births;
            for (auto parent : {event.parent_a_id, event.parent_b_id}) {
                assert(parent && parent < event.agent_id);
                if (parent >= first_child) out.breeding_children.insert(parent);
            }
        }
    }
    assert(w.header()[kBirthCount] - initial_births == out.births);
    assert(out.breeding_children.size() <= out.births);
    if (arm == cautious) assert(out.bad_gathers == 0);
    if (arm == clock_only) assert(out.bad_gathers + out.good_gathers == 0);
    std::cout << seed << ',' << labels[arm] << ',' << initial_alive << ',' << out.ticks
              << ',' << out.decisions << ',' << out.exposed << ',' << out.matched
              << ',' << out.vetoes << ',' << out.good_gathers << ',' << out.bad_gathers
              << ',' << out.births << ',' << out.breeding_children.size()
              << ',' << w.header()[kActiveCount] << '\n';
}
// A dominant, unlinked experimental modifier. Keep alleles by UID so that
// deaths, slot reuse and mixed parentage cannot silently transfer the marker.
constexpr Arm treatments[] = {matched_skip, informed, independent, reversed, ordinary};

void invasion(unsigned seed, const World& ancestor, Arm treatment, Arm resident, int duration) {
    World w = ancestor;
    const auto initial_alive = w.header()[kActiveCount];
    const auto first_child = w.header()[kNextAgentId];
    std::vector<std::uint8_t> marker(first_child);
    std::vector<Uid> founders;
    for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) founders.push_back(w.ids()[j]);
    assert(founders.size() == initial_alive);
    std::mt19937 placement(seed + 192799u);
    for (size_t j = founders.size(); j > 1; --j) std::swap(founders[j-1], founders[placement() % j]);
    const size_t initial_copies = (founders.size() + 15) / 16;
    for (size_t i = 0; i < initial_copies; ++i) marker.at(founders[i]) = 1;

    Weather weather;
    Uid births = 0, inherited = 0, exercised = 0;
    for (int t = 0; t <= horizon; ++t) {
        if (t == 0 || t == 100 || t == 500 || t == 1000 || t == horizon) {
            Uid copies = 0, carriers = 0;
            for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
                const auto m = marker.at(w.ids()[j]);
                copies += (m & 1u) + (m >> 1);
                carriers += m != 0;
            }
            assert(copies >= carriers && copies <= 2 * carriers);
            assert(t || copies == initial_copies);
            std::cout << seed << ',' << labels[treatment] << ',' << t << ',' << initial_alive
                      << ',' << initial_copies << ',' << w.header()[kActiveCount] << ','
                      << copies << ',' << carriers << ',' << births << ',' << inherited
                      << ',' << exercised << '\n';
        }
        if (t == horizon) break;
        if (!w.header()[kActiveCount]) continue;  // extinction is absorbing
        const int tick = prefix + t;
        if (weather.due < 0 || tick >= weather.due + duration) weather.announce(w, tick);
        const bool due = tick >= weather.due;
        int adjustments[kCapacity]{};
        if (due) {
            for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
                const auto& cue = weather.memory[w.positions()[j]];
                const auto uid = w.ids()[j];
                const bool carrier = marker.at(uid) != 0;
                const Arm rule = carrier ? treatment : resident;
                if (avoid(rule, cue, uid)) adjustments[j] = veto;
                else if (carrier && cue.observer == uid) ++exercised;
            }
        }
        const auto key = rng_tick_key(w.header(), tick);
        w.step(laws, 30, due ? adjustments : nullptr, due ? weather.spoiled : nullptr);
        marker.resize(w.header()[kNextAgentId]);
        for (int j = 0; j < kCapacity; ++j) {
            const auto& child = w.events[kCapacity + j];
            if (!child.event_kind) continue;
            const auto id = child.agent_id;
            assert(child.event_kind == 2 && child.absolute_tick == unsigned(tick));
            assert(w.alive(j) && w.ids()[j] == id && id >= first_child);
            assert(child.parent_a_id < id && child.parent_b_id < id);
            const auto draw = counter_rng32(key, 0x71cd33u, id, 0, 0);
            auto copy = [&](Uid parent, int bit) {
                return (marker.at(parent) >> ((draw >> bit) & 1u)) & 1u;
            };
            const int a = copy(child.parent_a_id, 0);
            const int b = copy(child.parent_b_id, 1);
            marker.at(id) = a + 2 * b;
            inherited += a + b;
            ++births;
        }
        assert(births + first_child == w.header()[kNextAgentId]);
    }
    if (treatment == resident) assert(!exercised);
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) return 2;
    const bool mixed = argc == 3 && std::string(argv[2]) == "invasion";
    const bool windows = argc == 3 && std::string(argv[2]) == "windows";
    const bool challenge = argc == 3 && std::string(argv[2]) == "challenge";
    if (argc == 3 && !mixed && !windows && !challenge) return 2;
    const int index = std::stoi(argv[1]);
    if (index < 0 || index >= (mixed || challenge ? 128 : 64)) return 2;
    const unsigned seed = challenge ? 87000023u + 1049u * index :
                          mixed ? 61000021u + 1031u * index :
                          windows ? 73000019u + 1021u * index : 50000017u + 1013u * index;
    assert(avoid(informed, {21, true, false}, 21));
    assert(!avoid(informed, {21, true, false}, 22));
    assert(!avoid(independent, {21, true, false}, 21));
    World w(seed);
    for (int i = 0; i < prefix && w.header()[kActiveCount]; ++i) w.step(laws);
    if (challenge) {
        for (auto arm : {clock_only, cautious, cautious_noise}) invasion(seed, w, arm, clock_only, 8);
    } else if (windows) {
        for (int duration : {1, 4, 8}) {
            for (auto arm : {informed, independent, matched_skip, clock_only, ordinary,
                             cautious, cautious_noise}) {
                std::cout << duration << ',';
                run(seed, w, arm, duration);
            }
        }
    } else if (mixed) {
        for (auto arm : treatments) invasion(seed, w, arm, matched_skip, 1);
    } else {
        for (int a = 0; a < cautious; ++a) run(seed, w, Arm(a));
    }
}
