// Exploratory follow-up. For every UID alive just before scarcity starts,
// suppress only that agent's hidden read. Track its remaining direct births.
#include "protocol.hpp"
#define EIEL_W32_WEEK
#include "../w32_study.hpp"
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <string>

#ifdef NDEBUG
#error Require invariant checks in the replay
#endif

namespace {
struct State {
    World w;
    Overlay s{};
    explicit State(int seed) : w(unsigned(seed)) {
        s.item = {seed, 8, 2, 1400, 0, 1500, 3600};
        for (auto& m : s.agent) m.site = -1;
    }

    void step() {
        advance_reference_kernel(w.row, row_bytes, w.scratch, sizeof(w.scratch),
            w.events, kEventRowsPerTick, &w.count, 1, kFullCapabilityMask | kBalancedTransfer,
            30, nullptr, nullptr, nullptr, &s);
        assert(w.header()[kStatus] == 0);
    }
};

bool correct(const Cell& m) {
    for (int sign : {-1, 1}) {
        int hidden = gene(m, 0) * sign;
        for (int lag = 1; lag <= 5; ++lag) {
            hidden = renew_hidden(hidden, m);
            if (lag >= 2 && allow_read(m, hidden) != (sign == 1)) return false;
        }
    }
    return true;
}

bool food_response(World& w, int slot) {
    auto key = rng_tick_key(w.header(), w.header()[kNextAbsoluteTick]);
    auto& stock = field<std::uint16_t>(w.row, kResourceOffset)[w.positions()[slot]];
    const auto saved = stock;
    stock = 0;
    const auto low = controller_action(w.row, slot, kFullCapabilityMask, key);
    stock = 64;
    const auto high = controller_action(w.row, slot, kFullCapabilityMask, key);
    stock = saved;
    return low == 0 && high == 5;
}

struct Life {
    int births = 0;
    int reads = 0;
    int lifespan = 0;
};

Life replay(State path, int slot, bool erase) {
    auto& w = path.w;
    const auto id = w.ids()[slot];
    Life life;
    while (w.alive(slot) && w.ids()[slot] == id) {
        const auto t = w.header()[kNextAbsoluteTick];
        const auto site = w.positions()[slot];
        auto& m = path.s.agent[slot];
        const bool reading = t >= path.s.due[site] &&
            t < path.s.due[site] + unsigned(path.s.item.duration) &&
            m.site == site && m.announcement == path.s.onset[site];
        const auto h = m.hidden;
        // A risky tick cannot also announce a new sign at this site.
        // Renewal maps zero to zero. Restore the natural post-step hidden
        // value if the focal UID survived. Never touch a replacement agent.
        life.reads += reading;
        if (erase && reading) m.hidden = 0;
        path.step();
        if (erase && reading && w.alive(slot) && w.ids()[slot] == id)
            m.hidden = renew_hidden(h, m);
        ++life.lifespan;
        assert(life.lifespan <= 512);
        for (int j = kCapacity; j < kEventRowsPerTick; ++j) {
            const auto& e = w.events[j];
            if (e.event_kind == 2 && (e.parent_a_id == id || e.parent_b_id == id))
                ++life.births;
        }
    }
    return life;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const int index = std::stoi(argv[1]);
    if (index < 0 || index >= 96) return 2;
    const int seed = 210000011 + index * 1223;
    State initial(seed);
    auto& w = initial.w;
    while (w.header()[kNextAbsoluteTick] < test_tick(initial.s.item)) initial.step();
    week_boundary(&initial.s, w.row, test_tick(initial.s.item));
    std::cout << seed << ",0," << initial.s.train_alive << ',' << std::hex
              << std::setw(16) << std::setfill('0') << initial.s.fork_hash << std::dec << '\n';
    for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
        const auto a = replay(initial, j, false);
        const auto b = replay(initial, j, true);
        if (!a.reads) assert(!b.reads && a.births == b.births && a.lifespan == b.lifespan);
        std::cout << seed << ',' << w.ids()[j] << ',' << correct(initial.s.agent[j])
                  << ',' << food_response(w, j) << ',' << a.reads << ',' << b.reads
                  << ',' << a.lifespan << ',' << b.lifespan << ',' << a.births
                  << ',' << b.births << '\n';
    }
}
