// Observe attempted and completed movements without changing the duet transition.
// Every host starts from the same complete transplant for its donor and seed.
#include "../model.hpp"

namespace {
using namespace duet;
static_assert(n == 3);

void adjust(State& s, int feature, int delta) {
    assert(feature == 0 || feature == 9);
    auto* genes = field<std::int8_t>(s.w.row, kPolicyAllelesOffset);
    for (int j = 0; j < kCapacity; ++j) if (s.w.alive(j)) {
        for (int h : {0, 1}) for (int dir = 1; dir <= 4; ++dir) {
            auto& v = genes[policy_allele_index(h, feature*kActions + dir, j)];
            const int next = v + delta;
            assert(-128 <= next && next <= 127);
            v = std::int8_t(next);
        }
        express_genome(s.w.row, j);
    }
}

struct Motion {
    long attempts{}, moved{}, occupied{}, contested{}, debit{}, attacks{};
    long exposure{}, penalty{}, stalled{}, site_waste{}, from_waste{}, to_waste{}, cleaner{};

    void observe(State& s, int cleanup) {
        auto& w = s.w;
        alignas(64) std::uint8_t row[kStateBytes];
        std::memcpy(row, w.row, kStateBytes);
        auto* waste = field<std::uint16_t>(row, kWasteOffset);
        auto* occupancy = field<std::uint16_t>(row, kOccupancyOffset);
        auto* pos = field<std::uint16_t>(row, kPositionOffset);
        auto* ids = field<std::uint64_t>(row, kAgentIdOffset);
        auto* alive = field<std::uint32_t>(row, kAliveWordsOffset);
        const auto t = w.header()[kNextAbsoluteTick];
        const auto key = rng_tick_key(w.header(), t);
        constexpr auto mask = laws & ~kMutation;
        if (cleanup) for (int i = 0; i < kSites; ++i) waste[i] -= waste[i] != 0;
        for (int i = 0; i < kSites; ++i) {
            (void)update_site(row, i, t, key, mask, nullptr, false);
            site_waste += waste[i];
        }
        // This is the exact row used by the native policy before movement.
        int actions[kCapacity]{}, winner[kSites];
        std::fill_n(winner, kSites, -1);
        int gathers = 0;
        for (int j = 0; j < kCapacity; ++j) if (is_alive(alive, j)) {
            int extra[kActions];
            s.agents[j].g.scores(s.agents[j].h, s.env.gain, extra);
            const int a = controller_action(row, j, mask, key, 0, extra);
            actions[j] = a;
            const int x = waste[pos[j]];
            exposure += x;
            penalty += x >= 32;
            stalled += x >= 160;
            attacks += a == 6;
            gathers += a == 5;
            if (a < 1 || a > 4) continue;
            const int target = movement_target(pos[j], a);
            if (occupancy[target] == kEmpty && (winner[target] < 0 || ids[j] < ids[winner[target]]))
                winner[target] = j;
        }

        const auto before = s.m;
        s.advance({1, 1024, 1024, 0, cleanup, false, false, false, true});
        for (int k = 0; k < 4; ++k) gathers -= int(s.m.gathers[k] - before.gathers[k]);
        assert(!gathers);
        for (int j = 0; j < kCapacity; ++j) if (is_alive(alive, j)) {
            const int start = pos[j], a = actions[j];
            const auto& death = w.events[j];
            // If death was followed by slot reuse, the new occupant's site
            // would give the wrong answer. The death event has the old UID.
            const bool died = death.event_kind == 1;
            assert(died ? death.agent_id == ids[j] : w.alive(j) && w.ids()[j] == ids[j]);
            const int end = died ? death.site_index : w.positions()[j];
            if (a < 1 || a > 4) {
                assert(start == end);
                continue;
            }
            const int target = movement_target(start, a);
            assert(end == (winner[target] == j ? target : start));
            ++attempts;
            if (end != start) {
                ++moved;
                from_waste += waste[start];
                to_waste += waste[end];
                cleaner += waste[end] < waste[start];
            } else if (occupancy[target] != kEmpty) ++occupied;
            else ++contested;
            // All attempts pay the native movement debit at the final site.
            pos[j] = std::uint16_t(end);
            debit += movement_debit(row, j, nullptr);
        }
    }

    void emit() const {
        assert(attempts == moved + occupied + contested);
        std::cout << ',' << attempts << ',' << moved << ',' << occupied << ',' << contested
                  << ',' << debit << ',' << attacks << ',' << exposure << ',' << penalty
                  << ',' << stalled << ',' << site_waste << ',' << from_waste << ','
                  << to_waste << ',' << cleaner;
    }
};
}  // namespace

int main() {
    unsigned seed, host;
    int a, b;
    if (!(std::cin >> seed >> host >> a >> b)) return 2;
    auto s = std::make_unique<State>(seed, Env{1, a, b, 96});
    for (auto q : {Trial{3600,256,0,8,1}, Trial{2400,640,0,8,1}, Trial{3000,576,288,8,1},
                   Trial{3000,704,576,8,1}, Trial{2400,1024,1024,8,1}}) {
        s->reset();
        s->advance(q);
    }
    auto emit = [&](State& x, const char* name, int feature, int delta,
                    int t, const Motion& counts) {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ',' << feature << ','
                  << delta << ',' << t << ',' << x.w.header()[kNextAbsoluteTick];
        x.emit(name);
        counts.emit();
        std::cout << '\n';
    };
    emit(*s, "hard", -1, 0, 0, {});
    auto founder = transplant(*s, host, entire);
    const auto test = [&](const char* name, int cleanup, int feature, int delta) {
        auto x = std::make_unique<State>(*founder);
        adjust(*x, feature, delta);
        Motion counts;
        for (int t = 1; t <= 1800; ++t) {
            if (x->live()) counts.observe(*x, cleanup);
            if (t % 450 == 0) emit(*x, name, feature, delta, t, counts);
        }
    };
    test("intact", 1, 0, 0);
    test("ordinary", 0, 0, 0);
    for (int delta : {-16, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40})
        test("intercept", 0, 0, delta);
    // Separate engineered control. Feature 9 is W32's local waste reading.
    for (int delta : {8, 16, 24, 32, 48, 64, 80})
        test("waste", 0, 9, delta);
    return std::cout.flush() ? 0 : 1;
}
