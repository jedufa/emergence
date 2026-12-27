// Replay the sequential line and audit the intact transfer without intervening
// in its evolution. All counterfactuals are evaluated on a private row.
#include "probe.hpp"
#include <set>

namespace {
using namespace duet;
static_assert(n == 3);
constexpr auto mask = laws & ~kMutation;
constexpr Trial tick{1, 1024, 1024, 0, 1, false, false, false, true};

struct Past {
    std::uint64_t id{};
    int site{};
    Hidden h{};
};
using Frame = std::array<Past, kCapacity>;
void save(State& s, Frame& frame) {
    for (int j = 0; j < kCapacity; ++j)
        frame[j] = s.w.alive(j) ? Past{s.w.ids()[j], s.w.positions()[j], s.agents[j].h} : Past{};
}

struct Bin {
    long sampled{}, newborn{}, moved{}, eligible{}, joint{}, realized{}, consumed{};
    long hits[4]{};
    std::set<std::uint64_t> seen, passed;
    void emit(unsigned seed, const char* name) const {
        assert(sampled == newborn + moved + eligible);
        std::cout << "audit," << seed << ',' << name << ',' << sampled << ',' << newborn
                  << ',' << moved << ',' << eligible << ',' << joint << ',' << realized
                  << ',' << consumed << ',' << seen.size() << ',' << passed.size();
        for (auto k : hits) std::cout << ',' << k;
        std::cout << '\n';
    }
};

void clear_waste(std::uint8_t* row) {
    auto* waste = field<std::uint16_t>(row, kWasteOffset);
    for (int j = 0; j < kSites; ++j) waste[j] -= waste[j] != 0;
}

// At entry s is at the start of decision tick t. Return after one factual tick.
void audit(State& s, const Frame& two, const Frame& one, Bin* bins) {
    auto& w = s.w;
    const auto t = w.header()[kNextAbsoluteTick];
    const auto key = rng_tick_key(w.header(), t);
    const auto old = rng_tick_key(w.header(), t + 12 - 2);
    const auto recent = rng_tick_key(w.header(), t + 12 - 1);

    // Reproduce all actual native actions for this tick, including movers,
    // deaths and reused slots. No counterfactual scores enter this transition.
    World factual = w;
    clear_waste(factual.row);
    int actions[kCapacity]{}, intake[kCapacity]{}, scores[kCapacity*kActions]{};
    std::uint8_t tainted[kSites]{};
    int category[kCapacity]{};
    for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
        const int site = w.positions()[j];
        category[j] = 2 * (read_a(stream(old, site), false) != s.env.map_a)
                       + (read_b(stream(recent, site), false) != s.env.map_b);
        tainted[site] = category[j] != 0;
        s.agents[j].g.scores(s.agents[j].h, s.env.gain, scores + j*kActions);
    }
    advance_reference_kernel(factual.row, kStateBytes, factual.scratch, sizeof(factual.scratch),
        factual.events, kEventRowsPerTick, &factual.count, 1, mask, 30, nullptr, tainted,
        actions, scores, intake);

    // Shadow the pre-movement row at controller_action, after site updates.
    alignas(64) std::uint8_t shadow[kStateBytes];
    std::memcpy(shadow, w.row, kStateBytes);
    clear_waste(shadow);
    for (int site = 0; site < kSites; ++site)
        (void)update_site(shadow, site, t, key, mask, nullptr, false);
    Counts expected{};
    for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
        const auto id = w.ids()[j];
        const int site = w.positions()[j];
        const int energy = field<std::int16_t>(shadow, kEnergyOffset)[j];
        Bin* targets[] = {&bins[0], &bins[energy < 32 ? 1 : energy <= 60 ? 2 : 3]};
        const auto& z = s.agents[j];
        const int cat = category[j];
        assert(actions[j] == controller_action(shadow, j, mask, key, 0, scores + j*kActions));
        ++expected.cases[cat];
        expected.gathers[cat] += actions[j] == 5;
        if (intake[j] > 0) { ++expected.good; expected.earned += intake[j]; }
        if (intake[j] < 0) { ++expected.bad; expected.lost -= intake[j]; }
        for (auto* bin : targets) ++bin->sampled;
        if (one[j].id != id || two[j].id != id) {
            for (auto* bin : targets) ++bin->newborn;
            continue;
        }
        if (one[j].site != site || two[j].site != site) {
            for (auto* bin : targets) ++bin->moved;
            continue;
        }

        // Hold both irrelevant signs, all native inputs and earlier memory
        // fixed. Only A[t-2] and B[t-1] change. Scores precede observing t.
        const int b2 = read_b(stream(old, site), false);
        const int a1 = read_a(stream(recent, site), false);
        unsigned gather = 0;
        for (int k = 0; k < 4; ++k) {
            const int a2 = (k & 2) ? -s.env.map_a : s.env.map_a;
            const int b1 = (k & 1) ? -s.env.map_b : s.env.map_b;
            const Hidden middle = z.g.next(two[j].h, a2, b2);
            const Hidden h = z.g.next(middle, a1, b1);
            int extra[kActions];
            z.g.scores(h, s.env.gain, extra);
            const int action = controller_action(shadow, j, mask, key, 0, extra);
            if (k == cat) {
                assert(middle == one[j].h && h == z.h);
                assert(action == actions[j]);
            }
            if (action == 5) gather |= 1u << k;
        }
        for (auto* bin : targets) {
            ++bin->eligible;
            bin->seen.insert(id);
            for (int k = 0; k < 4; ++k) bin->hits[k] += (gather >> k) & 1u;
            if (gather == 1) {
                ++bin->joint;
                bin->passed.insert(id);
                bin->realized += cat == 0;
                bin->consumed += intake[j] > 0;
            }
        }
    }

    const auto before = s.m;
    s.advance(tick);
    assert(std::memcmp(w.row, factual.row, kStateBytes) == 0);
    assert(w.count == factual.count && std::memcmp(w.events, factual.events, sizeof(w.events)) == 0);
    assert(s.m.good - before.good == expected.good && s.m.bad - before.bad == expected.bad);
    assert(s.m.earned - before.earned == expected.earned && s.m.lost - before.lost == expected.lost);
    for (int k = 0; k < 4; ++k) {
        assert(s.m.cases[k] - before.cases[k] == expected.cases[k]);
        assert(s.m.gathers[k] - before.gathers[k] == expected.gathers[k]);
    }
}
}  // namespace

int main() {
    unsigned seed, host;
    int a, b;
    if (!(std::cin >> seed >> host >> a >> b)) return 2;
    auto emit = [&](State& s, const char* name, bool query = false) {
        std::cout << seed << ',' << host << ',' << a << ',' << b << ",3,1,96,8,1";
        s.emit(name);
        (query ? probe(s) : Probe{}).emit();
        std::cout << '\n';
    };
    auto donor = std::make_unique<State>(seed, Env{1, a, b, 96});
    auto phase = [&](int ticks, int ra, int rb, const char* name) {
        donor->reset();
        donor->advance({ticks, ra, rb, 8, 1});
        emit(*donor, name);
    };
    phase(3600, 256, 0, "warm");
    phase(2400, 640, 0, "first");
    emit(*transplant(*donor, host, entire), "early_probe", true);
    phase(3000, 576, 288, "add");
    phase(3000, 704, 576, "rise");
    phase(2400, 1024, 1024, "hard");
    auto recipient = transplant(*donor, host, entire);
    emit(*recipient, "late_probe", true);
    Frame two{}, one{};
    Bin bins[4];
    for (int t = 0; t < 1800 && recipient->live(); ++t) {
        assert(recipient->w.header()[kNextAbsoluteTick] == unsigned(t));
        if (t % 31 == 0) save(*recipient, two);
        if (t % 31 == 1) save(*recipient, one);
        if (t % 31 == 2) audit(*recipient, two, one, bins);
        else recipient->advance(tick);
    }
    emit(*recipient, "intact");
    bins[0].emit(seed, "all");
    bins[1].emit(seed, "below32");
    bins[2].emit(seed, "32to60");
    bins[3].emit(seed, "above60");
    return std::cout.flush() ? 0 : 1;
}
