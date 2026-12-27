// CPU fixtures for the stream and serial W32 hooks. Assertions must stay on.
#include "stream.hpp"

namespace {
using namespace stream;

void native_equivalence() {
    State s(423000011);
    World original(423000011);
    s.begin();
    for (int tick = 0; tick < 64; ++tick) {
        original.step(laws);
        s.advance(1, {2, 0, 256, 0}, evolve);
        assert(std::memcmp(s.w.row, original.row, kStateBytes) == 0);
        assert(s.w.count == original.count);
        assert(std::memcmp(s.w.events, original.events, sizeof(original.events)) == 0);
    }
    assert(s.m.births && s.m.good && !s.m.lost && !s.m.bad);
}

// Test the production score comparison and per-slot routing. Use legal
// diploid weights, a finite gain, and disable regrowth for the empty sites.
void all_actions() {
    static_assert(kActions == 7);
    World w(423000012);
    auto* food = field<std::uint16_t>(w.row, kResourceOffset);
    auto* energy = field<std::int16_t>(w.row, kEnergyOffset);
    int actions[kCapacity], intake[kCapacity], scores[kCapacity * kActions]{};
    int expected[kCapacity]{};
    std::uint8_t spoiled[kSites]{};
    std::fill_n(intake, kCapacity, 999);
    Hidden h{};
    h[0] = 1;
    for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
        const int chosen = j % kActions;
        energy[j] = 32;
        Genome g;
        for (auto& copy : g.copy) copy[inputs + chosen * units] = 3;
        for (int k = 0; k < kActions; ++k)
            scores[j * kActions + k] = 256 * adjust(g, h, k);
        if (chosen == 5) {
            const int site = w.positions()[j];
            food[site] = j % 3 == 0 ? 0 : (j % 3 == 1 ? 2 : 20);
            spoiled[site] = j % 3 == 2;
            expected[j] = j % 3 == 0 ? 0 : (j % 3 == 1 ? 2 : -4);
        }
    }
    advance_reference_kernel(w.row, kStateBytes, w.scratch, sizeof(w.scratch),
        w.events, kEventRowsPerTick, &w.count, 1, laws & ~(kPatch | kBirth | kEed),
        30, nullptr, spoiled, actions, scores, intake);
    assert(w.header()[kStatus] == 0 && w.header()[kNextAbsoluteTick] == 1);
    for (int j = 0; j < kCapacity; ++j) {
        assert(intake[j] == expected[j]);
        if (!w.alive(j)) continue;
        assert(actions[j] == j % kActions);
        if (actions[j] == 5) {
            assert(energy[j] == 31 + expected[j]);
            assert(food[w.positions()[j]] == (expected[j] < 0 ? 16 : 0));
        }
    }
}

void inheritance() {
    State s(423000013);
    s.begin();
    auto& w = s.w;
    for (int j = 0; j < kCapacity; ++j) {
        auto& a = s.agents[j];
        a.h.fill(-1);  // Include all free slots to catch stale state.
        if (w.alive(j)) {
            field<std::int16_t>(w.row, kEnergyOffset)[j] = 64;
            // Distinct haplotypes catch swapped parents and mixed copies.
            for (int h : {0, 1}) {
                int tag = 2 * j + h;
                for (auto& value : a.g.copy[h]) {
                    value = tag % 7 - 3;
                    tag /= 7;
                }
            }
        } else {
            a.born = a.bred = true;
            a.g.copy[0].fill(3);
        }
    }
    s.advance(1, {2, 0, 0, 0}, evolve);
    int checked = 0;
    for (int j = 0; j < kCapacity; ++j) {
        const auto& e = w.events[kCapacity + j];
        if (e.event_kind != 2) continue;
        const auto& baby = s.agents[j];
        assert(baby.born && !baby.bred && baby.h == Hidden{});
        assert(s.by_id.at(e.agent_id) == j);
        for (int k : {0, 1}) {
            const auto& p = s.agents[s.by_id.at(k ? e.parent_b_id : e.parent_a_id)];
            assert(baby.g.copy[k] == p.g.copy[0] || baby.g.copy[k] == p.g.copy[1]);
        }
        ++checked;
    }
    assert(checked && checked == s.m.births && !s.m.breeders && !s.m.mutations);
}

void layered_mutations() {
    State s(423000016);
    s.begin();
    s.burst = 3;
    s.layered = true;
    s.advance(1, {2, 0, 0, 3 * 1024 / loci}, evolve);
    long changes = 0;
    for (const auto& a : s.agents) if (a.born) {
        for (const auto& copy : a.g.copy) {
            int active[3]{};
            for (int i = 0; i < loci; ++i) if (copy[i]) {
                assert(std::abs(copy[i]) == 1);
                ++active[(i >= units) + (i >= inputs)];
                ++changes;
            }
            // A transmission either stayed unmutated or changed one
            // coefficient in each of input, recurrent and action weights.
            assert(active[0] <= 1 && active[0] == active[1] && active[0] == active[2]);
        }
    }
    assert(changes > 0 && changes == s.m.mutations);
}

void standing_variation() {
    if constexpr (units != 2) return;
    for (int kind = 0; kind <= 5; ++kind) {
        State s(423000014);
        s.vary(kind);
        for (int j = 0; j < kCapacity; ++j) if (s.w.alive(j)) {
            const auto& g = s.agents[j].g;
            int in = 0, out = 0;
            for (int i = 0; i < loci; ++i) {
                assert(g.get(i) == 0);
                if (!g.copy[0][i]) continue;
                assert(std::abs(g.copy[0][i]) == 1);
                assert(i < units || i >= inputs);
                if (i < units) ++in;
                else ++out;
            }
            assert(in == (kind != 0 && kind != 4));
            if (kind == 3) assert(out == 1 || out == 2);  // Draws may coincide.
            else assert(out == (kind == 5 ? kActions * units : int(kind == 2 || kind == 4)));
        }
    }
}

void timing() {
    auto g = shift();
    assert(exact(g) == 1);
    g.copy[0][inputs + 5 * units + 1] = -1;
    assert(exact(g) == -1);
    g.copy[0][2 * units] = 0;
    assert(exact(g) == 0);
    g = shift();
    g.copy[0][inputs + 5 * units] = 1;
    assert(exact(g) == 0);  // Equally strong recent sign removes strict separation.

    // Hold ordinary gathering profitable with fixed energy and stocked sites.
    // The t=0 cue can affect actions only at t=2. At full strength the
    // intact circuit gathers only clean food, the reversed one only spoiled.
    for (const Mode mode : {supplied, reverse, cut}) {
        State s(423000015);
        s.begin(true);
        auto& w = s.w;
        for (int t = 0; t <= 2; ++t) {
            std::fill_n(field<std::int16_t>(w.row, kEnergyOffset), kCapacity, 16);
            std::fill_n(field<std::uint16_t>(w.row, kResourceOffset), kSites, 64);
            const auto before = s.m;
            s.advance(1, {2, 1024, 128, 0}, mode);
            const long good = s.m.good - before.good, bad = s.m.bad - before.bad;
            assert(s.live() == kInitialPopulation && !s.m.births);
            assert(s.m.earned - before.earned == 4 * good && s.m.lost - before.lost == 4 * bad);
            if (t < 2 || mode == cut) assert(good && bad && good + bad == s.live());
            else if (mode == supplied) assert(good && !bad && good < s.live());
            else assert(!good && bad && bad < s.live());
        }
    }
}
}  // namespace

int main() {
    native_equivalence();
    all_actions();
    inheritance();
    layered_mutations();
    standing_variation();
    timing();
}
