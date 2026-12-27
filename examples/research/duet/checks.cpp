// Synthetic counterexamples and exact CPU replays on development origins only.
#include "probe.hpp"
#include <set>

namespace {
using namespace duet;

// Tag each parent's two copies separately. Every locus is within the allowed range.
void tag(Agent& agent, int slot) {
    for (int h : {0, 1}) {
        int value = slot * 2 + h;
        for (auto& x : agent.g.copy[h]) {
            x = std::int8_t(value % 7 - 3);
            value /= 7;
        }
    }
}

void native_replay() {
    // At zero gain, zero risk and ordinary cleanup the entire W32 trajectory
    // must match a world with no overlay. Keep circuit inheritance active.
    State s(823000001, {1, -1, 1, 0});
    World original(823000001);
    for (int j = 0; j < kCapacity; ++j) {
        tag(s.agents[j], j);
        s.agents[j].h.fill(1);
        s.agents[j].bred = true;  // Also dirty the unoccupied slots.
    }
    for (bool frozen : {true, false}) {
        s.reset();
        const auto first_child = s.w.header()[kNextAgentId];
        const auto before = s.w.header()[kMutationCount];
        std::set<std::uint64_t> parents;
        for (int t = 0; t < 64; ++t) {
            original.step(frozen ? laws & ~kMutation : laws);
            s.advance({1, 0, 0, frozen ? 0 : 1024, 0, false, false, false, frozen});
            assert(std::memcmp(original.row, s.w.row, kStateBytes) == 0);
            assert(original.count == s.w.count);
            assert(std::memcmp(original.events, s.w.events, sizeof(original.events)) == 0);
            for (int j = 0; j < kCapacity; ++j) {
                const auto& e = s.w.events[kCapacity+j];
                if (e.event_kind != 2) continue;
                const auto& child = s.agents[j];
                assert(s.by_id.at(e.agent_id) == j);
                assert(child.born && !child.bred && child.h == Hidden{});
                for (int h : {0, 1}) {
                    const auto id = h ? e.parent_b_id : e.parent_a_id;
                    if (id >= first_child) parents.insert(id);
                    if (frozen) {
                        const auto& p = s.agents[s.by_id.at(id)].g;
                        assert(child.g.copy[h] == p.copy[0] || child.g.copy[h] == p.copy[1]);
                    }
                }
            }
            assert(s.m.breeders == long(parents.size()));
        }
        assert(s.m.births && s.m.breeders && s.m.good && !s.m.lost);
        assert((s.w.header()[kMutationCount] == before) == frozen);
        assert((s.m.mutations == 0) == frozen);
        assert(s.w.header()[kRecombinationCount] == s.w.header()[kBirthCount] * kRecombinationBlocks);
    }
}

void transfer_masks() {
    State donor(823000002, {1, 1, -1, 96});
    donor.reset();
    donor.advance({80, 0, 0, 32, 1});
    std::vector<int> slots;
    for (int j = 0; j < kCapacity; ++j) {
        if (!donor.w.alive(j)) continue;
        slots.push_back(j);
        auto& a = donor.agents[j];
        tag(a, j);
        a.born = a.bred = true;
        a.h.fill(-1);
        // Also poison the donor's expression cache by editing raw alleles only.
        for (int h : {0, 1}) {
            field<std::int8_t>(donor.w.row, kPolicyAllelesOffset)[policy_allele_index(h, 6, j)]
                = std::int8_t(25 + (j % 40) + h);
            field<std::int16_t>(donor.w.row, kTraitAllelesOffset)[trait_allele_index(h, 5, j)]
                = std::int16_t(20 + j + h);
        }
    }
    assert(slots.size() >= 2 && donor.m.births);
    constexpr unsigned host = 823000003;
    for (unsigned mask = 0; mask <= entire; ++mask) {
        auto actual = transplant(donor, host, mask);
        World expected(host);
        const auto key = rng_tick_key(expected.header(), 0);
        for (int j = 0; j < kCapacity; ++j) {
            const auto& a = actual->agents[j];
            assert(!a.born && !a.bred && a.h == Hidden{});
            const auto id = expected.ids()[j];
            if (!expected.alive(j)) continue;
            assert(actual->by_id.at(id) == j);
            const auto draw = counter_rng32(key, 0x71cf07u, id, 0, 0);
            const int src = slots[(std::uint64_t(draw) * slots.size()) >> 32];
            for (int h : {0, 1}) {
                assert(a.g.copy[h] == ((mask & circuit) ? donor.agents[src].g.copy[h] : Copy{}));
                if (mask & policy) for (int l = 0; l < kPolicyLoci; ++l)
                    field<std::int8_t>(expected.row, kPolicyAllelesOffset)[policy_allele_index(h, l, j)]
                        = field<std::int8_t>(donor.w.row, kPolicyAllelesOffset)[policy_allele_index(h, l, src)];
                if (mask & traits) for (int l = 0; l < kTraitLoci; ++l)
                    field<std::int16_t>(expected.row, kTraitAllelesOffset)[trait_allele_index(h, l, j)]
                        = field<std::int16_t>(donor.w.row, kTraitAllelesOffset)[trait_allele_index(h, l, src)];
            }
            express_genome(expected.row, j);
        }
        // This includes every host site, identity, energy, age and expressed gene.
        assert(std::memcmp(expected.row, actual->w.row, kStateBytes) == 0);
        assert(!actual->m.births && !actual->m.breeders && !actual->m.decisions);
    }

    // When all donors are gone the panel starts a standard host. Even the
    // last deceased agent's genome must not leak into this baseline.
    auto& w = donor.w;
    std::fill_n(field<std::uint16_t>(w.row, kOccupancyOffset), kSites, kEmpty);
    for (int j = 0; j < kCapacity; ++j) clear_alive(field<std::uint32_t>(w.row, kAliveWordsOffset), j);
    w.header()[kDeathCount] += donor.live();
    w.header()[kActiveCount] = 0;
    auto baseline = transplant(donor, host, entire);
    World fresh(host);
    assert(std::memcmp(fresh.row, baseline->w.row, kStateBytes) == 0);
    for (const auto& a : baseline->agents)
        for (const auto& hap : a.g.copy) assert(hap == Copy{});
}

// Build an exact AND from sign units. Rest wins a tie with gather. Only
// A from t-2 and B from t-lag can produce a positive score together.
void wire(State& s, bool a = true, bool b = true) {
    auto& w = s.w;
    std::fill_n(field<std::int8_t>(w.row, kPolicyAllelesOffset), kCapacity*2*kPolicyLoci, 0);
    for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
        // Keep the synthetic founders stationary and prevent mating.
        for (int h : {0, 1})
            field<std::int16_t>(w.row, kTraitAllelesOffset)[trait_allele_index(h, 0, j)] = 1;
        express_genome(w.row, j);
        auto& g = s.agents[j].g;
        g = {};
        auto& x = g.copy[0];
        const int lag = s.env.b_lag;
        if (a) x[lag == 3 ? 1 : 0] = s.env.map_a;
        if (b) x[n + (lag == 1 ? 1 : 0)] = s.env.map_b;
        x[rec+n] = 1;
        if (lag == 3) x[rec+2*n+1] = 1;
        x[out+5*n+(lag == 3 ? 2 : 1)] = 1;
    }
}

void factorial() {
    for (int lag = 1; lag <= std::min(n, 3); ++lag) {
        State s(823000004, {lag, -1, 1, 96});
        for (auto& agent : s.agents) agent.h.fill(-1);
        for (bool a : {false, true}) for (bool b : {false, true}) {
            wire(s, a, b);
            World before = s.w;
            const auto z = probe(s);
            const long contexts = 16 * 7 * kInitialPopulation;
            assert(z.contexts == contexts);
            assert(z.hits[0] == (a || b ? contexts : 0));
            assert(z.hits[1] == (a && !b ? contexts : 0));
            assert(z.hits[2] == (!a && b ? contexts : 0));
            assert(z.hits[3] == 0);
            assert(z.all == (a && b ? contexts : 0));
            assert(z.majority == (a && b ? kInitialPopulation : 0));
            for (int l = 1; l <= 3; ++l) {
                assert(z.lag_a[l-1] == (a && l == 2 ? contexts : 0));
                assert(z.lag_b[l-1] == (b && l == lag ? contexts : 0));
            }
            const auto cut = probe(s, false);
            assert(!cut.all && !cut.majority && !cut.lag_a[1]);
            assert(cut.lag_b[0] == (b && lag == 1 ? contexts : 0));
            assert(std::memcmp(before.row, s.w.row, kStateBytes) == 0);
            for (const auto& agent : s.agents) for (int h : agent.h) assert(h == -1);
        }
    }
}

// Change the actual allele and run the intact probe. A feedback cut leaves
// a response to B only. Flipping the output polarity reverses its direction.
void damage_links() {
    State s(823000006, {1, 1, -1, 96});
    wire(s);
    for (auto& a : s.agents) a.g.copy[0][rec+n] = 0;
    const auto broken = probe(s);
    assert(!broken.all && !broken.lag_a[1] && broken.lag_b[0] == broken.contexts);
    for (auto& a : s.agents) a.g.copy[0][out+5*n+1] = -1;
    const auto reversed = probe(s);
    assert(!reversed.all && reversed.lag_b[0] == -reversed.contexts);
    assert(!reversed.hits[0] && reversed.hits[1] == reversed.contexts);
    assert(!reversed.hits[2] && reversed.hits[3] == reversed.contexts);
}

void timing(Trial trial) {
    State s(823000005, {1, 1, -1, 96});
    wire(s);
    s.reset();
    auto& w = s.w;
    auto* energy = field<std::int16_t>(w.row, kEnergyOffset);
    std::fill_n(energy, kCapacity, 80);
    std::fill_n(field<std::int16_t>(w.row, kHealthOffset), kCapacity, 100);
    std::fill_n(field<std::uint16_t>(w.row, kResourceOffset), kSites, 64);
    for (int t = 0; t < 6; ++t) {
        long cases[4]{}, gathers[4]{};
        int expected[kCapacity]{};
        for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
            const auto site = w.positions()[j];
            auto draws = [&](int time) {
                return counter_rng4x32(rng_tick_key(w.header(), 12 + time), 0x71cf01u, site, 0, 0);
            };
            // Truth stays at the original time. A shift changes the sign the
            // circuit actually read. No past signal is available at birth.
            const int cat = 2 * !(draws(t-2).x & 1u) + int(draws(t-1).w & 1u);
            const auto a = draws(t-2 + trial.shift_a), b = draws(t-1 + trial.shift_b);
            const bool yes_a = (trial.noise_a ? a.y : a.x) & 1u;
            const bool yes_b = !((trial.noise_b ? b.y >> 1 : b.w) & 1u);
            const bool gather = t > 0 && yes_b && (t == 1 || trial.cut || yes_a);
            ++cases[cat];
            gathers[cat] += gather;
            expected[j] = energy[j] + (gather ? -1 + (cat ? -4 : 4) : 0);
        }
        const auto before = s.m;
        s.advance(trial);
        assert(!s.m.births && s.live() == kInitialPopulation);
        for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) assert(energy[j] == expected[j]);
        for (int k = 0; k < 4; ++k) {
            assert(s.m.cases[k] - before.cases[k] == cases[k]);
            assert(s.m.gathers[k] - before.gathers[k] == gathers[k]);
        }
        const long bad = gathers[1] + gathers[2] + gathers[3];
        assert(s.m.good - before.good == gathers[0] && s.m.bad - before.bad == bad);
        assert(s.m.earned - before.earned == 4*gathers[0] && s.m.lost - before.lost == 4*bad);
    }
}
}  // namespace

int main() {
    native_replay();
    transfer_masks();
    factorial();
    damage_links();
    for (int k = 0; k < 8; ++k) {
        Trial q{1, 1024, 1024, 0, 0, k == 1, k == 2, k == 3, true};
        q.shift_a = (k == 5) - (k == 4);
        q.shift_b = (k == 7) - (k == 6);
        timing(q);
    }
}
