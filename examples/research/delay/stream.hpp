// An uninterrupted stream of local signs. No announcement, payoff clock,
// privileged site match or special gather gate is available to the circuit.
#pragma once
#include "../w32_study.hpp"
#include <cstring>
#include <iostream>
#include <string>
#include <stdexcept>

#ifdef NDEBUG
#error Run the stream study with checks enabled
#endif

namespace {
namespace stream {
constexpr std::uint64_t laws = kFullCapabilityMask | kBalancedTransfer;
#ifdef STREAM_WIDTH
constexpr int units = STREAM_WIDTH;
#else
constexpr int units = 2;
#endif
static_assert(units == 2 || units == 4 || units == 6);
constexpr int inputs = units * (units + 1), loci = inputs + kActions * units;
using Hidden = std::array<int, units>;
using Copy = std::array<std::int8_t, loci>;
struct Genome {
    Copy copy[2]{};
    int get(int i) const { return copy[0][i] + copy[1][i]; }
};
struct Agent {
    Genome g{};
    Hidden h{};
    bool born{}, bred{};
};

inline Hidden update(const Genome& g, Hidden h, int cue, bool recurrent) {
    Hidden next{};
    for (int i = 0; i < units; ++i) {
        int x = g.get(i) * cue;
        if (recurrent) {
            for (int j = 0; j < units; ++j)
                x += g.get(units + i * units + j) * h[j];
        }
        next[i] = (x > 0) - (x < 0);
    }
    return next;
}

inline int adjust(const Genome& g, Hidden h, int a) {
    int value = 0;
    for (int j = 0; j < units; ++j)
        value += g.get(inputs + a * units + j) * h[j];
    return value;
}

// A sufficient condition for exact two-tick discrimination. Hold all native
// inputs fixed. Require strictly separated gather-minus-rest offsets for the
// two old signs across every possible initial state and both newer signs.
inline int exact(const Genome& g) {
    int lo[2] = {1000, 1000}, hi[2] = {-1000, -1000};
    for (int old : {-1, 1}) for (int recent : {-1, 1})
    for (int n = 0; n < (units == 2 ? 9 : units == 4 ? 81 : 729); ++n) {
        Hidden initial{};
        int code = n;
        for (auto& v : initial) { v = code % 3 - 1; code /= 3; }
        const auto h = update(g, update(g, initial, old, true), recent, true);
        const int d = adjust(g, h, 5) - adjust(g, h, 0);
        const int j = old == 1;
        lo[j] = std::min(lo[j], d);
        hi[j] = std::max(hi[j], d);
        if (j && lo[1] <= hi[0] && lo[0] <= hi[1]) return 0;
    }
    return (lo[1] > hi[0]) - (lo[0] > hi[1]);
}

enum Mode { native, supplied, evolve, sham, reactive, cut, scramble, reverse, mute };

struct Settings {
    int lag, strength, gain, mutation;  // risk given a negative cue and mutation per 1024
    int mapping = 1;
    int cue_shift = 0;
};

struct Metrics {
    long births{}, breeders{}, decisions{}, good{}, bad{}, earned{}, lost{}, mutations{};
};

inline Genome shift() {
    Genome g;
    g.copy[0][0] = 1;  // cue to unit 0
    g.copy[0][units * 2] = 1;  // unit 0 to unit 1
    g.copy[0][inputs + 5 * units + 1] = 1;  // unit 1 to gather
    return g;
}

struct State {
    World w;
    std::array<Agent, kCapacity> agents{};
    std::vector<int> by_id;
    Metrics m{};
    bool rare_sign{};
    int burst{};
    bool layered{};
    int decay{};
    bool freeze_native{};
    int exposure[12]{};
    explicit State(unsigned seed, int threshold = 32) : w(seed, threshold) {}

    // Balanced standing variation. Every expressed gain is initially zero,
    // and there is no recurrent connection in either haplotype.
    void vary(int kind) {
        assert((!kind || units == 2) && kind >= 0 && kind <= 5 && w.header()[kNextAbsoluteTick] == 0);
        const uint2 key = rng_tick_key(w.header(), 0);
        for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
            Genome& g = agents[j].g;
            auto pair = [&](int i, unsigned draw) {
                g.copy[0][i] = (draw & 1u) ? 1 : -1;
                g.copy[1][i] = -g.copy[0][i];
            };
            const auto v = counter_rng4x32(key, 0x71cf04u, w.ids()[j], 0, 0);
            if (kind && kind != 4) pair(v.x >> 31, v.x);
            if (kind >= 2 && kind <= 4) {
                pair(inputs + high_product(v.y, kActions * units), v.z);
                if (kind == 3) pair(inputs + high_product(v.w, kActions * units), v.x >> 1);
            }
            if (kind == 5) {
                for (int i = inputs; i < loci; ++i) pair(i, v.y >> (i - inputs));
            }
            for (int i = 0; i < loci; ++i) assert(!g.get(i));
        }
    }

    void begin(bool install = false) {
        by_id.resize(w.header()[kNextAgentId]);
        for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
            by_id.at(w.ids()[j]) = j;
            if (install) agents[j].g = shift();
            agents[j].born = agents[j].bred = false;
        }
        m = {};
    }

    int live() { return int(w.header()[kActiveCount]); }

    void child(int j, const LifecycleEventRow& e, uint2 key, int rate) {
        assert(w.alive(j) && w.ids()[j] == e.agent_id);
        Agent baby;
        baby.born = true;
        const unsigned bits = counter_rng32(key, 0x71cf02u, e.agent_id, 0, 0);
        for (int h = 0; h < 2; ++h) {
            const auto uid = h ? e.parent_b_id : e.parent_a_id;
            const int parent = by_id.at(uid);
            assert(parent != j && w.alive(parent) && w.ids()[parent] == uid);
            auto& p = agents[parent];
            if (p.born && !p.bred) {
                ++m.breeders;
                p.bred = true;
            }
            auto& copy = baby.g.copy[h];
            copy = p.g.copy[(bits >> h) & 1u];
            if (!rate) continue;
            if (burst) {
                // Cluster mutations on a minority of transmissions, leaving
                // the expected number of attempted changes per copy fixed.
                const uint4 fire = counter_rng4x32(key, 0x71cf05u, e.agent_id, h, 0);
                assert(rate * loci <= 1024 * burst && burst <= loci);
                if (high_product(fire.x, 1024 * burst) >= unsigned(rate * loci)) continue;
                int order[loci];
                std::iota(order, order + loci, 0);
                for (int i = 0; i < burst; ++i) {
                    const uint4 r = counter_rng4x32(key, 0x71cf06u, e.agent_id, h, i);
                    if (layered) {
                        // One unbiased draw per matrix. No compatibility
                        // constraint, spatial address, sign or action preference.
                        assert(burst == 3);
                        const int boundary[] = {0, units, inputs, loci};
                        order[i] = boundary[i] + high_product(r.x, boundary[i + 1] - boundary[i]);
                    } else {
                        std::swap(order[i], order[i + high_product(r.x, loci - i)]);
                    }
                    auto& value = copy[order[i]];
                    const int next = clamp_int(value + (r.y & 1u ? 1 : -1), -3, 3);
                    m.mutations += next != value;
                    value = std::int8_t(next);
                }
                continue;
            }
            for (int k = 0; k < loci; k += 4) {
                const auto r = counter_rng4x32(key, 0x71cf03u, e.agent_id, h, k / 4);
                const unsigned draws[] = {r.x, r.y, r.z, r.w};
                for (int i = 0; i < 4; ++i) if (int(draws[i] & 1023u) < rate) {
                    const int value = copy[k + i];
                    const int next = clamp_int(value + (draws[i] & 1024u ? 1 : -1), -3, 3);
                    m.mutations += next != value;
                    copy[k + i] = std::int8_t(next);
                }
            }
        }
        agents[j] = baby;
        by_id.at(e.agent_id) = j;
        ++m.births;
    }

    void advance(int count, Settings c, Mode mode) {
        assert(c.lag >= 1 && c.lag <= 12 && c.strength >= 0 && c.strength <= 1024);
        assert(c.gain >= 0 && c.gain <= 256 && c.mutation >= 0 && c.mutation <= 1024);
        assert(c.mapping == 1 || c.mapping == -1);
        int score[kCapacity * kActions], intake[kCapacity], actions[kCapacity];
        std::uint8_t spoiled[kSites]{};
        const auto start = w.header()[kBirthCount];
        const auto initial = m.births;
        for (int step = 0; step < count && live(); ++step) {
            const auto tick = w.header()[kNextAbsoluteTick];
            const uint2 key = rng_tick_key(w.header(), tick);
            if (decay && tick % decay == 0) {
                auto* waste = field<std::uint16_t>(w.row, kWasteOffset);
                for (int site = 0; site < kSites; ++site)
                    waste[site] -= waste[site] != 0;
            }
            // Shift the cue timeline by 12 so even tick zero has prehistory.
            assert(c.cue_shift >= -1 && c.cue_shift <= 1);
            const uint2 current = rng_tick_key(w.header(), tick + 12 + c.cue_shift);
            const uint2 past = rng_tick_key(w.header(), tick + 12 - c.lag);
            const int prior_risk = tick < unsigned(c.lag) ? c.strength : exposure[(tick - c.lag) % 12];
            exposure[tick % 12] = c.strength;
            m.decisions += live();
            for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
                const int site = w.positions()[j];
                // A gatherer cannot move that tick. Only sites occupied
                // at decision time can be harvested in this transition.
                const uint4 prior = counter_rng4x32(past, 0x71cf01u, site, 0, 0);
                const int sign = rare_sign ? (int(prior.x & 2047u) < prior_risk ? -1 : 1)
                                           : ((prior.x & 1u) ? 1 : -1);
                spoiled[site] = sign * c.mapping < 0 && (rare_sign || int(prior.z & 1023u) < c.strength);
                const uint4 draw = counter_rng4x32(current, 0x71cf01u, site, 0, 0);
                const auto raw = mode == sham || mode == scramble ? draw.y : draw.x;
                int cue = rare_sign ? (int(raw & 2047u) < c.strength ? -1 : 1) : ((raw & 1u) ? 1 : -1);
                if (mode == reverse) cue = -cue;
                auto& a = agents[j];
                // All seven actions receive a finite, evolvable contribution
                // from the previous network state. Update simultaneously.
                for (int k = 0; k < kActions; ++k)
                    score[j * kActions + k] = mode == mute ? 0 : c.gain * adjust(a.g, a.h, k);
                a.h = update(a.g, a.h, cue, mode != cut && mode != reactive);
            }
            advance_reference_kernel(w.row, kStateBytes, w.scratch, sizeof(w.scratch),
                w.events, kEventRowsPerTick, &w.count, 1,
                freeze_native ? (laws & ~kMutation) : laws, 30, nullptr, spoiled,
                actions, score, intake);
            assert(w.header()[kStatus] == 0 && w.header()[kNextAbsoluteTick] == tick + 1);
            assert(w.header()[kActiveCount] + w.header()[kDeathCount] ==
                   kInitialPopulation + w.header()[kBirthCount]);
            by_id.resize(w.header()[kNextAgentId]);
            for (int j = 0; j < kCapacity; ++j) {
                if (intake[j]) assert(actions[j] == 5);
                if (intake[j] > 0) { m.earned += intake[j]; ++m.good; }
                if (intake[j] < 0) { m.lost -= intake[j]; ++m.bad; }
                const auto& e = w.events[kCapacity + j];
                if (e.event_kind == 2) child(j, e, key, c.mutation);
            }
        }
        assert(m.births - initial == long(w.header()[kBirthCount] - start));
    }

    void report() {
        int pos = 0, neg = 0;
        for (int j = 0; j < kCapacity; ++j) if (w.alive(j)) {
            const int code = exact(agents[j].g);
            pos += code > 0;
            neg += code < 0;
        }
        std::cout << ',' << live() << ',' << m.births << ',' << m.breeders << ',' << m.decisions
                  << ',' << m.good << ',' << m.bad << ',' << m.earned << ',' << m.lost
                  << ',' << m.mutations << ',' << pos << ',' << neg;
    }
};
}  // namespace stream
}  // namespace
